"""Thin front for the Qwen4-35B-A3B-Decision Infernix server (stdlib only).

Infernix already serves `POST /v1/decide` in the Jev/systemone wire shape that the orca-voice-nav
plugin sends (`src/decide.ts`, protocol "jev"), so the plugin can talk to Infernix directly. This
shim adds what the adapter's model card asks for on top:

  * Choice questions are answered with the exact prompt the adapter was trained on (transformers'
    DECISION_PROMPT: `A. key: desc` lines, labels A-Z then a-z, one user turn, thinking off) through
    Infernix's chat endpoint, reading the one generated label token. Infernix's own /v1/decide
    labels options 27-52 with lowercase letters that the model reads as their uppercase twins
    (DS-1: 1/26 correct in slots 27-52, against 26/26 for this prompt). The shim does the labelling
    itself, so the labels are the trained ones and the client's keys come back unchanged.
    Infernix returns no log probabilities, so a choice answer has `choice` and `label` only: no
    `probabilities` or `confidence`. `?prompt=infernix` restores the Infernix path for choice
    questions (it has probabilities, and the calibration temperature below applies to them).
  * Other question types (noul, score) go to Infernix's /v1/decide. Their probabilities get the
    adapter's calibration temperature (decision.json: noul 1.0, score 1.0), applied to the label
    probabilities (p_i ** (1/T), renormalised); the raw ones are kept under `raw_probabilities`.
  * More than MAX_OPTIONS (52) options in a choice question is HTTP 400 with
    `{error: {code: "too_many_options", max: 52}}`. Nothing is truncated or relabelled.
  * `GET /v1/models` adds `max_options` (52) to each model and `decide` with the option limit.
  * Base URL `/hf/v1` is an alias of the default, kept for older clients.

Every other path is passed through to Infernix unchanged (OpenAI / Anthropic endpoints).

Usage: python decide_shim.py --upstream http://127.0.0.1:8096 --host 100.73.210.77 --port 8094
"""

from __future__ import annotations

import argparse
import json
import math
import string
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TEMPERATURE = {"noul": 1.0, "choice": 1.15, "score": 1.0}
HF_LABELS = list(string.ascii_uppercase) + list(string.ascii_lowercase)  # the adapter's trained labels
MAX_OPTIONS = len(HF_LABELS)  # 52: the most options one choice question may have
UPSTREAM = ""
MODEL_ID = ""
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "proxy-connection", "upgrade"}


def recalibrate(answer: dict, temperature: float) -> dict:
    probs = answer.get("probabilities")
    if not isinstance(probs, dict) or not probs or temperature == 1.0:
        return answer
    logits = {k: math.log(max(v, 1e-300)) / temperature for k, v in probs.items()}
    top = max(logits.values())
    z = sum(math.exp(v - top) for v in logits.values())
    cal = {k: math.exp(v - top) / z for k, v in logits.items()}
    out = dict(answer)
    out["raw_probabilities"] = probs
    out["probabilities"] = cal
    out["temperature"] = temperature
    if answer.get("type") == "choice":
        best = max(cal, key=cal.get)
        out["choice"], out["confidence"] = best, cal[best]
    elif answer.get("type") == "score":
        levels = sorted(cal, key=lambda k: int(k))
        mean = sum(i * cal[k] for i, k in enumerate(levels))
        var = sum(cal[k] * (i - mean) ** 2 for i, k in enumerate(levels))
        half = (len(levels) - 1) / 2
        out["score"], out["confidence"] = mean, 1 - math.sqrt(var) / half
    return out


def hf_prompt(state, q: dict) -> tuple[str, list[str]]:
    """transformers DECISION_PROMPT for a choice question (decision_template.py in the adapter's repo)."""
    text = lambda x: "" if x is None else x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    criteria = q.get("criteria") or q.get("options") or {}
    if isinstance(criteria, list):
        criteria = {str(c): None for c in criteria}
    opts = list(criteria)
    if len(opts) > len(HF_LABELS):
        raise ValueError(f"hf prompt mode supports at most {len(HF_LABELS)} options, got {len(opts)}")
    labels = HF_LABELS[: len(opts)]
    lines = [text(q.get("instructions") or q.get("question"))] if (q.get("instructions") or q.get("question")) else []
    for opt, label in zip(opts, labels):
        desc = text(criteria[opt])
        lines.append(f"{label}. {opt}: {desc}" if desc else f"{label}. {opt}")
    kind = "letter" if labels == list(string.ascii_uppercase[: len(labels)]) else "label"
    closing = f"Answer with the {kind} of the option that fits best ({labels[0]} to {labels[-1]}) only."
    return text(state) + "\n\n" + "\n".join(lines) + "\n" + closing, opts


def post(path: str, body: dict, timeout: float = 120) -> tuple[int, dict]:
    req = urllib.request.Request(UPSTREAM + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"error": {"message": raw.decode(errors="replace")}}


def too_many_options(body: dict) -> dict | None:
    """The 400 body for a choice question with more options than the labels cover, else None."""
    for qid, q in (body.get("questions") or {}).items():
        if not isinstance(q, dict) or q.get("type") != "choice":
            continue
        criteria = q.get("criteria") or q.get("options") or {}
        n = len(criteria)
        if n > MAX_OPTIONS:
            return {"error": {"code": "too_many_options", "max": MAX_OPTIONS, "question": qid,
                              "message": f"question {qid!r} has {n} options; this server answers at most {MAX_OPTIONS}"}}
    return None


def decide_hf(body: dict) -> tuple[int, dict]:
    answers = {}
    usage = {"input_tokens": 0}
    for qid, q in body.get("questions", {}).items():
        try:
            prompt, opts = hf_prompt(body.get("state"), q)
        except ValueError as e:
            answers[qid] = {"type": "error", "code": "too_many_options", "message": str(e)}
            continue
        status, res = post("/v1/chat/completions", {
            "model": MODEL_ID, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        })
        if status != 200:
            answers[qid] = {"type": "error", "code": f"upstream_{status}", "message": json.dumps(res)[:300]}
            continue
        token = (res["choices"][0]["message"].get("content") or "").strip()
        usage["input_tokens"] += res.get("usage", {}).get("prompt_tokens", 0)
        if token in HF_LABELS[: len(opts)]:
            answers[qid] = {"type": "choice", "choice": opts[HF_LABELS.index(token)], "label": token}
        else:
            answers[qid] = {"type": "error", "code": "off_label", "message": f"model wrote {token!r}"}
    return 200, {"model": MODEL_ID, "prompt": "hf", "answers": answers, "usage": usage}


def decide_request(body: dict, infernix: bool, calibrate: bool) -> tuple[int, dict]:
    """Choice questions through the trained prompt, the rest through Infernix (all of them if infernix)."""
    questions = body.get("questions") or {}
    trained = {} if infernix else {k: q for k, q in questions.items() if isinstance(q, dict) and q.get("type") == "choice"}
    rest = {k: q for k, q in questions.items() if k not in trained}
    out: dict = {"model": MODEL_ID}
    answers: dict = {}
    if trained:
        status, res = decide_hf({**body, "questions": trained})
        if status != 200:
            return status, res
        answers.update(res["answers"])
        out["usage"] = res["usage"]
    if rest:
        body = {k: v for k, v in body.items() if k != "model"}  # Infernix serves one model; the plugin's name is a label
        status, res = post("/v1/decide", {**body, "questions": rest})
        if status != 200:
            return status, res
        out.update({k: v for k, v in res.items() if k != "answers"})
        for k, a in res.get("answers", {}).items():
            answers[k] = recalibrate(a, TEMPERATURE.get(a.get("type"), 1.0)) if calibrate else a
    out["answers"] = {k: answers[k] for k in questions if k in answers}
    return 200, out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # one line per request on stderr
        print(f"{time.strftime('%H:%M:%S')} {self.command} {self.path} " + (fmt % args), flush=True)

    def send_json(self, status: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self) -> bytes:
        n = int(self.headers.get("content-length") or 0)
        return self.rfile.read(n) if n else b""

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        path = url.path.rstrip("/")
        hf = path.startswith("/hf/")  # base URL http://host:8094/hf/v1 selects the trained prompt
        if hf:
            path = path[3:]
        if path in ("/v1/decide", "/decide", "/v1/systemone", "/v1/v1/decide"):
            t0 = time.perf_counter()
            try:
                body = json.loads(self.body() or b"{}")
            except ValueError:
                return self.send_json(400, {"error": {"message": "body is not JSON"}})
            if not isinstance(body, dict):
                return self.send_json(400, {"error": {"message": "body must be a JSON object"}})
            err = too_many_options(body)
            if err is not None:
                return self.send_json(400, err)
            params = urllib.parse.parse_qs(url.query)
            infernix = params.get("prompt", [""])[0] == "infernix"
            status, res = decide_request(body, infernix, params.get("calibrate", ["1"])[0] != "0")
            if isinstance(res, dict):
                res["shim_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return self.send_json(status, res)
        return self.proxy()

    def do_GET(self):
        if urllib.parse.urlsplit(self.path).path.rstrip("/") == "/v1/models":
            try:
                with urllib.request.urlopen(UPSTREAM + "/v1/models", timeout=60) as r:
                    models = json.loads(r.read())
            except (OSError, ValueError):
                return self.proxy()
            for m in models.get("data", []):
                m["max_options"] = MAX_OPTIONS
            models["decide"] = {
                "max_options": MAX_OPTIONS,
                "labels": "A-Z, then a-z (the adapter's trained labels, one token each)",
                "option_keys": "as sent: choice and probabilities use the client's keys",
                "too_many_options": "HTTP 400 {error: {code: too_many_options, max}}",
            }
            return self.send_json(200, models)
        return self.proxy()

    def do_DELETE(self):
        return self.proxy()

    def proxy(self):
        data = self.body() if self.command in ("POST", "PUT", "PATCH") else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        req = urllib.request.Request(UPSTREAM + self.path, data=data, headers=headers, method=self.command)
        try:
            r = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as e:
            r = e
        except OSError as e:
            return self.send_json(502, {"error": {"message": f"upstream unreachable: {e}"}})
        self.send_response(r.status if hasattr(r, "status") else r.code)
        for k, v in r.headers.items():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        while True:
            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
            if not chunk:
                break
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")


def main() -> None:
    global UPSTREAM, MODEL_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8096")
    ap.add_argument("--host", default="100.73.210.77")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--model-id", default="Qwen4-35B-A3B-Decision")
    a = ap.parse_args()
    UPSTREAM, MODEL_ID = a.upstream.rstrip("/"), a.model_id
    print(f"decide shim on http://{a.host}:{a.port} -> {UPSTREAM}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
