"""Thin front for the Qwen4-35B-A3B-Decision Infernix server (stdlib only).

Infernix serves `POST /v1/decide` in the Jev/systemone wire shape that the orca-voice-nav plugin
sends (`src/decide.ts`, protocol "jev"). This shim adds what the adapter's model card asks for:

  * Every question is asked with the adapter's trained prompt texts: with `"prompt": "hf"`
    (`--hf-prompt hf`) Infernix (patched build ~/opt/infernix-decide-hf, branch decide-hf-prompt) renders transformers' DECISION_PROMPT as one user turn with thinking off and
    reads the probabilities at the trained label tokens: A-Z then a-z for a choice, A-Z for a score,
    Yes/No for a noul. Infernix's own prompt labels options 27-52 with lowercase letters that the
    adapter reads as their uppercase twins (DS-1: 1/26 correct in slots 27-52); this prompt is the
    one it was trained on. Choice and probability keys are the client's keys as sent.
  * Probabilities get the adapter's calibration temperature (decision.json: noul 1.0, choice 1.15,
    score 1.0), applied to the label probabilities (p_i ** (1/T), renormalised); the raw ones are
    kept under `raw_probabilities`. `?calibrate=0` returns them raw.
  * A question with more than MAX_OPTIONS (52) options, past the trained labels, is asked with
    Infernix's own (ignis/Jev) prompt and labels (A-Z, a-z, 0-9, AA..., up to 256), as before
    the hf prompt existed: the adapter never saw labels past z, so treat those answers with care.
    Each answer says which prompt it was asked with (`prompt`: "hf-prefix", "hf" or "infernix").
  * Prefix caching: by default the shim sends `"prompt": "hf-prefix"` (Infernix branch
    decide-hf-prefix): the same trained texts and labels with the state moved after the option list
    and an explicit prefix-cache boundary before it, so every utterance asked about one menu resumes
    from that menu's cached prefix instead of prefilling 2-3K tokens. The trained order puts the
    state (the user's words) first, so it never hits the cache. `--hf-prompt hf` restores the
    byte-exact trained order (no prefix reuse).
  * `"cache_boundary_after": N` (request field, passed through with hf-prefix only): voice-nav
    orders options stable-first (static menus and groups, then a per-turn tail of shortcuts, Undo
    and Go back) and names the stable count; Infernix then adds a cache boundary right after the
    first N options as well as the one after all of them, so a changed tail still resumes from the
    stable head. Without it the boundary is after all options only.
  * `?prompt=infernix|hf|hf-prefix` asks every question with that prompt, for comparison.
  * `GET /v1/models` adds `max_options` (52, the trained labels) to each model and a `decide` note.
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
HF_PROMPT = "hf-prefix"  # --hf-prompt: "hf" (trained order, no prefix reuse) or "hf-prefix" (menu first, cached)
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


def ask(body: dict, questions: dict, prompt: str, calibrate: bool) -> tuple[int, dict]:
    status, res = post("/v1/decide", {**body, "questions": questions, "prompt": prompt})
    if status == 200:
        for k, a in res.get("answers", {}).items():
            if calibrate:
                a = recalibrate(a, TEMPERATURE.get(a.get("type"), 1.0))
            res["answers"][k] = {**a, "prompt": prompt}
    return status, res


def decide_request(body: dict, prompt: str, calibrate: bool) -> tuple[int, dict]:
    """Questions the trained labels can name go with the hf prompt, the rest with Infernix's own."""
    questions = body.get("questions") or {}
    body = {k: v for k, v in body.items() if k not in ("model", "prompt", "questions")}  # one model; the plugin's name is a label
    wide = lambda q: isinstance(q, dict) and len(q.get("criteria") or q.get("options") or {}) > MAX_OPTIONS
    groups = {prompt if prompt != "infernix" else HF_PROMPT: {}, "infernix": {}}
    for k, q in questions.items():
        if prompt != "infernix" and wide(q):
            n = len(q.get("criteria") or q.get("options") or {})
            print(f"{time.strftime('%H:%M:%S')} WARNING question {k!r} has {n} options (> {MAX_OPTIONS}): "
                  "asked with Infernix's own prompt and untrained labels", flush=True)
        groups["infernix" if prompt == "infernix" or wide(q) else prompt][k] = q
    out: dict = {"model": MODEL_ID}
    answers: dict = {}
    usage: dict = {}
    for name, group in groups.items():
        if not group:
            continue
        # cache_boundary_after (voice-nav's stable option count) only places hf-prefix's boundary.
        sent = body if name == "hf-prefix" else {k: v for k, v in body.items() if k != "cache_boundary_after"}
        status, res = ask(sent, group, name, calibrate)
        if status != 200:
            return status, res
        answers.update(res.get("answers", {}))
        for k, v in (res.get("usage") or {}).items():
            usage[k] = usage.get(k, 0) + v
    out["answers"] = {k: answers[k] for k in questions if k in answers}
    out["usage"] = usage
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
            after = body.get("cache_boundary_after")
            if after is not None and (type(after) is not int or after < 0):
                return self.send_json(400, {"error": {"message": "cache_boundary_after must be a non-negative integer (an option count)",
                                                      "param": "cache_boundary_after"}})
            params = urllib.parse.parse_qs(url.query)
            asked = params.get("prompt", [""])[0]
            prompt = asked if asked in ("infernix", "hf", "hf-prefix") else HF_PROMPT
            status, res = decide_request(body, prompt, params.get("calibrate", ["1"])[0] != "0")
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
                "labels": "A-Z, then a-z: the adapter's trained labels and prompt texts (Infernix /v1/decide prompt=hf-prefix: menu first, prefix-cached)",
                "wider": "more options (up to 256) are asked with Infernix's own prompt and labels; answer.prompt says which",
                "option_keys": "as sent: choice and probabilities use the client's keys",
                "cache_boundary_after": "optional request field N: a prefix-cache boundary after the first N options (order them stable-first) as well as after all of them",
                "calibration": TEMPERATURE,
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
    global UPSTREAM, MODEL_ID, HF_PROMPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8096")
    ap.add_argument("--host", default="100.73.210.77")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--model-id", default="Qwen4-35B-A3B-Decision")
    ap.add_argument("--hf-prompt", choices=("hf-prefix", "hf"), default="hf-prefix",
                    help="Infernix prompt for questions of up to 52 options (default hf-prefix)")
    a = ap.parse_args()
    UPSTREAM, MODEL_ID, HF_PROMPT = a.upstream.rstrip("/"), a.model_id, a.hf_prompt
    print(f"decide shim on http://{a.host}:{a.port} -> {UPSTREAM} (prompt {HF_PROMPT})", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
