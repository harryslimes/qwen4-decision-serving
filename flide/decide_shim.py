"""voice-nav front for a Flide server (stdlib only): the 8094 shim's `POST /v1/decide` over Flide's `/v1/systemone`.

Flide (https://github.com/OmniJev/flide) serves the Jev System One API: `POST /v1/systemone` with
`{state, model, questions: {name: {type, instructions, criteria}}}`, answering every option with a probability under
the client's own keys, in the model's own prompt and labels (Flide renders each family's trained prompt; for an
adapter with a decision.json, its labels: A-Z then a-z for the Qwen4 decision adapter). That is the shape voice-nav's
"jev" protocol sends, so this shim only:

  * answers `POST /v1/decide` (and `/decide`, `/v1/systemone`, `/hf/v1/decide`) by forwarding to `/v1/systemone`,
    with `model` replaced by the served model's name and without `prompt` and `cache_boundary_after`;
  * checks `cache_boundary_after` like the 8094 shim (a non-negative integer, else 400). Flide has no boundary
    field: on a causal model its session cache (`--session-cache-gb`) resumes any request from the longest saved
    prefix of an earlier one, and the state forks once per request into its questions. On GLiDE (bidirectional
    attention) nothing can be reused, so the field is dropped;
  * reports `confidence` as the top probability (the 8094 shim's meaning) and keeps Flide's own (top probability
    rescaled from uniform) as `flide_confidence`; marks each answer `"prompt": "flide"`;
  * returns `latency_ms` (Flide's server time, which is its TTFT: one forward, nothing generated), `forward_ms`,
    `prefix_tokens` (tokens resumed from the session cache) and `shim_ms`; maps 422 to 400;
  * serves `GET /v1/models` (the served model, `max_options`) and `GET /health` (Flide's).

Usage: python3 -I flide/decide_shim.py --upstream http://127.0.0.1:8101 --host 100.73.210.77 --port 8103
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = ""
MODEL_ID = ""
MAX_OPTIONS = 255
DROP = ("model", "prompt", "cache_boundary_after")


def call(method: str, path: str, body: dict | None = None, timeout: float = 120) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(UPSTREAM + path, data=data, method=method, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            res = json.loads(raw)
        except ValueError:
            res = {"error": raw.decode(errors="replace")}
        err = res.get("error", res.get("detail"))
        if not isinstance(err, dict):  # Flide/FastAPI {"detail": ...}; the 8094 shim {"error": {"message"}}
            res = {"error": {"message": err if isinstance(err, str) else json.dumps(err)}}
        return e.code, res
    except OSError as e:
        return 502, {"error": {"message": f"upstream unreachable: {e}"}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # one line per decide below

    def send_json(self, status: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        if path.startswith("/hf/"):
            path = path[3:]
        if path not in ("/v1/decide", "/decide", "/v1/systemone", "/v1/v1/decide"):
            return self.send_json(404, {"error": {"message": f"no route {path}: this server answers POST /v1/decide only"}})
        t0 = time.perf_counter()
        n = int(self.headers.get("content-length") or 0)
        try:
            body = json.loads(self.rfile.read(n) if n else b"{}")
        except ValueError:
            return self.send_json(400, {"error": {"message": "body is not JSON"}})
        if not isinstance(body, dict):
            return self.send_json(400, {"error": {"message": "body must be a JSON object"}})
        after = body.get("cache_boundary_after")
        if after is not None and (type(after) is not int or after < 0):
            return self.send_json(400, {"error": {"message": "cache_boundary_after must be a non-negative integer (an option count)",
                                                  "param": "cache_boundary_after"}})
        up = {k: v for k, v in body.items() if k not in DROP}
        up["model"] = MODEL_ID
        status, res = call("POST", "/v1/systemone", up)
        if status == 422:
            status = 400
        meta = res.pop("meta", None) or {}
        timing = meta.get("timing") or {}
        if status == 200:
            for k, a in (res.get("answers") or {}).items():
                p = a.get("probabilities") or {}
                extra = {"prompt": "flide"}
                if p and a.get("type") == "choice":
                    extra |= {"confidence": max(p.values()), "flide_confidence": a.get("confidence")}
                res["answers"][k] = {**a, **extra}
            res["model"] = MODEL_ID
        if timing:
            res["latency_ms"] = round(timing.get("total_s", 0) * 1000, 1)
            res["forward_ms"] = round(timing.get("forward_s", 0) * 1000, 1)
        res["prefix_tokens"] = meta.get("prefix_tokens", 0)
        res["shim_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        q = body.get("questions") if isinstance(body.get("questions"), dict) else {}
        n = max((len(v.get("criteria") or {}) for v in q.values() if isinstance(v, dict)), default=0)
        print(f"{time.strftime('%H:%M:%S')} decide {status} | options {n} | prompt {(res.get('usage') or {}).get('input_tokens', 0)}"
              f" | prefix {res['prefix_tokens']} | latency {res.get('latency_ms')} ms | shim {res['shim_ms']} ms", flush=True)
        return self.send_json(status, res)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        if path in ("/v1/models", "/hf/v1/models"):
            return self.send_json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "owned_by": "flide", "max_options": MAX_OPTIONS}],
                "decide": {"max_options": MAX_OPTIONS,
                           "labels": "the model's own, as Flide renders its trained prompt; answers use the client's keys",
                           "option_keys": "as sent: choice and probabilities use the client's keys",
                           "cache_boundary_after": "checked and dropped: Flide's session cache finds shared prefixes itself (causal models only)",
                           "confidence": "top probability (Flide's own rescaled value: flide_confidence)"}})
        if path == "/health":
            return self.send_json(*call("GET", "/health", timeout=10))
        return self.send_json(404, {"error": {"message": f"no route {path}"}})


def main() -> None:
    global UPSTREAM, MODEL_ID, MAX_OPTIONS
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8101")
    ap.add_argument("--host", default="100.73.210.77")
    ap.add_argument("--port", type=int, default=8103)
    ap.add_argument("--model-id", default="", help="default: the name Flide's /health reports")
    ap.add_argument("--max-options", type=int, default=255, help="255 for GLiDE; 52 for the Qwen4 decision adapter")
    a = ap.parse_args()
    UPSTREAM, MAX_OPTIONS = a.upstream.rstrip("/"), a.max_options
    MODEL_ID = a.model_id
    while not MODEL_ID:
        s, h = call("GET", "/health", timeout=5)
        if s == 200 and h.get("model"):
            MODEL_ID = h["model"]
        else:
            time.sleep(2)
    print(f"flide decide shim on http://{a.host}:{a.port} -> {UPSTREAM} ({MODEL_ID})", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
