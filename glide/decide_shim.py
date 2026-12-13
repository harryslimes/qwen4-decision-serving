"""voice-nav front for fastino/GLiDE-2B (stdlib only): the 8094 shim's API over GLiDE's System One server.

GLiDE's own server (`glide.server`, port 8098) speaks System One: `POST /v1/systemone` with
`{state, questions: {key: {type, instructions, criteria}}}`, answering every option of every question
with a probability from a 255-way readout (labels (A)..(Z), (AA).. in its prompt; the answer uses the
client's own keys). That is the shape voice-nav's "jev" protocol sends, so this shim only:

  * answers `POST /v1/decide` (and `/decide`, `/v1/systemone`, `/hf/v1/decide`) by forwarding to
    `/v1/systemone`, without the fields GLiDE does not know (`model`, `prompt`, `cache_boundary_after`);
  * accepts `cache_boundary_after` (checked like the 8094 shim: a non-negative integer, else 400) and
    ignores it: GLiDE's full-attention layers are bidirectional, so no prompt prefix can be cached;
  * marks each answer `"prompt": "glide"` and reports `shim_ms` and GLiDE's `latency_ms`;
  * serves `GET /v1/models` (one model, `max_options` 255) and `GET /health` (GLiDE's).

GLiDE's `confidence` is the top probability minus the second (the 8094 shim's is the top probability),
and its probabilities are its own calibration (decision_config.json temperature 1.0): no recalibration.

Usage: python3 -I glide/decide_shim.py --upstream http://127.0.0.1:8098 --host 100.73.210.77 --port 8099
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_OPTIONS = 255
UPSTREAM = ""
MODEL_ID = "GLiDE-2B"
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
        if isinstance(res.get("error"), str):  # GLiDE answers {"error": "..."}; the 8094 shim {"error": {"message"}}
            res["error"] = {"message": res["error"]}
        return e.code, res
    except OSError as e:
        return 502, {"error": {"message": f"upstream unreachable: {e}"}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"{time.strftime('%H:%M:%S')} {self.command} {self.path} " + (fmt % args), flush=True)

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
        status, res = call("POST", "/v1/systemone", {k: v for k, v in body.items() if k not in DROP})
        if status == 422:  # a request GLiDE cannot serve: the 8094 shim's 400
            status = 400
        if status == 200:
            for k, a in (res.get("answers") or {}).items():
                res["answers"][k] = {**a, "prompt": "glide"}
            res["model"] = MODEL_ID
        res["shim_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        q = body.get("questions") if isinstance(body.get("questions"), dict) else {}
        n = max((len(v.get("criteria") or {}) for v in q.values() if isinstance(v, dict)), default=0)
        print(f"{time.strftime('%H:%M:%S')} decide {status} | options {n} | prompt {(res.get('usage') or {}).get('input_tokens', 0)}"
              f" | latency {res.get('latency_ms')} ms | shim {res['shim_ms']} ms", flush=True)
        return self.send_json(status, res)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        if path in ("/v1/models", "/hf/v1/models"):
            return self.send_json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "owned_by": "fastino", "max_options": MAX_OPTIONS}],
                "decide": {"max_options": MAX_OPTIONS,
                           "labels": "GLiDE's own: (A)-(Z), (AA)... from a 255-way readout; answers use the client's keys",
                           "option_keys": "as sent: choice and probabilities use the client's keys",
                           "cache_boundary_after": "accepted and ignored: GLiDE attends bidirectionally, so nothing is prefix-cached",
                           "confidence": "top probability minus the second"}})
        if path == "/health":
            return self.send_json(*call("GET", "/health", timeout=10))
        return self.send_json(404, {"error": {"message": f"no route {path}"}})


def main() -> None:
    global UPSTREAM, MODEL_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8098")
    ap.add_argument("--host", default="100.73.210.77")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--model-id", default="GLiDE-2B")
    a = ap.parse_args()
    UPSTREAM, MODEL_ID = a.upstream.rstrip("/"), a.model_id
    print(f"glide decide shim on http://{a.host}:{a.port} -> {UPSTREAM}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
