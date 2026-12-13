"""Prefix-cache probe for `cache_boundary_after` (stdlib only).

Sends a run of choice questions over one menu, ordered as voice-nav orders it: the same 40 stable
options first, then a 5-option volatile tail (per-turn shortcuts, Undo, Go back) that changes on
every request, and a state (the user's words) that changes on every request. With
`--boundary N` the request carries `"cache_boundary_after": N`; without it, the server places its
boundary after all options, as before. Reports the cache-hit % and TTFT p50/p95 read from the
Infernix log lines of these requests, and how often the model picked the intended option.

    python3 -I scripts/probe_cache_boundary.py --url http://100.73.210.77:8094/v1 --boundary 40
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

AREAS = ["inbox", "calendar", "files", "settings", "terminal", "editor", "browser", "music",
         "notes", "tasks", "contacts", "photos", "maps", "weather", "news", "chat",
         "downloads", "trash", "printer", "network"]
VERBS = ["open", "search"]
STABLE = {f"{v}_{a}": f"{v.capitalize()} the {a} {'panel' if v == 'open' else 'by keyword'}"
          for a in AREAS for v in VERBS}  # 40 options
assert len(STABLE) == 40
TAIL_WORDS = ["report", "invoice", "draft", "meeting", "photo", "song", "ticket", "recipe",
              "budget", "slide", "playlist", "receipt", "contract", "letter", "poster"]


def tail_for(i: int) -> dict:
    a, b, c = (TAIL_WORDS[(i * 3 + k) % len(TAIL_WORDS)] for k in range(3))
    return {
        f"recent_{a}_{i}": f"Reopen the {a} you were looking at (turn {i})",
        f"recent_{b}_{i}": f"Share the {b} from the last step (turn {i})",
        f"recent_{c}_{i}": f"Pin the {c} shown a moment ago (turn {i})",
        "undo": f"Undo the last action ({random.choice(['rename', 'move', 'delete', 'paste'])})",
        "go_back": f"Go back to the previous screen ({random.choice(AREAS)})",
    }


def utterance(i: int, options: dict) -> tuple[str, str]:
    stable = list(STABLE)
    kind = i % 3
    if kind == 0:
        key = stable[(i * 7) % 40]
        verb, area = key.split("_", 1)
        text = f"{'show me' if verb == 'open' else 'look something up in'} {area} please"
    elif kind == 1:
        key = list(options)[40 + (i % 3)]
        text = options[key].split(" (")[0].lower()
    else:
        key = "go_back" if i % 2 else "undo"
        text = "take me back" if key == "go_back" else "undo that"
    return key, f"User said: \"{text}\" (utterance {i}, at {time.time():.3f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://100.73.210.77:8094/v1")
    ap.add_argument("--boundary", type=int, default=None, help="send cache_boundary_after N")
    ap.add_argument("-n", type=int, default=40, help="requests")
    ap.add_argument("--log", default=str(Path(__file__).resolve().parent.parent / "logs/infernix-decision.log"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--menu", default="", help="text appended to the instructions: a fresh menu, so the run starts uncached")
    ap.add_argument("--tokens", type=int, nargs=2, default=(550, 700),
                    help="prompt-token band of this probe's requests in the log (others are ignored)")
    a = ap.parse_args()
    random.seed(a.seed)
    log = Path(a.log)
    start = log.stat().st_size
    ok = 0
    t_run = time.time()
    for i in range(a.n):
        options = {**STABLE, **tail_for(i + int(t_run) % 100000)}
        want, state = utterance(i, options)
        body = {"model": "Qwen4-35B-A3B-Decision", "state": state, "questions": {
            "action": {"type": "choice", "instructions": f"Which action did the user ask for?{a.menu}", "criteria": options}}}
        if a.boundary is not None:
            body["cache_boundary_after"] = a.boundary
        req = urllib.request.Request(a.url.rstrip("/") + "/decide", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            ans = json.loads(r.read())["answers"]["action"]
        ok += ans.get("choice") == want
    time.sleep(0.5)
    with log.open("rb") as f:
        f.seek(start)
        lines = f.read().decode(errors="replace").splitlines()
    done = [l for l in lines if "done | decide" in l]
    rx = re.compile(r"prompt ([\d,]+) .*?cache ([\d,]+) .*?TTFT ([\d.]+) ?(ms|s)\b")
    rows = []
    for m in map(rx.search, done):
        if not m:
            continue
        n, c, t, unit = m.groups()
        n, c = int(n.replace(",", "")), int(c.replace(",", ""))
        if a.tokens[0] <= n <= a.tokens[1]:  # this probe's prompts; other clients' are elsewhere
            rows.append((n, c, float(t) * (1000 if unit == "s" else 1)))
    foreign = len(done) - len(rows)
    prompt = sum(r[0] for r in rows)
    cached = sum(r[1] for r in rows)
    ttft = sorted(r[2] for r in rows)
    p = lambda q: ttft[min(len(ttft) - 1, int(q * len(ttft)))]
    hits = sum(r[1] > 0 for r in rows)
    print(json.dumps({
        "boundary": a.boundary, "requests": a.n, "logged": len(rows), "other_requests_meanwhile": foreign, "correct": ok,
        "cache_hit_pct": round(100 * cached / prompt, 1) if prompt else None,
        "requests_with_hit": hits, "prompt_tokens_mean": round(prompt / len(rows), 1) if rows else None,
        "ttft_p50_ms": p(0.5) if ttft else None, "ttft_p95_ms": p(0.95) if ttft else None,
        "ttft_mean_ms": round(statistics.mean(ttft), 1) if ttft else None,
    }))


if __name__ == "__main__":
    main()
