"""Probe option-slot accuracy of /v1/decide: a named fruit placed in each slot of an N-option menu.

For N options (keys o0..o{N-1}, names from FRUITS), the target fruit is placed in slot k in turn, the
question asks for the option naming it, and the answer is right when `choice` is the target's key.
Prints per-slot-range accuracy (1-26 = A-Z slots, 27-52 = a-z slots, 53+ = beyond) and the p50/p90
latency of the single requests. A 400 from the server is reported, not retried.

Usage: python scripts/probe_label_case.py --url http://127.0.0.1:8097/v1 --model Qwen4-35B-A3B-Decision --options 26 52 53
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request

FRUITS = [
    "apple", "apricot", "banana", "blackberry", "blueberry", "cantaloupe", "cherry", "clementine",
    "coconut", "cranberry", "currant", "date", "dragonfruit", "durian", "elderberry", "fig",
    "gooseberry", "grape", "grapefruit", "guava", "honeydew", "jackfruit", "kiwi", "kumquat",
    "lemon", "lime", "lychee", "mango", "mangosteen", "melon", "mulberry", "nectarine", "olive",
    "orange", "papaya", "passionfruit", "peach", "pear", "persimmon", "pineapple", "plantain",
    "plum", "pomegranate", "pomelo", "quince", "raspberry", "rhubarb", "satsuma", "strawberry",
    "tangerine", "tamarind", "ugli", "yuzu", "watermelon", "boysenberry", "loganberry",
]


def ask(url: str, model: str, names: list[str], target: str, timeout: float) -> tuple[int, dict, float]:
    body = {
        "model": model,
        "state": f'The user said: "{target}".',
        "questions": {
            "nav": {
                "type": "choice",
                "instructions": f"Choose the option that names the fruit {target}.",
                "criteria": {f"o{i}": name for i, name in enumerate(names)},
            }
        },
    }
    req = urllib.request.Request(url.rstrip("/") + "/decide", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read())
            status = r.status
    except urllib.error.HTTPError as e:
        status, res = e.code, json.loads(e.read() or b"{}")
    return status, res, (time.perf_counter() - t0) * 1000


def slot_group(slot: int) -> str:
    if slot < 26:
        return "1-26 (A-Z)"
    if slot < 52:
        return "27-52 (a-z)"
    return "53+"


def run(url: str, model: str, n: int, timeout: float) -> None:
    names = FRUITS[:n]
    if len(names) < n:
        raise SystemExit(f"only {len(FRUITS)} fruit names; need {n}")
    hits: dict[str, list[bool]] = {}
    lat: list[float] = []
    errors: list[str] = []
    for slot in range(n):
        target = names[slot]
        status, res, ms = ask(url, model, names, target, timeout)
        if status != 200:
            err = res.get("error", res)
            if slot == 0:  # the menu itself is refused: every slot would fail the same way
                print(f"\nN = {n} options: HTTP {status} {json.dumps(err)}")
                return
            errors.append(f"slot {slot}: HTTP {status} {json.dumps(err)}")
            continue
        lat.append(ms)
        ans = res["answers"]["nav"]
        if ans.get("type") == "error":
            errors.append(f"slot {slot}: answer error {ans}")
            hits.setdefault(slot_group(slot), []).append(False)
            continue
        hits.setdefault(slot_group(slot), []).append(ans.get("choice") == f"o{slot}")
    print(f"\nN = {n} options, model {model}, url {url}")
    print(f"{'slots':<14}{'correct':>10}")
    for group in ("1-26 (A-Z)", "27-52 (a-z)", "53+"):
        if group in hits:
            v = hits[group]
            print(f"{group:<14}{sum(v):>5}/{len(v):<4}")
    if lat:
        lat.sort()
        p50 = statistics.median(lat)
        p90 = lat[min(len(lat) - 1, int(round(0.9 * (len(lat) - 1))))]
        print(f"single-request latency: p50 {p50:.0f} ms, p90 {p90:.0f} ms over {len(lat)} requests")
    for e in errors[:5]:
        print("  " + e)
    if len(errors) > 5:
        print(f"  ... {len(errors) - 5} more errors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base URL ending in /v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B-Decision")
    ap.add_argument("--options", type=int, nargs="+", default=[26, 52, 53])
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args()
    for n in a.options:
        run(a.url, a.model, n, a.timeout)


if __name__ == "__main__":
    main()
