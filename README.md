# qwen4-decision-serving

Serve colesmcintosh/Qwen4-35B-A3B-Decision (a decision-model adapter for Qwen4-35B-A3B) on the GX10 for orca-voice-nav.

Two services, see `scripts/start.sh`:

- **Infernix** on `100.73.210.77:8096` (OpenAI-compatible, plus its native `POST /v1/decide`).
- **`scripts/decide_shim.py`** on `100.73.210.77:8094`: the public endpoint. It answers `/v1/decide`, and proxies everything else to Infernix.

Alternative model: `glide/` serves fastino/GLiDE-2B beside these, on `100.73.210.77:8099/v1` (same API, see `glide/README.md`).

## `POST /v1/decide`

Request: `{ model, state, questions: { <name>: { type: 'choice' | 'noul' | 'score', instructions, criteria } } }`.
Response: `{ answers: { <name>: { type, choice, probabilities?, confidence?, ... } } }`. The `model` field is a label; the server serves one model.

### Prompt, labels and probabilities

Every question is asked with the adapter's trained prompt: the shim sends `"prompt": "hf"` to Infernix's `/v1/decide`, a field added by our Infernix patch (`infernix/0001-decide-hf-prompt.patch`, built into `~/opt/infernix-decide-hf`). Infernix then renders transformers' `DECISION_PROMPT` byte for byte as one user turn with thinking off (state, instructions, one `A. <key>: <description>` line per option, `Answer with the letter of the option that fits best (A to N) only.`; a noul ends `Answer Yes or No only.`), and reads the probabilities from the logits of the trained label tokens at the assistant's first position:

- choice: `A` to `Z` for slots 1–26, then `a` to `z` for slots 27–52;
- score: `A` to `Z`;
- noul: `Yes` / `No`.

Each label is one token in the Qwen4 tokenizer, so a lowercase slot is not read as its uppercase twin. The shim sends the options with the client's own keys: `choice` and `probabilities` use the keys exactly as sent.

Answers carry `probabilities`, `confidence` and `answer_mass`. The shim applies the adapter's calibration temperature (`adapter/decision.json`: choice 1.15, noul and score 1.0) and keeps the uncalibrated values under `raw_probabilities` (`?calibrate=0` returns them raw). Each answer says which prompt it was asked with: `"prompt": "hf"`.

### Prefix caching (`"prompt": "hf-prefix"`)

The trained prompt starts with the state, which carries the user's words, so two voice-nav steps over the same menu share no prefix and each one prefilled its whole 2–3K-token prompt (`cache 0 (0.0%)` on every decide). On this hybrid model a cache hit also needs a recurrent-state snapshot at a boundary, which a single user turn never got. Since 2026-12-13 the shim sends `"prompt": "hf-prefix"` (`infernix/0002-decide-hf-prefix.patch`, built in `~/opt/infernix-src-decide-prefix`): the same texts and labels, reordered as `{instructions}\n{option lines}\n\n` + an explicit prefix-cache boundary + `{state}\n{closing}`. Each later utterance at a menu resumes from that menu's cached prefix and prefills only the state and closing line. `--hf-prompt hf` (shim flag) or `?prompt=hf` (per request) asks with the exact trained order.

Eval nested, concurrency 1, two runs in a row (cold, then warm), TTFT from the Infernix log:

| | hf (before) cold / warm | hf-prefix (after) cold / warm |
|---|---|---|
| correct | 32/35 / 32/35 | 32/35 / 32/35 (same three misses) |
| step p50 | 289 / 290 ms | 74 / 65 ms |
| TTFT p50 / p95, all decides | 285 / 430 ms, both runs | 70 / 430 ms, 61 / 429 ms |
| prompt tokens from cache | 0 % / 0 % | 59.9 % / 61.7 % |
| hf-prefix decides only (69) | | 65 hits, TTFT p50 62 ms, p95 169 ms |

The p95 is the eval's 58-option menu, which falls back to Infernix's own prompt (state before options, so no reuse); menus of 52 or fewer options all go through `hf-prefix`.

### Stable-first menus (`"cache_boundary_after": N`)

voice-nav orders a menu stable-first: static menus and groups, then a volatile tail of per-turn shortcuts, Undo and Go back. That tail changes every turn, so the one boundary after all options never matched again (`cache 0`). Since 2026-12-13 a request may carry `"cache_boundary_after": N` (a non-negative integer; the shim checks it and passes it to Infernix with `hf-prefix` questions only; `infernix/0003-decide-cache-boundary-after.patch`, Infernix `bfa1dfa2` on branch `decide-cache-boundary` in `~/opt/infernix-src-decide-prefix`). Infernix then places an explicit cache boundary right after the first N option lines and keeps the one after all options, the same prompt bytes otherwise: a changed tail resumes from the stable head, a repeated tail from the whole menu. Without the field, or with N at or past the option count, the prompt is as before.

`scripts/probe_cache_boundary.py`: 40 stable options, a 5-option tail and a state that change on every request, 40 requests, concurrency 1, a fresh menu per run, three runs each, TTFT and cache from the Infernix log:

| | without the field (as before) | `cache_boundary_after: 40` |
|---|---|---|
| prompt tokens from cache | 0.0 % (0/40 requests hit) | 70.9 % (39/40; the first request of a menu is cold) |
| TTFT p50 | 199-200 ms | 134 ms |
| TTFT p95 | 201-203 ms | 143-150 ms |
| correct (probe) | 40/40 | 40/40 |

The same tail asked again with a new state resumes from the second boundary: 94.4 % from cache, TTFT 50-54 ms. eval nested, concurrency 1: 32/35 without the field and 32/35 with `--extra '{"cache_boundary_after":20}'`, the same three misses (the bytes are unchanged; only where snapshots are taken moves).

### More than 52 options

The trained labels stop at `z`. A question with more than 52 options is asked with Infernix's own prompt and labels (`A`–`Z`, `a`–`z`, `0`–`9`, `AA`…, up to 256), as before the patch, and its answer says `"prompt": "infernix"`. The shim logs a `WARNING` line for each such question. The adapter never trained on those labels and reads lowercase ones as uppercase, so keep menus at 52 options or fewer (the voice-nav map does). `?prompt=infernix` asks every question that way, for comparison.

`GET /v1/models` reports `max_options: 52` for each model and a `decide` note on the labels.

## Testing

```sh
# option-slot probe: the target in each slot in turn; prints a table and p50 latency
python3 -I scripts/probe_label_case.py --url http://100.73.210.77:8094/v1 --options 26 52 53
# the plugin's eval (35 utterances); variants nested, nested52, nested16, flat
cd eval/tetra && node --experimental-strip-types eval/run.ts --protocol jev --url http://100.73.210.77:8094/v1 --model Qwen4-35B-A3B-Decision --variant nested --concurrency 1
```

Expected: 26/26 in slots 1–26 and 26/26 in slots 27–52 at N = 52. At N = 53 the whole menu goes to Infernix's own prompt, and slots 27–52 drop to about 2/26.

Results on 2026-12-13 (GX10, concurrency 1). Before: the unpatched build `~/opt/infernix-qablate` with Infernix's prompt at T = 1.15. After: the patched build with `"prompt": "hf"`.

| | before | after |
|---|---|---|
| probe N = 26, slots 1–26 | 26/26, p50 131 ms | 26/26, p50 131 ms |
| probe N = 52, slots 1–26 / 27–52 | 26/26 / **1/26**, p50 230 ms | 26/26 / **26/26**, p50 156 ms |
| eval nested (27 root options; one 58-option menu, which falls back) | 32/35, step p50 347 ms | 32/35, step p50 295 ms |
| eval nested52 (menus ≤ 52) | 32/35, step p50 347 ms | **33/35**, step p50 286 ms |
| eval nested16 (menus ≤ 16) | 30/35 (SPIKE.md, not rerun) | 29/35, step p50 214 ms |
| eval flat (74 options, all fall back) | 27/35 (SPIKE.md, not rerun) | 27/35, step p50 485 ms |

## Deploy

`scripts/start.sh` starts both units: Infernix from `~/opt/infernix-decide-hf` (override with `INFERNIX_DIR`) and the shim from this checkout.

```sh
scripts/stop.sh && scripts/start.sh
curl -s http://100.73.210.77:8096/health; curl -s http://100.73.210.77:8094/v1/models
```

After changing only `scripts/decide_shim.py`, restart only the shim: `systemctl --user restart qwen4-decision-shim-8094.service`. To test a copy on a spare port first: `python3 -I scripts/decide_shim.py --upstream http://100.73.210.77:8096 --host 127.0.0.1 --port 8097`.

Rebuilding the patched Infernix: fork `eugene-kamenev/Infernix-dgx-spark-gb10`, commit `a0e95e01e` (branch `feat/qwen4-exp-ablate` in `~/opt/infernix`), plus `infernix/0001-decide-hf-prompt.patch` (`git am`), then

```sh
cmake -S <src> -B ~/opt/infernix-decide-hf/build-native -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121a -DINFERNIX_BUILD_APPS=ON -DBUILD_TESTING=OFF -DINFERNIX_BUILD_BENCHMARKS=OFF
make -C ~/opt/infernix-decide-hf/build-native -j6 infernix-serve
# prefix caching: also `git am infernix/0002-decide-hf-prefix.patch` (branch decide-hf-prefix,
# ~/opt/infernix-src-decide-prefix, built in its build-native/)
```

## Rollback

`cache_boundary_after` only (back to one boundary after all options): `INFERNIX_DIR` stays, but run the previous binary, kept as `build-native/apps/infernix-serve.d01b1650`:

```sh
scripts/stop.sh
BIN=~/opt/infernix-src-decide-prefix/build-native/apps/infernix-serve.d01b1650 scripts/start.sh
```

The shim needs no change (the old build ignores the field). To undo it in history: `git revert -m 1 <merge commit of decide-cache-boundary>`.

Prefix caching only (back to the byte-exact trained prompt, `"prompt": "hf"`, no prefix reuse):

```sh
cd ~/Projects/qwen4-decision-serving
scripts/stop.sh
git revert -m 1 <merge commit of decide-hf-prefix>   # or: git checkout c1596f4 -- scripts/decide_shim.py scripts/start.sh README.md
scripts/start.sh                                     # ~/opt/infernix-decide-hf, "prompt": "hf"
```

The new build also still serves `"hf"`, so a shim-only rollback works too: add `--hf-prompt hf` to the shim's command in `scripts/start.sh` and restart the shim unit.

Everything (back to Infernix's own prompt):

The shim and the Infernix build go back together: the unpatched build ignores `"prompt": "hf"` and would answer with its own prompt.

```sh
cd ~/Projects/qwen4-decision-serving
scripts/stop.sh
git checkout eff72e5 -- scripts/decide_shim.py scripts/start.sh   # the shim and unit before DS-1 and this change
scripts/start.sh                                                   # ~/opt/infernix-qablate, Infernix's prompt
```

(or `git revert -m 1 <merge commit>` to undo it in history). `~/opt/infernix-qablate` is untouched.
