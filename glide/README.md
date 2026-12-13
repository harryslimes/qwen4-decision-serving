# GLiDE-2B beside the Qwen4 decision server

[fastino/GLiDE-2B](https://huggingface.co/fastino/GLiDE-2B) is a 1.88B decision model (Qwen3.5-2B base, bf16). It takes a System One request (`state` and typed `questions` with `criteria`) and returns a probability for every option from a 255-way readout at the last prompt token, so it generates nothing. It runs here beside the Qwen4-35B adapter (8094/8096), which these scripts never touch.

| | |
|---|---|
| decisionUrl | `http://100.73.210.77:8099/v1` (protocol `jev`, the same as 8094) |
| units | `glide-decision-8098` (GLiDE's own `glide.server`, `POST /v1/systemone`), `glide-decision-shim-8099` (`glide/decide_shim.py`) |
| start / stop | `glide/start.sh` then `glide/warmup.sh`; `glide/stop.sh` (stops only these two units) |
| logs | `logs/glide.log`, `logs/glide-shim.log` (one line per decide: options, prompt tokens, latency) |
| memory | ~4.8 GB of GPU memory, 23 s to load |
| model | `hf download fastino/GLiDE-2B --local-dir ~/opt/models/GLiDE-2B` (`GLIDE_MODEL`) |
| runtime | `~/opt/glide-venv` (`GLIDE_VENV`): `uv venv --managed-python -p 3.12` (Triton needs `Python.h`, which the system 3.12 lacks), `torch==2.14.0 triton==3.8.0` from the cu130 index, then the model's `requirements.txt` (transformers 5.17.0, flash-linear-attention 0.5.2) |

## Model card, in short

- **Prompt:** one chat user turn per question: `Context:\n{state}\n\nQuestion: {instructions}\n\nOptions:\n(A) key: description\n...`, then `Think it through briefly, then answer with the option letter only.`, an empty thought, and `Answer: (`. Labels are `A`–`Z`, then `AA`, `AB`, … (255 codes). The answer is read at the final `(`.
- **Output:** `choice` (the client's key), `probabilities` `{key: p}` over all options (they sum to 1; temperature 1.0 from `decision_config.json`), and `confidence`. Here `confidence` is the top probability minus the second; the 8094 shim's `confidence` is the top probability. noul and score are also supported. The model accepts up to 255 options and 40,000 tokens.
- **Runtime:** the reference Python package (`glide/` in the model repo) on transformers with bf16 SDPA, a FastAPI/uvicorn server, and micro-batching (`GLIDE_MAX_BATCH` 16). It loads no vision encoder, because this checkpoint has none.
- **Licence:** the Fastino Community License, plus Apache-2.0 for the Qwen3.5-2B base. Evaluation, testing and research are free. Commercial production use needs a commercial agreement if the entity's annual revenue is over US$10M, and any commercial use must display "Built with Fastino GLiDE". Derivatives stay under the same licence.
- **Prefix caching: not possible.** `attention_mode` is `noncausal_full_attention`: the full-attention layers attend both ways over the whole prompt, so a token's state depends on what comes after it and no prefix can be reused. The shim checks `cache_boundary_after` (400 unless it is a non-negative integer) and then drops it. Each question is one forward pass over the whole prompt.

## Shim (`decide_shim.py`)

`POST /v1/decide` (also `/decide`, `/v1/systemone` and `/hf/v1/decide`) forwards to GLiDE's `/v1/systemone` without `model`, `prompt` or `cache_boundary_after`. It marks each answer `"prompt": "glide"`, keeps the client's option keys, returns `latency_ms` (GLiDE's server time, which equals its TTFT because nothing is generated) and `shim_ms`, and maps 422 to 400. `GET /v1/models` reports one model, `GLiDE-2B`, with `max_options` 255. `GET /health` is GLiDE's.

## Comparison, 2026-12-13 (GX10, concurrency 1, both servers up, two runs each)

The table shows eval/tetra (`node --experimental-strip-types eval/run.ts --protocol jev --concurrency 1`). Step latency is client-side per decide. TTFT for Qwen comes from the Infernix log; for GLiDE it is the response's `latency_ms`. Qwen ran with prefix caching (`hf-prefix`). Its run 1 was not cold, because these menus were already cached from earlier evals.

| variant | model | correct (run 1 / 2) | step p50 / p95 ms | TTFT p50 / p95 ms |
|---|---|---|---|---|
| nested (27 root options) | Qwen4-35B adapter | 32/35 / 32/35 | 65–69 / 442 | 61–65 / 438 |
| | GLiDE-2B | 25/35 / 25/35 | 123–125 / 185 | 119–120 / 180 |
| flat (74 options) | Qwen4-35B adapter | 27/35 / 27/35 | 483 / 496–511 | 478–480 / 492–506 |
| | GLiDE-2B | **33/35** / 33/35 | 229 / 235–237 | 224 / 227–230 |
| nested16 | Qwen4-35B adapter | 32/35 / 32/35 | 71 / 266–279 | 67 / 262–275 |
| | GLiDE-2B | 22/35 / 22/35 | 80–81 / 102–103 | 76 / 98 |

- **Nested misses:** all 10 GLiDE misses on nested end at the root with `None of these`, for projects that sit inside a group, such as "go to snow storm light" and "open L M eval harness". GLiDE does not guess that a group holds the item. With every item listed (flat) it gets 33/35, the best score of either model on any variant. Its two flat misses are "snow storm light" → snowstorm, which Qwen also misses, and "run the tests again" → `agents/burr_test` where none was expected.
- **Latency:** GLiDE recomputes the whole prompt every time, at about 11K tokens/s (1,335 tokens in 119 ms; 74 options in 224 ms). Its latency therefore grows with menu size and is very stable. Qwen is faster on cached menus and much slower on uncached ones.

Probe (`scripts/probe_cache_boundary.py --boundary 40`: 40 stable options, plus a 5-option tail and a state that change every request, 40 requests, a fresh menu per run, about 630 tokens):

| | Qwen4-35B (8094, cache_boundary_after 40) | GLiDE-2B (8099) |
|---|---|---|
| correct | 40/40, 40/40 | 40/40, 40/40 |
| TTFT p50 | 134–137 ms (70.9 % from cache) | 60–61 ms (no cache) |
| TTFT p95 | 144–225 ms | 63–99 ms |
| client p50 / p95 | 137–140 / 147–228 ms | 63–64 / 67–106 ms |
| cold | first request of a new menu: ~200 ms | first request after a process start: 1.5 s (Triton kernels; ~20 s the very first time with an empty `~/opt/glide-triton-cache`), then as warm |

Neither server slowed the other while idle: Qwen's numbers with GLiDE up match those taken before it (nested step p50 65–74 ms, probe TTFT p50 134 ms). They share the GPU, so decides sent to both at the same moment will slow each other.
