# Flide beside the decision servers (spike, 2026-12-13)

[Flide](https://github.com/OmniJev/flide) (Apache-2.0, `pip install flide`, docs at https://docs.flide.org) is an inference server for Jev-style decision models: one forward pass per question, `POST /v1/systemone`, a state forked once into all of a request's questions, and an optional session cache that resumes a request from the longest prefix it shares with an earlier one. This spike ran it on the GX10 beside Infernix (8094/8096) and GLiDE's own server (8098/8099), and touched neither.

| | |
|---|---|
| decisionUrl | `http://100.73.210.77:8103/v1` (protocol `jev`, the same API as 8094 and 8099) |
| units | `flide-glide-8101` (`flide serve`, GLiDE-2B, `POST /v1/systemone`), `flide-glide-shim-8103` (`flide/decide_shim.py`) |
| start / stop | `flide/start.sh` / `flide/stop.sh` (only these two units). No warm-up needed: CUDA graphs are captured at start |
| logs | `~/Projects/qwen4-decision-serving/logs/flide-glide.log`, `flide-shim.log` (one line per decide: options, prompt tokens, resumed prefix, latency) |
| memory | 7.0 GiB of GPU memory (model 3.5, graphs 0.95, work space; `--budget 16384`); ready 30 s after start |
| runtime | `~/opt/flide-venv`: `uv venv --managed-python -p 3.12`, then `uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 torch==2.14.0 triton==3.8.0 flide==0.2.4 flide-contrib` (GLiDE's format is in `flide-contrib`) |

## GB10 support

Flide 0.2.4 installs from PyPI as a pure-Python wheel and runs on the GB10 (sm_121, aarch64, CUDA 13 through torch 2.14.0+cu130). It needs no source build. Its kernel bundle ships precompiled `sm121-triton3.8.0` and `sm121-triton3.9.0` kernels, and its code names DGX Spark (sm_121) on the small-shared-memory attention path. One thing failed, and `flide_serve.py` works around it:

- **GLiDE-2B does not load as published.** Its `config.json` carries a `vision_config`, but its safetensors hold no `model.visual.*` tensors. Flide's Qwen3.5 loader loads a vision tower whenever the config names one, so the direct read fails. The transformers fallback then leaves 297 tower weights uninitialised, and Flide refuses the model (`ValueError: ... transformers' loader left 297 weights at their initialization ... so flide does not run it`). `flide serve` has no flag to turn the tower off. `flide/flide_serve.py` is `flide serve` with `FLIDE_NO_VISION=1` making that loader default to `vision=False`. Without the variable it is plain `flide serve`.

## The Qwen4-35B-A3B-Decision adapter: does not fit

Flide serves peft adapters as they are, but it runs Qwen4 only in bf16 or from the official FP8 checkpoint (`qwen4: FP8 from the official FP8 checkpoints only (float8 experts in 128 x 128 blocks)`). It cannot read the NVFP4 Infernix files (`~/opt/models/qwen4-35b`) or the RadixArk NVFP4 checkpoint. `Qwen/Qwen4-35B-A3B-FP8` is 56.1 GiB on the Hub, and the bf16 base is 105.9 GiB. About 21 GiB was available (MemAvailable) with Infernix, GLiDE and the other GPU users up, so it was **not downloaded or started**, and nothing was stopped to make room. Two more limits apply even with the memory:

- The adapter has a `decision.json`, so Flide would serve it through its `decision` format, which renders transformers' `DECISION_PROMPT`. That prompt puts the state (the user's words) first. Flide's session cache resumes only a shared *prefix*, and the state fork shares the state across the questions of *one* request. A voice-nav step asks one question over a menu, after a state that is new every time, so neither would reuse the menu. Every step would prefill the whole prompt, as Infernix's `"prompt": "hf"` did before `hf-prefix` (step p50 289 ms). Flide has no equivalent of `cache_boundary_after` or of the menu-first `hf-prefix` order.
- With the adapter, Qwen4's `decision` labels would be the adapter's own (A–Z, then a–z, 52 at most). The shim takes `--max-options 52` for it.

To try it later, on a machine (or a moment) with ~60 GiB free: `flide serve --model Qwen/Qwen4-35B-A3B-FP8 --lora Qwen4-35B-A3B-Decision=colesmcintosh/Qwen4-35B-A3B-Decision --session-cache-gb 4 --port 8100`, then `python3 -I flide/decide_shim.py --upstream http://127.0.0.1:8100 --model-id Qwen4-35B-A3B-Decision --max-options 52 --port 8102`. This is untested. Check whether the adapter's LoRA on the shared experts reads against the FP8 checkpoint before trusting the answers.

## Shim (`decide_shim.py`)

`POST /v1/decide` (also `/decide`, `/v1/systemone` and `/hf/v1/decide`) forwards to Flide's `/v1/systemone`. It sets `model` to the served name and drops `prompt` and `cache_boundary_after`. Flide renders each family's trained prompt and labels itself, and answers under the client's own keys, so the shim maps nothing per option. It changes the following:

- `cache_boundary_after` is checked as on 8094 (400 unless it is a non-negative integer), then dropped (see above; on GLiDE nothing is cacheable anyway: bidirectional attention).
- `confidence` is the top probability, as on 8094. Flide's own, the top probability rescaled from uniform, is kept as `flide_confidence`. Probabilities are Flide's, at the model's own temperature (GLiDE 1.0). They match GLiDE's own server to about 1e-4 (e.g. 0.987648 against 0.98770).
- Each answer is marked `"prompt": "flide"`. The response has `latency_ms` (Flide's server time, which is its TTFT: one forward pass, nothing generated), `forward_ms`, `prefix_tokens` (tokens resumed from the session cache) and `shim_ms`. Flide's `meta` is dropped, and 422 becomes 400.
- `GET /v1/models` reports the served model and `max_options` (255 by default; pass `--max-options 52` for the Qwen4 adapter). `GET /health` is Flide's.

## Comparison, 2026-12-13 (GX10, concurrency 1, two runs each, one server loaded at a time)

eval/tetra (`node --experimental-strip-types eval/run.ts --protocol jev --concurrency 1`; results in `eval/tetra/eval/results/GLiDE-2B-*-flide-{1,2}.json`). Step is client-side per decide. TTFT for Flide is the response's `latency_ms`. The other rows are from the 2026-12-13 runs in `README.md` and `glide/README.md`.

| variant | server | correct (run 1 / 2) | step p50 / p95 ms | TTFT p50 / p95 ms |
|---|---|---|---|---|
| nested (27 root options) | Infernix, Qwen4-35B adapter (8094, `hf-prefix`) | 32/35 / 32/35 | 65–69 / 442 | 61–65 / 438 |
| | GLiDE's own server (8099) | 25/35 / 25/35 | 123–125 / 185 | 119–120 / 180 |
| | **Flide, GLiDE-2B (8103)** | 25/35 / 25/35 | **71–73 / 97–104** | **67–69 / 93–97** |
| flat (74 options) | Infernix, Qwen4-35B | 27/35 / 27/35 | 483 / 496–511 | 478–480 / 492–506 |
| | GLiDE's own server | 33/35 / 33/35 | 229 / 235–237 | 224 / 227–230 |
| | **Flide, GLiDE-2B** | **33/35** / 33/35 | **116 / 118–126** | **112 / 114–116** |
| nested16 | Infernix, Qwen4-35B | 32/35 / 32/35 | 71 / 266–279 | 67 / 262–275 |
| | GLiDE's own server | 22/35 / 22/35 | 80–81 / 102–103 | 76 / 98 |
| | **Flide, GLiDE-2B** | 23/35 / 23/35 | **49–50 / 90–91** | **45 / 58–59** |

Flide gives the same answers as GLiDE's own server on nested and flat (every utterance the same). On nested16 one utterance flips: "rag lens, the new version" now reaches `interpretability/raglens-new-version` instead of `None of these`. This comes from bf16 numerics near a tie, not from a different prompt.

Probe (`scripts/probe_cache_boundary.py --boundary 40 --log <shim log>`: 40 stable options, plus a 5-option tail and a state that change every request, 40 requests, a fresh menu per run, about 630 tokens):

| | Infernix Qwen4 (8094, boundary 40) | GLiDE's own (8099) | Flide GLiDE-2B (8103) |
|---|---|---|---|
| correct | 40/40 | 40/40 (rerun today: 40/40) | 40/40 ×3 |
| TTFT p50 | 134–137 ms (70.9 % from cache) | 60–61 ms (today: 64 ms) | **38.5–39.9 ms** |
| TTFT p95 | 144–225 ms | 63–99 ms (today: 126 ms) | **40.4–41.9 ms** |
| client p50 / p95 | 137–140 / 147–228 ms | 63–67 / 67–130 ms | **41–43 / 44–45 ms** |

Cold, after a process start: Flide is ready 30 s after `flide/start.sh` (8.9 s to load, about 20 s of CUDA-graph capture; the kernels come precompiled). Its first request takes 160 ms, and every later one runs at warm speed (19 ms for a 71-token, 3-option question). GLiDE's own server needs 1.5 s on its first request (20 s with an empty Triton cache) and `glide/warmup.sh`. A new menu costs Flide nothing extra, because nothing is cached. Infernix's first request on a new menu is ~200 ms.

## Recommendation

- **Qwen4 decision adapter: keep Infernix and its shim.** Flide cannot serve the adapter here: no NVFP4, and its FP8 base needs ~56 GiB where ~21 GiB is free. Even served, its state-first prompt would lose the menu prefix cache that gives Infernix its 65–74 ms nested steps. Qwen stays the most accurate on nested menus (32/35).
- **GLiDE-2B: replace GLiDE's own server (8098/8099) with Flide (8101/8103).** The answers are the same, the speed is 1.7–2.3× (step p50 71 against 123 ms nested, 116 against 229 ms flat, probe TTFT 39 against 60–64 ms), and the p95 is flat. It needs no warm-up, at ~7 GiB against ~5 GiB. Both run now. Point voice-nav's GLiDE `decisionUrl` at `http://100.73.210.77:8103/v1`, then `glide/stop.sh` frees ~5 GiB. Nothing else changes: the API is the same. GLiDE's licence still applies (Fastino Community License; see `glide/README.md`).
- Between the models, nothing changes from `glide/README.md`: GLiDE is best on flat menus (33/35, now 116 ms), and Qwen on nested ones.

## On a Mac (MLX)

Flide 0.2.1+ runs on Apple silicon through MLX: `uv pip install flide flide-contrib` installs `mlx>=0.32` there, and `--device mlx` is the default on a Mac. The MLX engine runs Qwen3.5 dense text models and the decision models built on them (also LFM2/LFM3). It has no CUDA graphs, no session cache, no LoRA and no images yet. In practice:

- **GLiDE-2B** (Qwen3.5-2B, text only, bidirectional attention, which the MLX stream supports) should run: `flide serve --model fastino/GLiDE-2B --name GLiDE-2B --port 8101`, then `python3 -I flide/decide_shim.py --upstream http://127.0.0.1:8101 --host 127.0.0.1 --port 8103`. This was not tested here (no Mac). The MLX Qwen3.5 backbone is text-only, so the vision-tower workaround should not be needed. If it is, run it through `flide/flide_serve.py` the same way. ~4 GB of unified memory in bf16; `--quantize int8` halves the weights (float16 then).
- **Qwen4-35B-A3B-Decision** does not run on a Mac under Flide: Qwen4 (MoE) is not among the MLX backbones, and Flide refuses LoRA adapters there (`... is a LoRA adapter, which flide does not run on a Mac yet`).
- Expect slower steps than on the GB10, because there are no CUDA graphs and the prompt is recomputed every time (no session cache, and GLiDE could not use one anyway).

## Rollback

`flide/stop.sh` stops both units and frees ~7 GiB. Nothing else depends on them. The venv (`~/opt/flide-venv`) and `~/.cache/flide` can be deleted.
