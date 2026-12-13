# Spike: serving Qwen4-35B-A3B-Decision on the GX10

December 2026, GX10 (DGX Spark, GB10, 121 GiB unified memory). For the orca-voice-nav plugin (`tetra` branch on fedora).

## TL;DR

- **The adapter can go onto the owner's NVFP4 model with no loss from the merge itself.** The LoRA (rank 96) touches only the attention, linear-attention (GDN) and shared-expert projections. The RadixArk NVFP4 checkpoint, which the owner's server is built from, keeps exactly those modules in BF16, bit-identical to `Qwen/Qwen4-35B-A3B` (3 tensors checked byte for byte against the upstream repo). Only the routed experts are NVFP4, and the adapter leaves them alone. So merging is plain BF16 arithmetic, with no requantization.
- **Built:** a merged checkpoint, converted with the owner's own Infernix recipe (`qwen4_fq_combo`, the recipe behind `fq-combo.infernix` that 8093 serves). The result is a 23.0 GB artifact with exactly the same format mix and byte size as the owner's: `models/decision-fq-combo.infernix`.
- **Infernix already speaks the plugin's protocol.** `POST /v1/decide` is TypeSafe Jev's `systemone` shape: one state, typed questions, `choice` with `criteria` keyed by option id, at most 256 options, and per-option probabilities from one prefill. The plugin's `protocol: "jev"` client works against it unchanged. A baseline run against the owner's live 8093 server (no adapter) scored 31/35 nested and 26/35 flat, at a p50 of 376 ms per step.
- **Infernix cannot apply this LoRA at runtime.** `--lora` exists, but for Qwen4 it accepts only adapters on `lm_head` (`src/models/qwen4_exp/lora.cpp`), and it is applied at load time, not per request.
- **Running now (since 2026-12-13 03:01):** Infernix on **100.73.210.77:8096** (OpenAI-compatible + `/v1/decide`) and the calibration shim on **100.73.210.77:8094**, using 25.7 GiB of GPU memory. 8093 was stopped for it by the coordinator, with the owner's approval; 28 GiB is still available.
- **Result on the plugin's 35-utterance eval:** the adapter scored **32/35 nested** (base: 31/35), 27/35 flat (base: 26/35) and 30/35 nested16, at **358 ms p50 per step** (434 ms p90) for a 27-option, ~1,350-token question. That is a small gain over the base, not a step change. The misses left are misheard names (Lenia, snowstorm-lite, kubrick).
- **Memory:** it cannot run beside 8093 (~32 GiB): only one of them at a time. `scripts/swap.sh to-decision | to-abliterated` switches between them.

## 1. What the adapter is

Source: the model card, `adapter_config.json` and `decision.json` (in `adapter/`), plus the training repo `colesmcintosh/qwen4-35b-a3b-decision` (`decision/src/decision_template.py`, `eval_qwen4_decision.py`).

| | |
|---|---|
| Type | PEFT LoRA, `peft 0.22.0`, 439 MiB (fp32 A/B), 500 tensors = 250 modules |
| Rank / alpha | r = 96, alpha = 192, so scale = 2.0 (no rsLoRA, no DoRA). It is an exact block-concatenated "soup" of three r=32 stage adapters weighted 0.2/0.3/0.5 |
| Targets | All 40 layers: `self_attn.{q,k,v,o}_proj` (10 full-attention layers), `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` (30 GDN layers), `mlp.shared_expert.{gate,up,down}_proj` (40). Not touched: routed experts, router, `shared_expert_gate`, PLE, embeddings, `lm_head`, vision |
| Base | `Qwen/Qwen4-35B-A3B` (BF16), no revision pinned (`revision: null`) |
| Chat template | Qwen4's own (`Qwen4Tokenizer`), `enable_thinking=False`, one user turn, no system prompt |
| Prompt | transformers' `DECISION_PROMPT`: `{state}\n\n{instructions}\nA. key: desc\nB. key: desc\n…\nAnswer with the letter of the option that fits best (A to N) only.` (noul: `Answer Yes or No only.`) |
| Output | No generation: the logits at the assistant's first position, restricted to the label tokens, softmaxed with a per-type temperature. Labels: `noul` Yes/No; `choice` A–Z then a–z (**at most 52 options**); `score` A–Z |
| Calibration | `decision.json` temperatures: noul 1.0, **choice 1.15**, score 1.0 |
| Claimed quality | Self-evaluated: When2Call 93.7, EvalSafe-O*NET 87.4, HLE-MC 49.9 (3-benchmark average 74.9, Brier 0.103) vs base 60.1 / 0.310; p50 128 ms on a datacenter GPU |

Input in, output out: a state, plus up to 52 options per question, in; one probability per option out (argmax = choice). That fits the plugin exactly, except for the option count. The plugin allows up to 256, and the adapter never saw labels past `z`. The plugin's nested map has 27 root options (fits). The flat map has 74 (does not fit the trained labels, see §6).

## 2. Can Infernix load the LoRA on the NVFP4 base?

**No, not for this adapter.** Infernix (`~/opt/infernix-qablate`, fork `eugene-kamenev/Infernix-dgx-spark-gb10` @ `a0e95e01e`) has `--lora PATH` / `--lora-scale`. NVFP4×LoRA kernels exist (`src/ops/lora/nvfp4_a16_mma_lora*.cu`), up to rank 128. But the Qwen4 binding (`src/models/qwen4_exp/lora.cpp:46`) refuses any module except `lm_head`: "Qwen4Exp currently supports LoRA adapters targeting 'lm_head' only". It is also a load-time option (one adapter per process), not per request. The Inkling2 model family has wider LoRA support. Qwen4 would need that work ported.

What Infernix does have is **native `POST /v1/decide`** (`src/serve/decide.cpp`, `docs/serving.md` § Decisions). Its labels are A–Z, a–z, 0–9, then AA–ZZ bigrams, up to 256 options, with probabilities, `confidence` and `answer_mass` from one prefill, and the state prefix cached across questions. Its prompt is ignis/Jev's: a JSON system/user layout, "Apply the supplied criterion to the supplied evidence…". That is **not** the prompt the adapter was trained on (§6).

## 3. Ways to combine adapter and NVFP4 base

| Option | Memory while serving | Effort | Expected quality cost |
|---|---|---|---|
| **A. Merge into the NVFP4 checkpoint's BF16 modules, convert with the owner's `qwen4_fq_combo` recipe (done)** | ≈ 23 GB weights + ~2–5 GB KV/work + n-gram cache 2 GiB → ~26–30 GiB. Same as 8093 | Done: merge 2 min (`scripts/merge_lora_into_nvfp4.py`), conversion 11 min on CPU, 24 GB merged HF copy + 23 GB artifact on disk | The merge itself: none (BF16 add, then rounded once to BF16). Afterwards, the recipe stores the adapted modules as Infernix stores the base's: attention, GDN out and shared experts in Q8 (`q8_g32_fp16`, negligible loss), GDN q/k/v/z in NVFP4 (RHT16-MSE). The LoRA delta is ~0.6–1.5 % of each weight's norm, so on the GDN input projections part of it sits below NVFP4's rounding noise. Expect a small loss there; if it matters, a recipe override that keeps GDN q/k/v/z in Q8 (as the owner's "Dense8" artifact does) costs ~1 GB and some decode speed, which decisions don't use |
| A′. Same, but requantize from a BF16 merge | Same | More: download 70 GB of BF16, run modelopt | **None gained.** modelopt leaves these modules BF16 anyway, so A is the same result |
| B. BF16 base + adapter | ~70 GB weights + ~40 GB PLE table (model card: 72 GB GPU + 40 GB CPU) | Low (transformers + peft) | Reference quality, but **does not fit** beside anything (121 GiB total, ~95 GiB in use today) and is slow (HF eager) |
| C. FP8 base (`Qwen/Qwen4-35B-A3B-FP8`) + adapter in transformers | ~38 GB GPU + ~22 GB RAM per the card | Low–medium | Adapter applied exactly (its modules are BF16 there too). Too big to sit beside 8093; slower than Infernix |
| D. vLLM, runtime LoRA on NVFP4 | ~25–30 GB + vLLM overhead | Medium–high: needs a vLLM build with Qwen4-Exp (hyper-connections, PLE n-gram, GDN) **and** LoRA on GDN `linear_attn` modules. The vLLM on this box is root's, serving bge-m3 | Exact LoRA, logprobs available. Untested whether LoRA covers GDN layers |
| E. llama.cpp with the author's GGUF (`colesmcintosh/Qwen4-35B-A3B-Decision-GGUF`, Q4_K_M/Q8_0; client `gguf_decision_client.py`) | Q4_K_M ≈ 21 GB, Q8_0 ≈ 37 GB | Low if llama.cpp has qwen4_moe (the client says ≥ PR #33626) | Prompt and logprobs exactly as trained. Routed experts in Q4_K instead of NVFP4. Slower prefill than Infernix on GB10 |

Recommendation: **A** (built). If Infernix's prompt turns out to hurt the adapter on other tasks (it did not on the plugin eval, §4), then either a small Infernix patch giving `/v1/decide` the transformers prompt (§6), or E as the fallback.

## 4. End-to-end status

Built and running:

- `models/decision-fq-combo.infernix`: the merged model in Infernix form. It shares the owner's n-gram volume (`~/opt/models/qwen4-35b/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram`).
- `config/infernix-decision.toml`: Infernix on **100.73.210.77:8096**, model id `Qwen4-35B-A3B-Decision`. Serves OpenAI chat and native `/v1/decide`. No vision, 64K KV, concurrency 2. Thinking is off via `reasoning-effort = "none"`; the first start failed because `"off"` is not a valid value.
- `scripts/decide_shim.py`: a stdlib shim on **100.73.210.77:8094**. `/v1/decide` forwards to Infernix and applies the adapter's choice temperature of 1.15; the raw values stay under `raw_probabilities`. `?prompt=hf`, or base URL `:8094/hf/v1`, answers with the adapter's exact training prompt through chat completions. That mode gives the argmax only, because Infernix returns no logprobs, and takes at most 52 options. Every other path is proxied.
- `scripts/start.sh`, `scripts/stop.sh`: the systemd user units `qwen4-decision-8096` and `qwen4-decision-shim-8094`. `start.sh` refuses to start with less than 30 GiB available. Logs go to `logs/infernix-decision.log` and `logs/shim.log`.
- `scripts/swap.sh to-decision | to-abliterated`: switches the 35B slot between the owner's 8093 server and the decision model.
- `eval/tetra/`: the plugin's own eval runner and fixture (35 utterances), copied from fedora.

### Measurements

The plugin's `eval/run.ts`, run with `--protocol jev` at concurrency 1. Results are in `eval/tetra/eval/results/`.

| Model / prompt | nested (27 root options) | flat (74 options) | nested16 (≤ 16 options) | Step p50 / p90, nested |
|---|---|---|---|---|
| Base (8093, abliterated, no adapter), Infernix decide prompt | 31/35 | 26/35 | – | 376 / 454 ms |
| **Decision adapter**, Infernix decide prompt + T=1.15 (`:8094/v1`) | **32/35** | 27/35 | 30/35 | **358 / 434 ms** |
| Decision adapter, trained HF prompt, argmax only (`:8094/hf/v1`) | 20/35, plus 15 errors* | n/a (> 52) | 29/35 | 295 / 330 ms |
| deepseek-v4-flash, thinking off, via LiteLLM (tetra SPIKE) | 34/35 | 34/35 | – | 707 / 1108 ms |

\* All 15 errors are second steps into "All workspaces", which has 58 options. That is above the adapter's 52 labels, so the shim refuses them; every step that fit was answered correctly (20/20). With menus capped at 16 options, the trained prompt (29/35) and Infernix's prompt (30/35) score about the same. **On this eval, the prompt mismatch costs no measurable accuracy.**

Adapter misses, nested:
- "go to snow storm light" → snowstorm, not snowstorm-lite.
- "uh open the lenny a project" → none (expected misc/Lenia).
- "um open kubrick the video one" → snomed/llm-chain-entity-extraction.

Flat adds misses on picopedia, audiobook, gemma12, onnx and generation-interface. With 74 options, every label past `z` (0–9, then AA…) is one the adapter never trained on.

Sample root-level decisions, with calibrated probabilities (top 3), a ~1,350-token prompt and a cold cache:

| Said | Top answers | answer_mass | Latency |
|---|---|---|---|
| "show me the, uh, the git changes" | source control 0.970, this workspace 0.006, ports 0.003 | 0.999 | 355 ms |
| "what's the weather like tomorrow" | **None** 0.900, this workspace 0.025, ports 0.017 | 0.993 | 336 ms |
| "go to snow storm light" | All workspaces (menu) 0.828, None 0.106, ports 0.021 | 0.982 | 338 ms |
| "um open the uh the file explorer" | explorer 0.972, left sidebar 0.008, this workspace 0.005 | 0.999 | 332 ms |

A 125-token, 3-option question takes about 180 ms through the shim, and prefill runs at about 4K tokens/s. The prefix cache does not help across steps here. The utterance sits before the options in the prompt, so each step's prompt already differs from the base's near the start.

### How to use it

- Plugin settings: `decisionProtocol: "jev"`, `decisionUrl: "http://100.73.210.77:8094/v1"`. The shim ignores `decisionModel`.
- Infernix can also be called directly at `:8096/v1` with model `Qwen4-35B-A3B-Decision`, but then its probabilities are not calibrated.
- OpenAI-compatible chat is at `http://100.73.210.77:8096/v1/chat/completions`.
- Neither port has an API key, so anyone on the tailnet can reach both.

## 5. What had to stop (it is stopped now)

| Process | Memory | Why |
|---|---|---|
| `infernix-serve --config ~/opt/infernix-serve-35b-abl.toml` (port 8093, "Qwen4-35B-A3B-abliterated"), systemd **transient** user unit `infernix-qwen4-8093.service` | ~32 GiB GPU (unified) + 9–13 GiB RSS | The decision server needs ~26–30 GiB. Only 14–20 GiB was available with 8093 up, 25 GiB already in swap, and earlyoom set to kill python/vllm at 6 % free |

Nothing else needs to stop (the voice models, 8095, the bge-m3 vLLM and voice-harness all stay up).

Stop: `systemctl --user stop infernix-qwen4-8093.service`. Because the unit is transient, it disappears once stopped.

Start it again exactly as it ran (from `systemctl --user cat infernix-qwen4-8093`; this is `start_8093` in `scripts/swap.sh`, which first saves the old log to `.prev` because the unit truncates it):
```bash
systemd-run --user --unit=infernix-qwen4-8093 --working-directory=$HOME/opt/infernix-qablate \
  -E INFERNIX_EXPERTS_ON_GPU=1 -E INFERNIX_DRAFT_EXPERT_PRUNE=0 -E INFERNIX_TMP_NGRAM_PARALLEL_GATHER=1 \
  /bin/sh -c 'exec "$0" --config "$1" > "$2" 2>&1 < /dev/null' \
  $HOME/opt/infernix-qablate/build-native/apps/infernix-serve $HOME/opt/infernix-serve-35b-abl.toml $HOME/opt/infernix-serve-35b-abl.log
```
Do **not** use `~/opt/start-qwen4-35b-abliterated.sh` to restore it: that script rewrites the toml with different defaults (128K KV, concurrency 1, no vision), while the running config has 512K KV, concurrency 2 and vision on. A copy of the live toml was taken before this spike.

## 6. Open issues and what the owner needs to decide

1. **Keep the decision model running, or bring 8093 back?** Right now the decision model is up and 8093 is down, so LiteLLM's 8093 entry fails until it is restored. The two can't run together. `scripts/swap.sh to-decision` / `to-abliterated` makes it one command each way. LiteLLM's 8093 entry would be down while the decision model runs.
2. **Prompt mismatch: resolved 2026-12-13.** Infernix now has `"prompt": "hf"` on `/v1/decide` (patch in `infernix/`, build `~/opt/infernix-decide-hf`), which the shim sends: the trained prompt and labels with probabilities. Lowercase slots 27–52 went from 1/26 to 26/26; nested eval 32/35 at step p50 295 ms; see README, Testing. The original note follows. **Prompt mismatch (measured: no visible cost on this eval).** Infernix's `/v1/decide` uses ignis's JSON prompt and noul labels A/B. The adapter was trained on transformers' `DECISION_PROMPT` with Yes/No. The shim's `?prompt=hf` gives the trained prompt, but argmax only. To get trained prompt **and** probabilities, either patch Infernix (a `prompt: "hf"` request field in `decide_messages`, about 40 lines in `src/serve/decide.cpp`, plus a full rebuild of a separate clone) or use the GGUF on llama.cpp (option E).
3. **More than 52 options.** The adapter's labels stop at `z`. Infernix carries on with 0–9 and AA–ZZ, untrained for this adapter. Keep the plugin's menus at ≤ 52 options (it already nests; `maxOptions` in `buildMap`), or have the shim split a larger list into rounds.
4. **The model is big for the job.** A 35B on the GX10 costs ~30 GiB and 0.4–0.5 s per step through Infernix's decide (prefill of a ~1–3K-token prompt). The tetra SPIKE's plan (a 0.5–1.7B distilled decision model) remains the long-term answer; this adapter is a good teacher and labeller for it.
5. **Disk:** `models/` holds 47 GB (merged HF shards 24 GB, which can be deleted once the artifact is accepted; artifact 23 GB).

## Reproduce

```bash
uv venv -p 3.11 .venv && VIRTUAL_ENV=.venv uv pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.9.1 numpy safetensors huggingface_hub
hf download colesmcintosh/Qwen4-35B-A3B-Decision --local-dir adapter
.venv/bin/python -I scripts/merge_lora_into_nvfp4.py ~/opt/models/radixark-qwen4-35b-nvfp4 adapter models/decision-merged-hf
cd ~/opt/infernix-35b && ~/Projects/qwen4-decision-serving/.venv/bin/python -m tools.convert \
  --model ~/Projects/qwen4-decision-serving/models/decision-merged-hf --recipe qwen4_fq_combo \
  --components text,vision,mtp --proposal --screen-heads \
  --ngram-reuse ~/opt/models/qwen4-35b/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --name Qwen4-35B-A3B-Decision-fq-combo --out ~/Projects/qwen4-decision-serving/models/decision-fq-combo.infernix \
  --device cpu --workers 4 --max-buffered-bytes 3221225472
# eval (plugin's own runner):
cd eval/tetra && node --experimental-strip-types eval/run.ts --protocol jev --url http://100.73.210.77:8094/v1 --model Qwen4-35B-A3B-Decision --variant nested --concurrency 1
```
