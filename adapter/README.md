---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
library_name: peft
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
datasets:
  - LocalLLaMA/typed-decisions
  - tasksource/tasksource-jev-typed-decisions
  - nvidia/When2Call
  - m-a-p/SuperGPQA
  - TIGER-Lab/MMLU-Pro
tags:
  - decision-model
  - decision-index
  - system-one
  - qwen4
  - moe
  - lora
  - calibrated-probabilities
model-index:
  - name: Qwen4-35B-A3B-Decision
    results:
      - task:
          type: text-generation
          name: Typed Decision (noul / choice / score)
        dataset:
          name: Self-evaluated public benchmarks (EvalSafe-O*NET, When2Call, HLE-MultiChoice; 10,513 decisions)
          type: mixed
        metrics:
          - type: decision_score
            value: 74.92
            name: Self-evaluated 3-public-benchmark average
          - type: brier_score
            value: 0.1028
            name: Self-evaluated 3-public-benchmark Brier score (lower is better)
          - type: decision_score
            value: 87.44
            name: EvalSafe-O*NET (n=6,581, ECE 0.0104)
          - type: decision_score
            value: 93.71
            name: When2Call (n=3,423, ECE 0.0132)
          - type: decision_score
            value: 49.88
            name: HLE-MultiChoice (n=509, NHR 97.04%, ECE 0.4527, decline 96.66%)
---

# Qwen4-35B-A3B-Decision

**Open-Weight Native Hugging Face Decision Model** fine-tuned from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total / 3B active MoE with Per-Layer Embeddings and hybrid Gated DeltaNet + sparse attention).

Instead of generating chain-of-thought prose or parsing brittle JSON, **Qwen4-35B-A3B-Decision** outputs calibrated probability distributions in a **single forward pass** (~110–130 ms on GPU) for all three native Hugging Face `pipeline("decision")` primitives:

- **`noul`** — calibrated binary verification (`Yes` / `No`)
- **`choice`** — calibrated categorical routing, tool selection, and abstention (`A`–`Z`, `a`–`z`)
- **`score`** — calibrated ordinal scoring with expected value and confidence (`A`–`Z`)

This repository ships the consolidated exact 3-stage LoRA soup (`adapter_model.safetensors`, `r=96`, 439 MiB) plus its OOD-calibrated [`decision.json`](decision.json) (`T = {"noul": 1.0, "choice": 1.15, "score": 1.0}`), ready to load with standard `peft` and Hugging Face `transformers` `pipeline("decision")`.

Full training, evaluation, calibration, and turnkey benchmark reproduction code (`build_eval_suite.py --download --public-only` + `eval_qwen4_decision.py --adapter-id colesmcintosh/Qwen4-35B-A3B-Decision --mode full --public-only`): [`colesmcintosh/qwen4-35b-a3b-decision`](https://github.com/colesmcintosh/qwen4-35b-a3b-decision).

---

## Benchmarks (Public Datasets Only)

`3-benchmark avg` and `3-benchmark Brier` renormalize the published Decision Index v2.1 weights on the three public benchmarks only (`0.15` EvalSafe-O\*NET, `0.10` When2Call, `0.15` HLE-MultiChoice, divided by `0.40`). **`74.92` is a self-evaluated 3-public-benchmark average** on the shipped `r=96` soup (choice T=1.15, `10,513` decisions). The official Decision Index is a separate six-benchmark score. The training code's scorer checks six-benchmark arithmetic on its d1.3-ultra reference inputs at `76.434`, which is a different statistic from the `76.00` three-benchmark renormalization of the rounded public sub-scores below.

### Published Artificial Analysis sub-scores

These figures are cited from Artificial Analysis. This repository did not recompute them. `3-of-6 renormalization` applies the same three-benchmark formula to the published sub-scores and is separate from the official Decision Index. Brier is omitted because this repository does not have published Brier scores for these rows.

| Model | Type | EvalSafe-O\*NET | When2Call | HLE-MC | 3-of-6 renormalization | Reported latency |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| *baseten/bison-1* *(published AA)* | Decision (31B) | 93.5 | 98.4 | 50.8 | 78.71 | 154 ms |
| *liquid/d1.3-ultra* *(published AA)* | Decision | 89.7 | 97.0 | 48.3 | 76.00 | 191 ms |
| *Claude Haiku 5.5 (Max)* *(published AA)* | Frontier LLM | 90.6 | 84.3 | 54.9 | 75.64 | 32,300 ms |

### Self-evaluated public suite and training progression

Evaluated with strict zero train/test overlap on the three public benchmarks (**10,513** decisions on the full suite: `6,581` EvalSafe-O\*NET, `3,423` When2Call, `509` HLE-MultiChoice; **1,484** on the fast slice: `600` + `375` + all `509`):

| Model | Type | EvalSafe-O\*NET (15%) | When2Call (10%) | HLE-MC (15%) | 3-benchmark avg | 3-benchmark Brier ↓ | Latency (p50) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B-Decision r=96 soup (choice T=1.15, full 10,513)** | **Native HF Decision** | **87.44** | **93.71** | **49.88** | **74.92** | **0.1028** | **128.5 ms** |
| Stage 3 (`v3_cal`, choice T=1.1, fast 1,484) | Native HF Decision | 84.94 | 95.20 | 50.05 | 74.42 | 0.1065 | 109.4 ms |
| Stage 2 (`v2_cal`, fast 1,484) | Native HF Decision | 85.46 | 94.90 | 50.17 | 74.58 | 0.1053 | 117.6 ms |
| Stage 1 (`v1_cal`, fast 1,484) | Native HF Decision | 86.33 | 93.34 | 47.26 | 73.43 | 0.1217 | 116.1 ms |
| Base `Qwen/Qwen4-35B-A3B` *(zero-shot, fast 1,484)* | Base MoE | 80.06 | 69.12 | 34.15 | 60.11 | 0.3099 | 110.5 ms |

### Live OpenRouter Head-to-Head (Exact Same 1,484 Public Decisions, 0 HTTP Errors)

All 5 commercial Decision Models were queried live via OpenRouter's Decisions API on the frozen public fast slice (`600` EvalSafe-O\*NET + `375` When2Call + all `509` HLE-MultiChoice = `1,484` decisions per model, `0` HTTP errors, `0` missing probabilities). The local row is **Stage 3 (`v3_cal`, choice T=1.1)**, single pass. The released `r=96` soup (choice T=1.15) has not been run on this slice. Ranks below are Stage 3 ranks.

| Rank | Model | 3-benchmark avg | EvalSafe-O\*NET (`n=600`) | When2Call (`n=375`) | HLE-MC (`n=509`) | 3-benchmark Brier ↓ |
| :---: | --- | :---: | :---: | :---: | :---: | :---: |
| 1 | `baseten/bison-1-20261120` | **77.87** | **91.36** | **98.35** | **50.72** | **0.0965** |
| 2 | `liquid/d1.3-ultra-20261130` | 75.18 | 87.36 | 97.32 | 48.24 | 0.1209 |
| 3 | **Stage 3 (`v3_cal`, choice T=1.1, single pass)** | **74.42** | 84.94 | 95.20 | 50.05 | **0.1065** |
| 4 | `typesafe/jev-1.14-20261014` | 72.12 | 90.21 | 85.73 | 44.95 | 0.1658 |
| 5 | `google/gemini-decision-1-20261111` | 70.36 | 84.52 | 81.72 | 48.63 | 0.1554 |
| 6 | `nace-ai/drex-max-20261016` | 68.86 | 85.29 | 85.95 | 41.03 | 0.2103 |

*Weighting: `3-benchmark avg` and `3-benchmark Brier` use `(0.15 * EvalSafe-O\*NET + 0.10 * When2Call + 0.15 * HLE-MultiChoice) / 0.40`. Like-for-like on the 1,484 slice, Stage 3 (`74.42` / `0.1065`) versus base (`60.11` / `0.3099`) is **+14.31 pts** and a **65.6%** lower Brier score. Unweighted means on that slice are **`76.73`** (Stage 3) and **`61.11`** (base). The full-suite unweighted mean is **`77.01`** on 10,513 decisions; comparing it with the base's fast-slice `61.11` is a cross-set comparison, as is `74.92` / `0.1028` versus `60.11` / `0.3099` (`+14.81` pts, `66.8%` Brier). Stage 1 p50 is `116.05` ms in the source eval (shown as `116.1` ms).*

### Note on Synthetic Internal Diagnostics

Artificial Analysis does not publicly release its private **AA-Paperclip**, **AA-Symmetry**, or **AA-Omniscience** evaluation datasets. During development, we also ran **synthetic internal diagnostic datasets** (multi-step rubric extraction and paraphrase/negation symmetry generators in the code repository) to stress-test multi-span extraction and invariance. **Those synthetic datasets are not official Artificial Analysis benchmarks and are intentionally excluded from the benchmark tables and `model-index` above.**

### Key Highlights
- **Like-for-like on the 1,484-decision fast slice:** Stage 3 (`v3_cal`, choice T=1.1) is **+14.31 pts** (`74.42` vs `60.11`) and **65.6%** lower Brier (`0.1065` vs `0.3099`) against zero-shot `Qwen/Qwen4-35B-A3B`. The shipped soup's full-suite single-pass latency is `128.5` ms p50 at `1,274` median prompt tokens.
- **Cross-set comparison:** full-suite soup `74.92` / `0.1028` (10,513 decisions, choice T=1.15) versus base fast-slice `60.11` / `0.3099` (1,484 decisions) is an arithmetic gap of `+14.81` pts and `66.8%` Brier across different sets.
- **Calibration:**
  - **EvalSafe-O\*NET (`n = 6,581`)**: `DS = 87.44`, `Brier = 0.1001`, **`ECE = 0.0104`** (`1.04%`).
  - **When2Call (`n = 3,423`)**: `DS = 93.71`, `Brier = 0.0538`, `Acc = 92.8%`, **`ECE = 0.0132`** (`1.32%`).
  - **HLE-MultiChoice (`n = 509`)**: full-run **`ECE = 0.4527`**. The model declines **`96.66%`** of items (non-hallucination rate `97.04%`, `DS = 49.88`). ECE is computed on non-declined answers only, so `0.4527` is the error on the answered minority. The sub-1.5% ECE figures apply to EvalSafe-O\*NET and When2Call.
- **HLE-MultiChoice, same 509 items:** shipped soup `DS = 49.88`. Live `liquid/d1.3-ultra-20261130` scores `48.24` on that set. On the 1,484-slice 3-benchmark average, Stage 3 (`74.42`) is `0.76` pts behind that live run (`75.18`). The OpenRouter #3 overall / #2 lowest Brier ranks are Stage 3 (`v3_cal`, choice T=1.1). The released adapter has not been run on that slice.
- **Bit-Exact Native HF `DecisionPipeline` Equivalence**: `unpadded_diff = 0.000000` between standalone `pipeline("decision")` and direct forward logits.

---

## Training & Calibration Method

1. **Zero-Thinking Logit-First Contract**: Uses Qwen4's native chat template (`enable_thinking=False`) with native Hugging Face `DecisionConfig` label tokens (`Yes`/`No` for `noul`, `A`–`Z`/`a`–`z` for `choice`, `A`–`Z` for `score`), shipping `decision.json` without overriding `Qwen4Tokenizer`.
2. **Native BF16 MoE LoRA (Zero Router Drift)**:
   - Trained directly in native **BF16** (avoiding `torch.amp.autocast` to preserve FP32 Gated DeltaNet SSM recurrence) across all 250 language-model `self_attn` (`q/k/v/o_proj`), `linear_attn` (`in_proj_qkv/in_proj_z/out_proj`), and `mlp.shared_expert` (`gate/up/down_proj`) projections across all 40 layers.
   - All 256 routed MoE experts, MoE routers (`mlp.gate`, `shared_expert_gate`), PLE embeddings, and vision blocks stay frozen (`0` router drift).
3. **3-Stage Progressive Training & Exact Rank-96 LoRA Soup**:
   - **Stage 1 (`22,465` examples, `lr=8e-5`)**: Multi-primitive decision foundation ([`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), [`tasksource/tasksource-jev-typed-decisions`](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions), [`nvidia/When2Call`](https://huggingface.co/datasets/nvidia/When2Call) train, synthetic rubric verification, and symmetry pairs). The synthetic rubric and symmetry pairs are generated in the code repository and have no Hub dataset id.
   - **Stage 2 (`19,597` examples, `lr=3.5e-5`)**: Multi-span date/rubric auditing, negated-evidence minimal pairs, full real-distractor `When2Call` train, and **Base-probed frontier epistemic self-calibration** ([`m-a-p/SuperGPQA`](https://huggingface.co/datasets/m-a-p/SuperGPQA) + [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)) teaching calibrated abstention.
   - **Stage 3 (`16,170` examples, `lr=2.0e-5 → 1.6e-5`)**: Multi-span tenure arithmetic, boundary band summation, rebalanced tool calling, and heavily weighted multi-view symmetry (`sym_weight=3.5`, `5,079` paired views).
   - **Exact Zero-Cross-Term Consolidation**: The three `r=32` stage adapters (`0.20·v1 + 0.30·v2 + 0.50·v3`) are algebraically block-concatenated into a single exact `r=96, lora_alpha=192` PEFT adapter ($A = [A_1; A_2; A_3]$, $B = [0.20 B_1, 0.30 B_2, 0.50 B_3]$, max matrix deviation `2.33e-9` across all 250 layers).
   - **Unseen-Domain OOD Temperature Calibration**: Per-primitive temperatures tuned on strictly unseen-domain OOD calibration data (`min_temp=1.0`, `cal_DS = 84.39`) → `{"noul": 1.0, "choice": 1.15, "score": 1.0}`.

---

## Quickstart

Requires `transformers` with `DecisionPipeline` and `Qwen4Moe` support, pinned to the same versions as [`decision/requirements.txt`](https://github.com/colesmcintosh/qwen4-35b-a3b-decision/blob/main/decision/requirements.txt) (`transformers` commit `08641c5b43aff7e606734299c606e3a62171bc5f`, `peft==0.22.0`):

```bash
pip install "transformers @ git+https://github.com/huggingface/transformers.git@08641c5b43aff7e606734299c606e3a62171bc5f" "peft==0.22.0" "kernels>=0.19.1,<0.20.0" "flash-linear-attention>=0.6.0" "tiktoken>=0.9.0"
```

```python
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoTokenizer, DecisionConfig, Qwen4MoeForConditionalGeneration, pipeline

BASE_ID = "Qwen/Qwen4-35B-A3B"
ADAPTER_ID = "colesmcintosh/Qwen4-35B-A3B-Decision"

# 1. Load base Qwen4-35B-A3B (auto-offloads 40 GB PLE table to CPU RAM on 80-96 GB GPUs)
tok = AutoTokenizer.from_pretrained(BASE_ID, trust_remote_code=True)
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    BASE_ID, dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True
)

# 2. Load & merge the single consolidated Decision LoRA adapter
model = PeftModel.from_pretrained(base, ADAPTER_ID).merge_and_unload().eval()

# 3. Run native Hugging Face pipeline("decision")
dcfg = DecisionConfig.from_file(hf_hub_download(ADAPTER_ID, "decision.json"))
decide = pipeline("decision", model=model, tokenizer=tok, decision_config=dcfg)

result = decide({
    "state": (
        "Customer ticket #4411: I was billed twice on my Visa ending in 4019 for "
        "invoice #4411 ($249.00) this morning. Please refund the duplicate charge."
    ),
    "questions": {
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "billing": "Payments, invoices, duplicate charges, and refunds",
                "technical": "Application crashes, bugs, and outages",
                "sales": "Upgrades, quotes, and enterprise pricing",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this request?",
            "criteria": ["low", "medium", "high"],
        },
        "refund_requested": {
            "type": "noul",
            "instructions": "Is the customer explicitly requesting a refund?",
        },
    },
})
print(result)
```

> **Tip for 48–80 GB GPUs (FP8 Base):** Because all 250 LoRA-adapted modules remain in pure BF16 inside [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`modules_to_not_convert`), you can also load `BASE_ID = "Qwen/Qwen4-35B-A3B-FP8"` directly (~60 GB total, ~38 GB GPU VRAM with CPU PLE offload) with zero re-quantization of the LoRA weights.

---

## Hardware Requirements

| Configuration | Base Model | GPU VRAM | System RAM | Notes |
| --- | --- | :---: | :---: | --- |
| **1× H200 (141 GB)** | `Qwen/Qwen4-35B-A3B` (BF16) | ~112 GB | ~10 GB | Full model + PLE table resident in VRAM (~110–130 ms p50). |
| **1× RTX PRO 6000 (96 GB) / A100 (80 GB)** | `Qwen/Qwen4-35B-A3B` (BF16) | ~72 GB | ~40 GB | `device_map="auto"` keeps all transformer/MoE weights on GPU and offloads only the 40 GB PLE table to CPU RAM. |
| **1× L40S / RTX 6000 Ada / A6000 (48 GB)** | `Qwen/Qwen4-35B-A3B-FP8` | ~38 GB | ~22 GB | FP8 experts + BF16 attention/DeltaNet/shared experts with CPU PLE offload. |

---

## License & Citation

Released under the [Apache-2.0 License](LICENSE).

```bibtex
@misc{mcintosh2026qwen4decision,
  title  = {Qwen4-35B-A3B-Decision: Open-Weight Native Hugging Face Decision Model},
  author = {McIntosh, Cole},
  year   = {2026},
  url    = {https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision}
}
```
