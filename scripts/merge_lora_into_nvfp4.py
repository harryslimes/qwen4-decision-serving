"""Merge the Qwen4-35B-A3B-Decision LoRA into the RadixArk NVFP4 checkpoint, exactly.

Every module the adapter targets (self_attn q/k/v/o, linear_attn in_proj_qkv/in_proj_z/out_proj,
mlp.shared_expert gate/up/down) is stored in BF16 in the RadixArk modelopt checkpoint (they are in
its quantization `ignore` list); only the routed experts are NVFP4, and the adapter leaves those
alone. So the merge is W_bf16 += (alpha / r) * B @ A on BF16 tensors, with no requantization.

The output directory holds symlinks to every unchanged file and copies of the shards that hold an
adapted tensor, patched in place (a BF16 tensor keeps its size, so the safetensors header and the
other tensors' offsets do not change).

Usage: python merge_lora_into_nvfp4.py BASE_DIR ADAPTER_DIR OUT_DIR
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def main() -> None:
    base, adapter_dir, out = (Path(p) for p in sys.argv[1:4])
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    assert not cfg.get("use_rslora") and not cfg.get("use_dora")
    lora = safe_open(str(adapter_dir / "adapter_model.safetensors"), "pt")
    prefix = "base_model.model."
    targets = {}
    for k in lora.keys():
        if k.endswith(".lora_A.weight"):
            mod = k[len(prefix):-len(".lora_A.weight")]
            targets[mod + ".weight"] = (k, k.replace("lora_A", "lora_B"))
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    missing = [t for t in targets if t not in index]
    assert not missing, f"adapter targets absent from base: {missing[:5]}"
    by_shard: dict[str, list[str]] = {}
    for t in targets:
        by_shard.setdefault(index[t], []).append(t)
    print(f"{len(targets)} adapted tensors in {len(by_shard)} shards, scale {scale}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for entry in base.iterdir():
        if entry.name.startswith(".") or entry.name in by_shard:
            continue
        dst = out / entry.name
        if not dst.exists():
            dst.symlink_to(entry.resolve())

    report = {"scale": scale, "tensors": {}}
    for shard, names in sorted(by_shard.items()):
        src, dst = base / shard, out / shard
        if dst.is_symlink():
            dst.unlink()
        print(f"copy {shard}", flush=True)
        shutil.copyfile(src, dst)
        data_start, hdr = header(dst)
        with open(dst, "r+b") as f:
            for name in sorted(names):
                meta = hdr[name]
                assert meta["dtype"] == "BF16", (name, meta["dtype"])
                lo, hi = meta["data_offsets"]
                f.seek(data_start + lo)
                raw = bytearray(f.read(hi - lo))
                w = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(meta["shape"])
                a_key, b_key = targets[name]
                a = lora.get_tensor(a_key).float()
                b = lora.get_tensor(b_key).float()
                delta = (b @ a) * scale
                assert delta.shape == w.shape, (name, delta.shape, w.shape)
                merged = (w.float() + delta).to(torch.bfloat16)
                rel = (delta.norm() / w.float().norm()).item()
                changed = (merged.view(torch.int16) != w.view(torch.int16)).float().mean().item()
                report["tensors"][name] = {"rel_delta_norm": rel, "frac_bf16_changed": changed}
                f.seek(data_start + lo)
                f.write(merged.contiguous().view(torch.uint8).numpy().tobytes())
        print(f"patched {len(names)} tensors in {shard}", flush=True)
    rels = [v["rel_delta_norm"] for v in report["tensors"].values()]
    report["summary"] = {"n": len(rels), "rel_delta_norm_mean": sum(rels) / len(rels), "rel_delta_norm_max": max(rels)}
    (out / "lora_merge_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
