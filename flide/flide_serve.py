"""`flide serve`, with one workaround for checkpoints that declare a vision tower they do not ship.

fastino/GLiDE-2B's config.json carries a vision_config but its safetensors hold no `model.visual.*` tensors, so Flide
0.2.4's Qwen3.5 loader (vision=None: "load the tower when the config has one") fails its direct read, falls back to
transformers, and refuses the 297 uninitialised tower weights. FLIDE_NO_VISION=1 makes the Qwen3.5 loader default to
vision=False (text only, as GLiDE-2B is). Everything else is `flide serve` as it is.
"""
import os
import sys

if os.environ.get("FLIDE_NO_VISION") == "1":
    from flide.backbones.qwen35 import decoder as _d

    _cls = _d.Qwen35
    _load = _cls.load.__func__

    def load(cls, model_dir, *a, vision=None, **kw):
        return _load(cls, model_dir, *a, vision=False if vision is None else vision, **kw)

    _cls.load = classmethod(load)

from flide.cli import main

if __name__ == "__main__":
    sys.argv[0] = "flide"
    sys.exit(main())
