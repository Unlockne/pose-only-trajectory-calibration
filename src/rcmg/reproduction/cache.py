"""Build the frozen DINOv2 visual cache: one 17x768 block per episode.

The encoder is frozen, so its features are computed once and reused by every arm,
fold and seed.  The cache is stored as a single ``float32`` matrix
``[N, 17, 768]`` plus an ``episode_id -> row`` index, and is read through
``numpy.memmap`` so that many dataloader workers can share it without pickling
archive handles (which corrupts zip-based ``.npz`` caches).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def cache_paths(out: Path) -> tuple[Path, Path]:
    return out / "cache" / "dino.npy", out / "cache" / "dino_index.json"


def run(args) -> dict:
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModel  # noqa: PLC0415

    from rcmg.data.lcvn import frame_path  # noqa: PLC0415

    out = Path(args.out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    limit = int(getattr(args, "limit", 0) or 0)
    if limit:
        manifest = manifest[:limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

    rows = np.empty((len(manifest), 17, 768), dtype=np.float32)
    index: dict[str, int] = {}
    with torch.no_grad():
        for i, r in enumerate(manifest):
            img = Image.open(frame_path(args.data / r["split"] / r["episode_id"])).convert("RGB")
            x = torch.from_numpy(np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0)
            x = (x.permute(2, 0, 1)[None].to(device) - 0.5) / 0.5
            tokens = model(x).last_hidden_state  # [1, 1+P, 768]
            n_patch = tokens.shape[1] - 1
            g = int(round(n_patch ** 0.5))
            if g * g != n_patch:
                raise RuntimeError(f"unexpected patch count {n_patch}; expected a square grid")
            patch = tokens[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2)
            grid = torch.nn.functional.adaptive_avg_pool2d(patch, (4, 4)).flatten(2).transpose(1, 2)
            rows[i] = torch.cat([tokens[:, :1], grid], dim=1)[0].cpu().numpy()
            index[r["episode_id"]] = i

    npy, idx = cache_paths(out)
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, rows)
    idx.write_text(json.dumps(index), encoding="utf-8")
    return {"stage": "cache", "n": len(index), "array": str(npy), "index": str(idx)}
