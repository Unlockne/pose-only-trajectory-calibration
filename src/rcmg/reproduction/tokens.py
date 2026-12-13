"""Pre-tokenise every instruction once.

Tokenising inside the training loop costs more than the forward pass at this
batch size, so the token ids are computed once here and memmapped by the
dataloader.  CPU only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAX_LEN = 192


def paths(out: Path) -> tuple[Path, Path, Path]:
    d = out / "cache"
    return d / "tokens.npy", d / "tokens_mask.npy", d / "tokens_index.json"


def run(args) -> dict:
    from transformers import AutoTokenizer  # noqa: PLC0415

    out = Path(args.out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    targets = {r["episode_id"]: r for r in json.loads((out / "targets.json").read_text(encoding="utf-8"))}
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    ids = np.zeros((len(manifest), MAX_LEN), dtype=np.int32)
    mask = np.zeros((len(manifest), MAX_LEN), dtype=np.int8)
    index: dict[str, int] = {}
    for i, r in enumerate(manifest):
        enc = tok(targets[r["episode_id"]]["instruction"], truncation=True,
                  max_length=MAX_LEN, padding="max_length")
        ids[i, : len(enc["input_ids"])] = enc["input_ids"]
        mask[i, : len(enc["input_ids"])] = enc["attention_mask"]
        index[r["episode_id"]] = i
    np.save(paths(out)[0], ids)
    np.save(paths(out)[1], mask)
    paths(out)[2].write_text(json.dumps(index), encoding="utf-8")
    return {"stage": "tokens", "n": len(index), "max_len": MAX_LEN}
