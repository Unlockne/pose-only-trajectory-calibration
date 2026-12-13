"""Training loop for the four primary arms (requires torch + CUDA).

Orchestration only: it reads the manifest, targets and folds produced by the
earlier stages, trains one model per (fold, seed, arm) and writes a checkpoint
plus the configuration needed to re-evaluate it.

The arms differ only in the anchor passed to the loss: ``none`` (fold-global
median), ``rcmg`` (per-robot median from pose logs), ``metadata`` (declared
step-size anchor) and ``context`` (reserved comparison; not used by the paper's
primary claims).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rcmg.reproduction import protocol_manifests as fproto
from rcmg.config import (BATCH_SIZE, EPOCHS, LR_HEAD, LR_TEXT, SEEDS,
                         WEIGHT_DECAY, GRAD_CLIP)
from rcmg.model.rcmg import RCMGNet
from rcmg.reproduction.cache import cache_paths
from rcmg.training.losses import rcmg_loss

ARMS = ("none", "rcmg", "metadata")


class EpisodeDataset(Dataset):
    """Episodes with a memmapped 17x768 visual block and a tokenised instruction."""

    def __init__(self, features: np.ndarray, index: dict[str, int], episodes: list[str],
                 targets: dict[str, dict], mu: dict[str, float], tokenizer=None,
                 default_mu: float | None = None, tokens=None, tokens_mask=None,
                 token_index=None) -> None:
        self.features = features
        self.index = index
        self.episodes = episodes
        self.targets = targets
        self.mu = mu
        self.tokenizer = tokenizer
        self.default_mu = default_mu
        self.tokens, self.tokens_mask, self.token_index = tokens, tokens_mask, token_index

    def _anchor(self, source: str) -> float:
        if source in self.mu:
            return self.mu[source]
        if self.default_mu is not None:
            return self.default_mu
        raise KeyError(f"no anchor for robot {source!r}")

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, i: int):
        ep = self.episodes[i]
        t = self.targets[ep]
        if self.tokens is not None and self.token_index is not None:
            j = self.token_index[ep]
            input_ids = torch.from_numpy(self.tokens[j].astype(np.int64))
            attention = torch.from_numpy(self.tokens_mask[j].astype(np.int64))
        else:
            tok = self.tokenizer(t["instruction"], truncation=True, max_length=192,
                                 padding="max_length", return_tensors="pt")
            input_ids, attention = tok["input_ids"][0], tok["attention_mask"][0]
        return {
            "visual": torch.from_numpy(np.asarray(self.features[self.index[ep]], dtype=np.float32)),
            "input_ids": input_ids,
            "attention_mask": attention,
            "U": torch.tensor(t["U"], dtype=torch.float32),
            "delta": torch.tensor(float(np.log2(max(t["L_m"], 1e-3)) - self._anchor(t["source"])),
                                  dtype=torch.float32),
            "steps": torch.tensor(t["T"], dtype=torch.long),
            "maneuver": torch.tensor(t["maneuver"], dtype=torch.long),
        }


def load_dev_episodes(data_root: Path) -> set[str]:
    """Episodes of the curated in-domain development splits, excluded from training.

    The paper removes ``dev_core`` (2,400 trajectories) and ``dev_tail`` (400) from
    every training fold so that the in-domain positive control is never trained on.
    They are read from ``<data_root>/../manifests``; when absent, training proceeds
    on the full training robots and the deviation is reported in the run record.
    """
    dev: set[str] = set()
    man = Path(data_root).parent / "manifests"
    for name in ("train_dev_core.jsonl", "train_dev_tail.jsonl"):
        f = man / name
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dev.update(json.loads(line)["episode_ids"])
    return dev


def load_cache(out: Path) -> tuple[np.ndarray, dict[str, int]]:
    npy, idx = cache_paths(out)
    if not npy.is_file() or not idx.is_file():
        raise RuntimeError(f"visual cache missing under {out / 'cache'}; run the cache stage first")
    return np.load(npy, mmap_mode="r"), json.loads(idx.read_text(encoding="utf-8"))


def fold_anchors(train_eps: list[str], targets: dict[str, dict], robots: list[str]) -> dict[str, float]:
    """Per-robot median log-length over the robot's training pool."""
    out = {}
    for robot in robots:
        lengths = [targets[e]["L_m"] for e in train_eps if targets[e]["source"] == robot]
        if lengths:
            out[robot] = float(np.median(np.log2(np.maximum(lengths, 1e-3))))
    return out


def run(args) -> dict:
    out = Path(args.out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    targets = {r["episode_id"]: r for r in json.loads((out / "targets.json").read_text(encoding="utf-8"))}
    protocol_root = getattr(args, "protocol_root", None) or os.environ.get("RCMG_PROTOCOL_ROOT")
    dev_eps = load_dev_episodes(Path(args.data))
    if protocol_root:
        folds = fproto.load_protocol_folds(Path(protocol_root), manifest, dev_eps)
        print(f"[train] protocol {fproto.PROTOCOL_ID}: {len(folds)} folds", flush=True)
    else:
        folds = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    features, index = load_cache(out)
    tok_npy = out / "cache" / "tokens.npy"
    tok_mask_npy = out / "cache" / "tokens_mask.npy"
    tok_idx_json = out / "cache" / "tokens_index.json"
    if tok_npy.is_file():
        tokens = np.load(tok_npy, mmap_mode="r")
        tokens_mask = np.load(tok_mask_npy, mmap_mode="r")
        token_index = json.loads(tok_idx_json.read_text(encoding="utf-8"))
    else:
        tokens = tokens_mask = token_index = None
        print("[train] token cache absent: tokenising on the fly (slower)", flush=True)
    n_dev = len(dev_eps)
    print(f"[train] curated dev episodes excluded from training: {n_dev}", flush=True)

    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    wanted_folds = [f for f in (getattr(args, "folds", "") or "").split(",") if f] or list(folds)
    wanted_arms = [a for a in (getattr(args, "arms", "") or "").split(",") if a] or list(ARMS)
    wanted_seeds = [int(s) for s in (getattr(args, "seeds", "") or "").split(",") if s != ""] or list(SEEDS)
    epochs = int(getattr(args, "epochs", 0) or EPOCHS)
    limit = int(getattr(args, "limit", 0) or 0)

    written = []
    for fold_name in wanted_folds:
        fold = folds[fold_name]
        if protocol_root:
            train_eps = list(fold["source_train_episodes"])
        else:
            train_eps = [r["episode_id"] for r in manifest
                         if r["source"] in fold["train_robots"] and r["episode_id"] not in dev_eps]
        if limit:
            train_eps = train_eps[:limit]
        print(f"[train] fold={fold_name} train_episodes={len(train_eps)} "
              f"(dev excluded: {n_dev})", flush=True)
        mu_r = fold_anchors(train_eps, targets, fold["train_robots"])
        all_len = [targets[e]["L_m"] for e in train_eps]
        all_steps = [targets[e]["T"] for e in train_eps]
        mu_glob = float(np.median(np.log2(np.maximum(all_len, 1e-3))))
        step_r = {r: float(np.sum([targets[e]["L_m"] for e in train_eps if targets[e]["source"] == r])
                          / max(1, np.sum([targets[e]["T"] for e in train_eps if targets[e]["source"] == r])))
                  for r in fold["train_robots"]}
        c_meta = float(np.median(np.log2(np.maximum(all_len, 1e-3))
                                 - np.log2([step_r[targets[e]["source"]] for e in train_eps])))
        mu_meta = {r: float(np.log2(v) + c_meta) for r, v in step_r.items()}
        pool_trajs = set(fold["pool_trajectories"])
        pool_eps = [r["episode_id"] for r in manifest
                    if r["trajectory_id"] in pool_trajs and r["episode_id"] in targets]
        sup_len = [targets[e]["L_m"] for e in fold["support_episodes"] if e in targets]
        sup_steps = [targets[e]["T"] for e in fold["support_episodes"] if e in targets]
        pool_len = [targets[e]["L_m"] for e in pool_eps]
        pool_steps = [targets[e]["T"] for e in pool_eps]
        mu_r_test = float(np.median(np.log2(np.maximum(sup_len, 1e-3))))
        mu_meta_test = float(np.log2(sum(pool_len) / max(1, sum(pool_steps))) + c_meta)
        mu_test = {"none": mu_glob, "rcmg": mu_r_test, "metadata": mu_meta_test}
        for arm in wanted_arms:
            mu = {"none": {r: mu_glob for r in fold["train_robots"]},
                  "rcmg": mu_r,
                  "metadata": mu_meta}[arm]
            ds = EpisodeDataset(features, index, train_eps, targets, mu, tokenizer,
                                tokens=tokens, tokens_mask=tokens_mask,
                                token_index=token_index)
            for seed in wanted_seeds:
                run_id = f"{arm}_{fold_name}_s{seed}"
                paths = cfg_snapshot = identity = None
                if protocol_root:
                    cfg_snapshot = {"protocol_id": fproto.PROTOCOL_ID,
                                    "target": fold["target_robot"], "arm": arm, "seed": seed,
                                    "epochs": epochs, "batch_size": BATCH_SIZE,
                                    "lr_text": LR_TEXT, "lr_head": LR_HEAD,
                                    "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
                                    "augmentation": fproto.AUGMENTATION,
                                    "initialization": fproto.INITIALIZATION,
                                    "selection": fproto.SELECTION,
                                    "n_candidates": fold["n_candidates"],
                                    "source_policy": fold.get("source_policy"),
                                    "source_episodes": len(fold["source_train_episodes"]),
                                    "source_fingerprint": fold.get("source_fingerprint")}
                    paths = fproto.run_paths(out, fold["target_robot"], arm, seed, epochs)
                    identity = {"protocol_id": fproto.PROTOCOL_ID,
                                "run_id": f"{fold['target_robot']}/{arm}/{seed}",
                                "target_robot": fold["target_robot"], "arm": arm, "seed": seed,
                                "epochs": epochs,
                                "config_fingerprint": fproto.config_fingerprint(cfg_snapshot),
                                "manifest_checksums": fold["manifest_checksums"],
                                "source_policy": fold.get("source_policy"),
                                "source_fingerprint": fold.get("source_fingerprint")}
                    skip, why = fproto.should_skip(paths, identity, fproto.code_fingerprint())
                    print(f"[train] {identity['run_id']}: {why}", flush=True)
                    if skip:
                        continue
                    run_dir = paths["dir"]
                    for sub in ("logs", "manifests"):
                        paths[sub].mkdir(parents=True, exist_ok=True)
                else:
                    run_dir = out / "checkpoints" / run_id
                    if (run_dir / "model.pt").is_file():
                        continue
                run_dir.mkdir(parents=True, exist_ok=True)
                seed_info = fproto.seed_everything(seed, workers=4)
                history = []
                started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
                loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4,
                                    worker_init_fn=fproto._worker_init(seed),
                                    generator=fproto.data_loader_generator(seed))
                model = RCMGNet().to(device)
                opt = torch.optim.AdamW([
                    {"params": model.encoder.parameters(), "lr": LR_TEXT},
                    {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
                     "lr": LR_HEAD},
                ], weight_decay=WEIGHT_DECAY)
                for epoch in range(epochs):
                    t_epoch = time.time()
                    loss_sum, n_batches = 0.0, 0
                    model.train()
                    for batch in loader:
                        with torch.autocast(device_type=device, dtype=torch.bfloat16):
                            heads = model(batch["visual"].to(device, non_blocking=True),
                                          batch["input_ids"].to(device, non_blocking=True),
                                          batch["attention_mask"].to(device, non_blocking=True))
                            loss, _ = rcmg_loss(heads, maneuver=batch["maneuver"].to(device),
                                                U_star=batch["U"].to(device),
                                                delta_star=batch["delta"].to(device),
                                                steps=batch["steps"].to(device), epoch=epoch)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                        opt.step()
                        loss_sum += float(loss.detach())
                        n_batches += 1
                    history.append({"epoch": epoch + 1,
                                    "train_loss": loss_sum / max(1, n_batches),
                                    "seconds": round(time.time() - t_epoch, 2)})
                    print(f"[train]   epoch {epoch + 1}/{epochs} "
                          f"loss={history[-1]['train_loss']:.4f} {history[-1]['seconds']}s", flush=True)
                torch.save(model.state_dict(), run_dir / "model.pt")
                if protocol_root:
                    torch.save(model.state_dict(), paths["checkpoint"])
                if protocol_root:
                    (run_dir / "config.json").write_text(json.dumps(
                        {**cfg_snapshot, "fold": fold_name, "mu": mu, "mu_test": mu_test[arm],
                         "n_train": len(train_eps), "n_dev_excluded": n_dev,
                         "seed_info": seed_info, "dataset_manifest": str(out / "manifest.json")},
                        indent=1), encoding="utf-8")
                    paths["history"].write_text(json.dumps({"history": history}, indent=1),
                                                encoding="utf-8")
                    paths["run_manifest"].write_text(json.dumps(
                        {**identity, "augmentation": fproto.AUGMENTATION,
                         "initialization": fproto.INITIALIZATION,
                         "code_fingerprint": fproto.code_fingerprint(),
                         "checkpoint": str(paths["checkpoint"]),
                         "started_at": started_at,
                         "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                         "finished": True, "exit_status": 0}, indent=1), encoding="utf-8")
                else:
                    (run_dir / "config.json").write_text(json.dumps(
                        {"fold": fold_name, "arm": arm, "seed": seed, "mu": mu,
                         "mu_test": mu_test[arm], "epochs": epochs,
                         "n_train": len(train_eps), "n_dev_excluded": n_dev}, indent=1), encoding="utf-8")
                written.append(run_id)
                del model, opt
                import gc
                gc.collect()
                torch.cuda.empty_cache()
    return {"stage": "train", "runs": written, "n": len(written)}
