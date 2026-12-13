"""Evaluate one checkpoint and save the raw quantities every analysis needs.

For each (arm, fold, seed) the evaluation produces, per test episode:

* the four head tensors' argmax/median readouts under the locked decoder,
* the picked unit shape and step count (so variants can be re-scored offline),
* both anchors (the robot's pose anchor and the fold's global median).

Counterfactual variants are then pure arithmetic on these saved arrays; no model
is re-run, and no variant can silently use a different shape.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def _readout(model, batch, device, mu):
    import torch  # noqa: PLC0415

    with torch.no_grad():
        out = model(batch["visual"].to(device), batch["input_ids"].to(device),
                    batch["attention_mask"].to(device))
    m = out["m"].argmax(-1)
    k_sub = out["j"].shape[-1]
    j_prob = out["j"].gather(1, m[:, None, None].expand(-1, 1, k_sub)).squeeze(1)  # [B, K]
    j = j_prob.argmax(-1)
    dl = out["dl"][torch.arange(len(m)), m, j]
    from rcmg.evaluation.decode import quantiles  # noqa: PLC0415

    delta = quantiles(dl.detach().float().cpu().numpy(), (0.5,))[:, 0]
    U = out["U"].detach()[m, j].cpu().numpy()
    T = out["t"].argmax(-1) + 1
    return delta, U, T.detach().cpu().numpy()


def run(args) -> dict:
    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from rcmg.model.rcmg import RCMGNet  # noqa: PLC0415
    from rcmg.training.train import EpisodeDataset, load_cache  # noqa: PLC0415

    out = Path(args.out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    targets = {r["episode_id"]: r for r in json.loads((out / "targets.json").read_text(encoding="utf-8"))}
    protocol_root = getattr(args, "protocol_root", None) or os.environ.get("RCMG_PROTOCOL_ROOT")
    if protocol_root:
        from rcmg.reproduction import protocol_manifests as fproto  # noqa: PLC0415
        from rcmg.training.train import load_dev_episodes  # noqa: PLC0415

        dev_eps = load_dev_episodes(Path(args.data))
        folds = fproto.load_protocol_folds(Path(protocol_root), manifest, dev_eps)
    else:
        folds = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    features, index = load_cache(out)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    written = []

    want_folds = [f for f in (getattr(args, "folds", "") or "").split(",") if f] or list(folds)
    want_arms = [a for a in (getattr(args, "arms", "") or "").split(",") if a] or ["none", "rcmg", "metadata"]
    want_seeds = [int(x) for x in (getattr(args, "seeds", "") or "").split(",") if x != ""] or [0, 1, 2]
    for fold_name in want_folds:
        fold = folds[fold_name]
        test_eps = [e for e in fold["test_episodes"] if targets[e]["L_m"] >= 0.10]
        lim = int(getattr(args, "limit", 0) or 0)
        if lim:
            test_eps = test_eps[:lim]
        sup_len = [targets[e]["L_m"] for e in fold["support_episodes"] if e in targets]
        mu_pose = float(np.median(np.log2(np.maximum(sup_len, 1e-3)))) if sup_len else float("nan")
        if protocol_root:
            glob = float(np.median(np.log2(np.maximum(
                [targets[x]["L_m"] for x in fold["source_train_episodes"]], 1e-3))))
        else:
            glob = float(np.median(np.log2(np.maximum(
                [targets[r["episode_id"]]["L_m"] for r in manifest
                 if r["source"] in fold["train_robots"]], 1e-3))))
        for arm in want_arms:
            for seed in want_seeds:
                run_id = f"{arm}_{fold_name}_s{seed}"
                if protocol_root:
                    base = out / "checkpoints" / fold["target_robot"] / arm / f"seed_{seed}"
                    rm_path = out / "manifests" / fold["target_robot"] / arm / f"seed_{seed}" / "run_manifest.json"
                    expected_epochs = 12
                    if rm_path.is_file():
                        expected_epochs = int(json.loads(rm_path.read_text(encoding="utf-8"))["epochs"])
                    expected = base / f"final_epoch_{expected_epochs}.pt"
                    others = sorted(p.name for p in base.glob("final_epoch_*.pt") if p.name != expected.name)
                    if not expected.is_file() or others:
                        print(f"[evaluate] reject {run_id}: expected {expected.name}, "
                              f"missing or ambiguous {others}", flush=True)
                        continue
                    ckpt = expected
                    cfg_path = base / "config.json"
                else:
                    ckpt = out / "checkpoints" / run_id / "model.pt"
                    cfg_path = out / "checkpoints" / run_id / "config.json"
                    rm_path = None
                if not ckpt.is_file():
                    continue
                if rm_path is not None:
                    if not rm_path.is_file():
                        print(f"[evaluate] skip {run_id}: no run manifest", flush=True)
                        continue
                    m = json.loads(rm_path.read_text(encoding="utf-8"))
                    ok = (m.get("protocol_id") == fproto.PROTOCOL_ID
                          and m.get("finished") is True and m.get("exit_status") == 0
                          and m.get("target_robot") == fold["target_robot"]
                          and m.get("arm") == arm and int(m.get("seed", -1)) == seed
                          and m.get("manifest_checksums") == fold["manifest_checksums"]
                          and m.get("source_policy") == fold.get("source_policy")
                          and m.get("source_fingerprint") == fold.get("source_fingerprint")
                          and m.get("code_fingerprint") == fproto.code_fingerprint())
                    if not ok:
                        print(f"[evaluate] skip {run_id}: provenance mismatch", flush=True)
                        continue
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if "mu_test" in cfg:
                    mu_r = float(cfg["mu_test"])
                elif arm == "none":
                    mu_r = glob
                else:  # canonical anchor from the fold's own support poses
                    sup = [targets[e]["L_m"] for e in fold["support_episodes"] if e in targets]
                    mu_r = float(np.median(np.log2(np.maximum(sup, 1e-3))))
                model = RCMGNet().to(device)
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                model.eval()
                held_out = fold.get("held_out", fold["target_robot"])
                ds = EpisodeDataset(features, index, test_eps, targets,
                                    {held_out: mu_r}, tokenizer, default_mu=mu_r)
                from torch.utils.data import DataLoader  # noqa: PLC0415

                dl, U, T = [], [], []
                for batch in DataLoader(ds, batch_size=64):
                    d, u, t = _readout(model, batch, device, mu_r)
                    dl.append(d), U.append(u), T.append(t)
                (out / "predictions").mkdir(parents=True, exist_ok=True)
                np.savez(out / "predictions" / f"{run_id}.npz",
                         episode_ids=np.asarray(test_eps), delta_log2=np.concatenate(dl),
                         U_pick=np.concatenate(U), T_hat=np.concatenate(T),
                         mu_r=mu_r, mu_glob=glob, mu_pose=mu_pose)
                written.append(run_id)
    return {"stage": "evaluate", "predictions": written, "n": len(written)}
