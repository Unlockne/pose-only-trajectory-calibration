"""Training objective of the paper (Eq. 5) and the soft length target.

``delta* = log2 L - mu_r`` where ``mu_r`` is the robot anchor of the *current*
sample.  The anchor is drawn per episode from a bank of 32-trajectory subsets of
that robot's training pool, so the residual cannot memorise a fixed per-robot
offset.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rcmg.config import DL_MAX, DL_MIN, DL_STEP, N_LENGTH_BINS

W_SUB = 0.3
W_SHAPE_AUX = 0.05
W_LEN = 0.5
W_LEN_AUX = 0.10
W_STEP = 0.2
SHAPE_UNIT = 4.0  # unit coordinates are scaled to a nominal 4 m path


def soft_length_target(delta: torch.Tensor) -> torch.Tensor:
    """Two-bin linear interpolation target over the 49 length bins."""
    clamped = delta.clamp(DL_MIN, DL_MAX)
    pos = (clamped - DL_MIN) / DL_STEP
    lo = pos.floor().long().clamp(0, N_LENGTH_BINS - 2)
    hi = lo + 1
    w_hi = (pos - lo.float()).clamp(0.0, 1.0)
    out = torch.zeros(delta.shape + (N_LENGTH_BINS,), device=delta.device, dtype=torch.float32)
    out.scatter_(-1, lo.unsqueeze(-1), (1.0 - w_hi).unsqueeze(-1))
    out.scatter_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def shape_distance(U: torch.Tensor, U_star: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 on unit xy plus mean/end heading terms, per sample."""
    if U.shape != U_star.shape or U.dim() != 3:
        raise ValueError(f"shape_distance expects [B, N, 3] pairs, got {tuple(U.shape)} and {tuple(U_star.shape)}")
    xy = F.smooth_l1_loss(SHAPE_UNIT * U[..., :2], SHAPE_UNIT * U_star[..., :2],
                          reduction="none", beta=1.0).sum(-1).mean(-1)
    yaw = (U[..., 2] - U_star[..., 2]).abs().mean(-1)
    yaw_end = (U[:, -1, 2] - U_star[:, -1, 2]).abs()
    return xy + 0.5 * yaw + 0.5 * yaw_end


def rcmg_loss(out: dict[str, torch.Tensor], *, maneuver: torch.Tensor, U_star: torch.Tensor,
              delta_star: torch.Tensor, steps: torch.Tensor, epoch: int) -> tuple[torch.Tensor, dict]:
    """Total loss.  Epochs 0-1 average both sub-modes; from epoch 2 winner-takes-all."""
    b, n_man, k_sub = out["j"].shape
    U = out["U"].unsqueeze(0).expand(b, -1, -1, -1, -1)  # [B, M, K, N, 3]
    with torch.no_grad():
        d_all = shape_distance(U.reshape(-1, *U.shape[3:]),
                               U_star.unsqueeze(1).unsqueeze(1).expand_as(U).reshape(-1, *U.shape[3:])
                               ).view(b, n_man, k_sub)
        j_star = d_all.gather(1, maneuver[:, None, None].expand(b, 1, k_sub)).argmin(-1).squeeze(-1)

    rows = torch.arange(b, device=U.device)
    U_win = U[rows, maneuver, j_star]                     # [B, N, 3]
    d_win = shape_distance(U_win, U_star)
    d_aux = d_all.mean(dim=(1, 2))
    if epoch < 2:
        shape_term = d_all.mean(dim=(1, 2))
        len_term = F.cross_entropy(out["dl"].reshape(-1, N_LENGTH_BINS),
                                   soft_length_target(delta_star).repeat_interleave(n_man * k_sub, 0),
                                   reduction="none").mean()
    else:
        shape_term = d_win + W_SHAPE_AUX * d_aux
        dl_win = out["dl"][rows, maneuver, j_star]
        len_term = -(soft_length_target(delta_star) * F.log_softmax(dl_win, dim=-1)).sum(-1).mean()
        aux = -(soft_length_target(delta_star)[:, None, None, :]
                * F.log_softmax(out["dl"], dim=-1)).sum(-1)  # [B, M, K]
        len_term = len_term + W_LEN_AUX * aux.mean()

    loss = (F.cross_entropy(out["m"], maneuver)
            + W_SUB * F.cross_entropy(out["j"][rows, maneuver], j_star)
            + shape_term.mean()
            + W_LEN * len_term
            + W_STEP * F.cross_entropy(out["t"], (steps - 1).clamp(0, out["t"].shape[-1] - 1)))
    stats = {"loss": float(loss.detach()), "shape": float(shape_term.mean().detach()),
             "length": float(torch.as_tensor(len_term).detach())}
    return loss, stats
