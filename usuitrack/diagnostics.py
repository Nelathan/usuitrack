"""Opt-in reads of what the optimizer is doing, accumulated on-device.

Nothing here touches the host while the optimizer runs: every read arrives as
a 0-dim device tensor and is summed there, and `pop` makes the one transfer,
on the caller's logging cadence. A drained value is the mean over every
matrix and step since the last `pop`; `nonfinite_grads` is a total.

`READS` says how to read each key. A subclass adds reads by overriding the
event methods, which the optimizer calls only while diagnostics are on, once per
block step: `params` are the block's members that stepped, and each tensor
carries them on its leading dimension.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
import math

import torch
from torch import Tensor

from .frame import Moved

READS = {
    "relative_step": (
        "||dW|| / ||W|| over all matrices, before max_norm capping and rounding. Equals lr when "
        "max_norm is None (or at the ceiling ||W|| = max_norm) and every moment fills its rank; "
        "a matrix whose gradient carries k of r planes steps at sqrt(k/r) of lr and pulls the read "
        "down, and a group growing toward max_norm reads lr * max_norm / ||W||."
    ),
    "grad_capture": (
        "||G Q|| / ||G||: the share of the gradient the tracked frame holds. Reported only on "
        "single-backward G-path runs (not Molegrad or accumulated release_matrix_grads, where G "
        "is not materialized as a whole). Only tracked matrices report it; a non-finite gradient counts as zero."
    ),
    "grad_moment_cosine": (
        "Cosine of this step's unit projected gradient against the moment before the blend. "
        "A spectrum balance of lr * sharpness against the momentum kernel's stability ceiling "
        "2(1 + beta)/(1 - beta): positive when flat-direction descent dominates, negative when "
        "sharp channels oscillate at the edge of stability (normal learning still proceeds on "
        "flat directions while curvature adapts; negative is not a stability failure). Higher lr "
        "or lower beta shifts it more negative."
    ),
    "projected_grad_norm": (
        "||G Q||, per matrix. The step ignores gradient magnitude, so bursts do not reach "
        "it, but they mark outlier batches that a fallback optimizer does see."
    ),
    "nonfinite_grads": (
        "Matrix gradients that arrived with NaN or Inf since the last read. Those entries "
        "are zeroed and the step proceeds; any count is worth finding upstream."
    ),
    "moment_participation": (
        "Mean normalized participation ratio (tr(M^T M))^2 / (r ||M^T M||_F^2) in (0, 1] "
        "of the blended moment: reads rank utilization inside the frame (near 1/r when "
        "collapsed onto one mode, toward 1 when coherent momentum fills all r planes)."
    ),
    "aim_orthogonal_share": (
        "||H||_F / ||A||_F = sin(phi) in [0, 1] on tracked matrices: fraction of the "
        "persistence aim A = G_o^T M_{t-1} lying outside Q. Low when Q holds the coherent "
        "signal; high when chasing out-of-span signal or single-batch noise."
    ),
    "transport_speed": (
        "Per-plane Grassmann turn ||Q_+ - Q(Q^T Q_+)||_F / sqrt(r) per step on tracked "
        "matrices: bounded by sin(eta) on persistent full-rank aims, lower when smooth "
        "alignment gating brakes bouncing modes or H is rank-deficient."
    ),
}

WEIGHT_READS = {
    "weights/norm": "Global Frobenius norm across all tracked 2D matrices and 3D slices.",
    "weights/norm_ratio": (
        "Global Frobenius norm divided by the configured max_norm ceiling "
        "(or caller-supplied reference_norms, e.g. init ||W_0||)."
    ),
    "weights/stable_rank": (
        "Mean normalized stable rank ||W||_F^2 / (min(m, n) * sigma_max^2) across slices: "
        "sensitive to rank-1 / top-singular-value spikes."
    ),
    "weights/participation": (
        "Mean normalized participation ratio (sum sigma_i^2)^2 / (min(m, n) * sum sigma_i^4) "
        "across slices, computed exactly from the shorter-side Gram without SVD: reads bulk rank "
        "even when sigma_max has a large pretrained spike."
    ),
}


def _gram_top_eigval(gram: Tensor, steps: int = 30) -> Tensor:
    """Largest eigenvalue of symmetric PSD `gram`: exact `eigvalsh` for small
    sides (`<= 64`) and `steps`-step seeded Lanczos otherwise (~25x faster than SVD)."""

    side = gram.shape[0]
    if side <= 64:
        return torch.linalg.eigvalsh(gram)[-1]
    k = min(steps, side)
    q = torch.randn(side, device=gram.device, dtype=gram.dtype, generator=torch.Generator(gram.device).manual_seed(0))
    q = q / q.norm().clamp_min(1e-12)
    q_prev = torch.zeros_like(q)
    alphas, betas, beta = [], [], gram.new_zeros(())
    for i in range(k):
        z = gram @ q - beta * q_prev
        alpha = torch.dot(q, z)
        z = z - alpha * q
        alphas.append(alpha)
        if i + 1 < k:
            beta = z.norm()
            betas.append(beta)
            q_prev = q
            q = z / beta.clamp_min(1e-12)
    tridiag = torch.diag(torch.stack(alphas))
    if betas:
        off = torch.stack(betas)
        tridiag = tridiag + torch.diag(off, 1) + torch.diag(off, -1)
    return torch.linalg.eigvalsh(tridiag)[-1]


@torch.no_grad()
def weight_reads(
    param_groups: Iterable[Mapping],
    roles: Mapping[Tensor, str] | None = None,
    reference_norms: Mapping[Tensor, float] | None = None,
    lanczos_steps: int = 30,
) -> dict[str, float]:
    """On-demand weight geometry over 2D matrices and 3D `[k, m, n]` stacks.

    Uses shorter-side Gram matrices (`W W^T` or `W^T W`): exact participation ratio
    from `||G||_F^2 = sum sigma_i^4`, and `sigma_max^2` via `eigvalsh` (`side <= 64`)
    or Lanczos (`side > 64`), with one device-to-host transfer per device.

    `norm_ratio` compares against `reference_norms` (`{param: ||W_0||}`) when given,
    else against each group's `max_norm` ceiling when every group sets one.
    Passing `roles` (`{param: role_name}`) adds per-role `stable_rank/<role>`,
    `participation/<role>`, and (when defined) `norm_ratio/<role>`.
    """

    groups = list(param_groups)
    entries: list[tuple[Tensor, str | None, float | None]] = []
    use_bounds = reference_norms is None and bool(groups) and all(
        group.get("max_norm") is not None for group in groups
    )
    frob_sq_t: list[Tensor] = []
    srank_t: list[Tensor] = []
    pr_t: list[Tensor] = []

    for group in groups:
        ceiling = float(group["max_norm"]) if use_bounds else None
        for param in group["params"]:
            if param.ndim not in (2, 3):
                continue
            role = roles.get(param) if roles is not None else None
            slices = [param] if param.ndim == 2 else list(param.unbind(0))
            if reference_norms is not None:
                ref_norm = reference_norms.get(param)
                # Split a 3D stack's total reference norm^2 evenly across slices only for
                # per-slice accounting; fleet and per-role sums recover exact ||W_0||^2.
                ref_sq_per_slice = (float(ref_norm) ** 2) / len(slices) if ref_norm is not None else None
            elif ceiling is not None:
                ref_sq_per_slice = ceiling ** 2
            else:
                ref_sq_per_slice = None

            for w_slice in slices:
                w = w_slice.detach().float()
                gram = w @ w.mT if w.shape[0] <= w.shape[1] else w.mT @ w
                side = gram.shape[0]
                frob_sq = gram.diagonal().sum()
                gram_frob_sq = gram.square().sum()
                sigma_sq = _gram_top_eigval(gram, steps=lanczos_steps).clamp_min(1e-12)
                entries.append((param, role, ref_sq_per_slice))
                frob_sq_t.append(frob_sq)
                srank_t.append((frob_sq / sigma_sq) / side)
                pr_t.append((frob_sq.square() / gram_frob_sq.clamp_min(1e-12)) / side)

    if not entries:
        return {}

    # One host transfer per device.
    by_device: defaultdict[torch.device, list[int]] = defaultdict(list)
    for idx, tensor in enumerate(frob_sq_t):
        by_device[tensor.device].append(idx)
    frob_vals = [0.0] * len(entries)
    srank_vals = [0.0] * len(entries)
    pr_vals = [0.0] * len(entries)
    for indices in by_device.values():
        stacked = torch.stack(
            [torch.stack([frob_sq_t[i], srank_t[i], pr_t[i]]) for i in indices]
        ).cpu().tolist()
        for idx, (f2, sr, pr) in zip(indices, stacked, strict=True):
            frob_vals[idx], srank_vals[idx], pr_vals[idx] = f2, sr, pr

    total_frob_sq = sum(frob_vals)
    has_ref = all(ref_sq is not None for _param, _role, ref_sq in entries)
    total_ref_sq = sum(ref_sq for _param, _role, ref_sq in entries if ref_sq is not None) if has_ref else 0.0

    metrics: dict[str, float] = {
        "weights/norm": math.sqrt(max(total_frob_sq, 0.0)),
        "weights/stable_rank": sum(srank_vals) / len(srank_vals),
        "weights/participation": sum(pr_vals) / len(pr_vals),
    }
    if has_ref and total_ref_sq > 0:
        metrics["weights/norm_ratio"] = math.sqrt(max(total_frob_sq, 0.0) / total_ref_sq)

    if roles is not None:
        role_frob: dict[str, float] = {}
        role_ref: dict[str, float] = {}
        role_has_ref: dict[str, bool] = {}
        role_srank: dict[str, list[float]] = {}
        role_pr: dict[str, list[float]] = {}
        for (_param, role, ref_sq), f2, sr, pr in zip(entries, frob_vals, srank_vals, pr_vals, strict=True):
            if role is None:
                continue
            role_frob[role] = role_frob.get(role, 0.0) + f2
            role_has_ref[role] = role_has_ref.get(role, True) and ref_sq is not None
            if ref_sq is not None:
                role_ref[role] = role_ref.get(role, 0.0) + ref_sq
            role_srank.setdefault(role, []).append(sr)
            role_pr.setdefault(role, []).append(pr)
        for role in sorted(role_srank):
            metrics[f"stable_rank/{role}"] = sum(role_srank[role]) / len(role_srank[role])
            metrics[f"participation/{role}"] = sum(role_pr[role]) / len(role_pr[role])
            if role_has_ref.get(role) and role_ref.get(role, 0.0) > 0:
                metrics[f"norm_ratio/{role}"] = math.sqrt(max(role_frob[role], 0.0) / role_ref[role])
    return metrics


class Diagnostics:
    """The release reads, `READS`."""

    def __init__(self) -> None:
        self._sums: dict[str, Tensor] = {}
        self._counts: defaultdict[str, int] = defaultdict(int)
        self._totals: set[str] = set()
        self._step_update_sq: Tensor | None = None

    def add(self, name: str, value: Tensor, count: int = 1) -> None:
        """One sample, or `count` pre-summed samples, of a mean-reported read."""

        sample = value.detach().float().reshape(())
        current = self._sums.get(name)
        self._sums[name] = sample if current is None else current + sample.to(current.device)
        self._counts[name] += count

    def add_each(self, name: str, values: Tensor, params: list[Tensor], total: bool = False) -> None:
        """One sample per matrix of `params`, `values` `[b]`; a `total` is a count
        reported as a total, which a mean over a quiet window would hide."""

        self.add(name, values.sum(), count=len(params))
        if total:
            self._totals.add(name)

    def gradient(self, params: list[Tensor], projected_norm: Tensor, raw_norm: Tensor, exact_raw_norm: bool = True, full: bool = False) -> None:
        self.add_each("projected_grad_norm", projected_norm, params)
        # A non-finite gradient reads as zero capture rather than taking the
        # whole window's mean to NaN; `nonfinite_grads` flags that window.
        finite = torch.isfinite(raw_norm)
        if exact_raw_norm and not full:
            capture = projected_norm / raw_norm.clamp_min(1e-12)
            self.add_each("grad_capture", torch.where(finite, capture, 0.0), params)
        self.add_each("nonfinite_grads", (~finite).float(), params, total=True)

    def moment(self, params: list[Tensor], cosine: Tensor, after: Tensor) -> None:
        """`cosine` is the cosine of this step's unit projected gradient against
        the moment as it stood ahead of the blend."""

        dims = (-2, -1)
        self.add_each("grad_moment_cosine", cosine, params)
        # `after` is `[b, p, r]` with `r <= p`, so `after.mT @ after` is the short-side `[b, r, r]` Gram.
        gram = after.mT @ after
        trace = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        gram_frob_sq = gram.square().sum(dim=dims)
        participation = (trace.square() / gram_frob_sq.clamp_min(1e-30)) / after.shape[-1]
        self.add_each("moment_participation", participation, params)

    def frame_move(self, params: list[Tensor], before: Tensor, moved: Moved) -> None:
        """Per frame update: the stored frames before, and `Moved` after."""

        self.add_each("aim_orthogonal_share", moved.aim_orthogonal_share, params)
        # Reuses `overlap = Q^T Q_+` already built in `frame.follow`: since `Q` is orthonormal,
        # `||Q_+ - Q(Q^T Q_+)||_F^2 = ||Q_+||_F^2 - ||Q^T Q_+||_F^2`, avoiding two `[b, d, r]` matmuls.
        end_sq = torch.linalg.vector_norm(moved.frame, dim=(-2, -1), dtype=torch.float32).square()
        overlap_sq = moved.overlap.square().sum(dim=(-2, -1))
        active = moved.aim_orthogonal_share > 1e-5
        speeds = torch.where(
            active,
            (end_sq - overlap_sq).clamp_min(0.0).sqrt() / math.sqrt(moved.frame.shape[-1]),
            0.0,
        )
        self.add_each("transport_speed", speeds, params)

    def update(self, params: list[Tensor], update_norm: Tensor) -> None:
        square = update_norm.square().sum()
        if self._step_update_sq is not None:
            square = self._step_update_sq + square.to(self._step_update_sq.device)
        self._step_update_sq = square

    def step_end(self) -> None:
        # One sample per step: the whole step's motion, rooted once.
        if self._step_update_sq is not None:
            self.add("update_norm", self._step_update_sq.sqrt())
            self._step_update_sq = None

    @torch.no_grad()
    def pop(self, params: Iterable[Tensor]) -> dict[str, float]:
        """Every read since the last call, as floats; empty if nothing ran."""

        if not self._sums:
            return {}
        if "update_norm" in self._sums:
            # Joins the sums so it crosses with them, in the same transfer.
            for param in params:
                self.add("param_norm_sq", param.detach().float().square().sum(), count=0)
        names = sorted(self._sums)
        by_device: defaultdict[torch.device, list[str]] = defaultdict(list)
        for name in names:
            by_device[self._sums[name].device].append(name)
        result: dict[str, float] = {}
        for device_names in by_device.values():
            values = torch.stack([self._sums[name] for name in device_names]).cpu().tolist()
            result.update(zip(device_names, values, strict=True))
        param_norm = result.pop("param_norm_sq", 0.0) ** 0.5
        for name in result:
            if name not in self._totals:
                result[name] = result[name] / self._counts[name]
        update_norm = result.pop("update_norm", None)
        if update_norm is not None:
            result["relative_step"] = update_norm / param_norm if param_norm > 0 else float("nan")
        self._sums.clear()
        self._counts.clear()
        return result
