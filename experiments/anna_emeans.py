"""Exploratory ANNA + Spherical E-Means + UsuiTrack subspace regularizer.

Explores combining:
- ANNA (Activation Nearest-Neighbour Alignment): normalize activations onto the
  unit sphere (BatchNorm + L2) and pull each token toward its local cluster.
- E-means (Bessa et al., arXiv:2611.09501 + Faiss contrib/e_means): mini-batch
  EMA centroids with dead-cluster revival (mass-split or removal-cost axis-split).
- UsuiTrack's `lab` polar tracker (`frame.follow`): anchored polar pull engine
  (`polar(rho c + y)`) and orthogonal basis transport (`R_s = retract(Q^T Q_+)`).

Experimental lab code on branch `explore/anna-emeans`; touches nothing in the
release package (`usuitrack/`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from usuitrack import frame
from usuitrack.optimizer import UsuiTrack

ENGINES = ("emeans_fixed", "emeans_cosine", "polar_twin", "polar_sum", "tangent_momentum")
REVIVALS = ("none", "mass_split", "cost_axis_split")
NORM_MODES = ("bn_l2", "center_l2", "l2")
TRANSPORTS = ("none", "overlap", "polar")

_INIT_USAGE = 2.0**-16
_MASS_THRESHOLD = 0.1
_REMOVAL_THRESHOLD = 0.3
_SPLIT_GAIN = 2.0 / math.pi


def normalize_activations(x: Tensor, mode: str = "bn_l2", eps: float = 1e-5) -> Tensor:
    """Project flattened activations `[N, d]` onto the unit sphere `S^{d-1}` in fp32.

    - `bn_l2`: per-feature zero-mean, unit-variance across tokens (exact ANNA
      standardization, coordinate-dependent), then per-token L2 normalization.
    - `center_l2`: zero-mean across tokens (blocks constant-shift collapse) then
      per-token L2 normalization; rotationally equivariant in a moving frame `Q`
      without `1/sigma_j` amplification of weak subspace directions.
    - `l2`: per-token L2 normalization only (equivalent to `L2Norm(RMSNorm(x))`).
    """

    z = x.float()
    if mode == "bn_l2":
        mean = z.mean(dim=0, keepdim=True)
        var = z.var(dim=0, unbiased=False, keepdim=True)
        z = (z - mean) * torch.rsqrt(var + eps)
    elif mode == "center_l2":
        z = z - z.mean(dim=0, keepdim=True)
    elif mode != "l2":
        raise ValueError(f"Unknown norm mode {mode!r}; expected one of {NORM_MODES}")
    return F.normalize(z, p=2, dim=-1, eps=1e-8)


def exact_anna_loss(x: Tensor, k: int, norm_mode: str = "bn_l2") -> Tensor:
    """Exact within-batch cosine k-NN ANNA loss: mean ||z_a - z_b||_2^2 over b in N_k(a).

    Uses ||z_a - z_b||_2^2 = 2 - 2 <z_a, z_b> with binary adjacency A so the
    value and gradient (through both endpoints) are exact without allocating
    an [N, k, d] tensor.
    """

    flat = x.reshape(-1, x.shape[-1])
    n = flat.shape[0]
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        return flat.new_zeros((), dtype=torch.float32)
    z = normalize_activations(flat, mode=norm_mode)
    with torch.no_grad():
        sim = z @ z.mT
        sim.fill_diagonal_(-float("inf"))
        nn_idx = sim.topk(k_eff, dim=-1).indices  # [N, k_eff]
        adj = torch.zeros(n, n, dtype=z.dtype, device=z.device)
        adj.scatter_(1, nn_idx, 1.0 / k_eff)
    # 2 - 2/N * sum_a <z_a, (A z)_a> == mean_{a, b in N(a)} ||z_a - z_b||^2
    return 2.0 - 2.0 * (z * (adj @ z)).sum(dim=-1).mean()


@dataclass
class BankStats:
    """Per-step telemetry for a single spherical centroid bank."""

    mean_cos: float
    dead_frac: float
    effective_k: float
    mean_resultant: float
    centroid_step_rad: float
    revivals: int


class SphericalEmeansBank:
    """Online spherical centroid bank for non-stationary neural activations.

    Maintains `k` unit centroids on `S^{d-1}` in fp32, updated under `no_grad`.
    Supports five pull-integration engines, three revival rules, and basis
    transport when coordinates live in a moving UsuiTrack frame `Q`.
    """

    def __init__(
        self,
        dim: int,
        num_clusters: int,
        *,
        engine: str = "emeans_fixed",
        alpha: float = 0.05,
        rho: float = 1.0,
        eta: float = 0.2,
        total_steps: int = 10000,
        revival: str = "cost_axis_split",
        revival_every: int = 5,
        norm_mode: str = "bn_l2",
        seed: int = 0,
    ) -> None:
        if engine not in ENGINES:
            raise ValueError(f"Unknown engine {engine!r}; expected one of {ENGINES}")
        if revival not in REVIVALS:
            raise ValueError(f"Unknown revival {revival!r}; expected one of {REVIVALS}")
        if norm_mode not in NORM_MODES:
            raise ValueError(f"Unknown norm_mode {norm_mode!r}; expected one of {NORM_MODES}")
        if num_clusters < 1:
            raise ValueError(f"num_clusters must be >= 1, got {num_clusters}")

        self.dim = dim
        self.k = num_clusters
        self.engine = engine
        self.alpha = alpha
        self.rho = rho
        self.eta = eta
        self.total_steps = max(1, total_steps)
        self.revival = revival
        self.revival_every = max(1, revival_every)
        self.norm_mode = norm_mode
        self.seed = seed

        self.step_count = 0
        self.total_revivals = 0
        self.initialized = False
        self.centroids: Tensor | None = None
        self.moment: Tensor | None = None
        self.usage: Tensor | None = None
        self.removal_cost: Tensor | None = None
        self.axis_moment: Tensor | None = None
        self.axes: Tensor | None = None
        self._gen: torch.Generator | None = None
        self.last_stats: BankStats | None = None

    def _init_state(self, z_detached: Tensor) -> None:
        device = z_detached.device
        self._gen = torch.Generator(device=device).manual_seed(self.seed)
        n = z_detached.shape[0]
        if n >= self.k:
            perm = torch.randperm(n, generator=self._gen, device=device)[: self.k]
            init = z_detached[perm].clone()
        else:
            idx = torch.randint(0, n, (self.k,), generator=self._gen, device=device)
            noise = 1e-2 * torch.randn(self.k, self.dim, generator=self._gen, device=device)
            init = F.normalize(z_detached[idx] + noise, p=2, dim=-1, eps=1e-8)

        self.centroids = F.normalize(init, p=2, dim=-1, eps=1e-8)
        if self.engine in ("polar_sum", "tangent_momentum"):
            self.moment = torch.zeros_like(self.centroids)
        else:
            self.moment = self.centroids.clone()
        self.usage = torch.full((self.k,), _INIT_USAGE, dtype=torch.float32, device=device)

        if self.revival == "cost_axis_split":
            self.removal_cost = torch.zeros(self.k, dtype=torch.float32, device=device)
            self.axis_moment = torch.zeros(self.k, self.dim, dtype=torch.float32, device=device)
            raw_axes = torch.randn(self.k, self.dim, generator=self._gen, device=device)
            self.axes = F.normalize(raw_axes, p=2, dim=-1, eps=1e-8)
        self.initialized = True

    def _current_alpha(self) -> float:
        if self.engine != "emeans_cosine":
            return self.alpha
        frac = min(self.step_count, self.total_steps) / self.total_steps
        cos = 0.5 * (1.0 + math.cos(math.pi * frac))
        return self.alpha * (0.1 + 0.9 * cos)

    @torch.no_grad()
    def _update_centroids(self, z_det: Tensor) -> tuple[Tensor, BankStats]:
        """Assign points, update centroids, optionally revive dead clusters; returns targets [N, d]."""

        if not self.initialized:
            self._init_state(z_det)

        n = z_det.shape[0]
        c_prev = self.centroids.clone()
        sims = z_det @ self.centroids.mT  # [N, K]
        if self.revival == "cost_axis_split" and self.k >= 2:
            top2_vals, top2_idx = sims.topk(2, dim=-1)
            labels = top2_idx[:, 0]
            sim1 = top2_vals[:, 0]
            # Spherical squared chord distance d = 2 - 2*cos, so d2 - d1 = 2*(sim1 - sim2).
            margin = 2.0 * (top2_vals[:, 0] - top2_vals[:, 1]).clamp_min(0.0)
        else:
            sim1, labels = sims.max(dim=-1)
            margin = None

        targets = self.centroids[labels]

        # Batch cluster sums and counts (fp32).
        counts = torch.bincount(labels, minlength=self.k).to(torch.float32)
        sums = torch.zeros(self.k, self.dim, dtype=torch.float32, device=z_det.device)
        sums.index_add_(0, labels, z_det)

        alpha = self._current_alpha()
        decay = 1.0 - alpha
        touched = counts > 0

        # Update removal cost & Oja principal axis before moving centroids (as in Faiss e_means.py).
        if self.revival == "cost_axis_split" and margin is not None:
            batch_rem = torch.zeros(self.k, dtype=torch.float32, device=z_det.device)
            batch_rem.index_add_(0, labels, margin)
            self.removal_cost.mul_(decay).add_(batch_rem, alpha=alpha)

            # 1D Oja axis pull: sum_{i in j} <x_i - c_j, u_j> * (x_i - c_j)
            resid = z_det - targets
            proj = (resid * self.axes[labels]).sum(dim=-1, keepdim=True)
            batch_axis = torch.zeros(self.k, self.dim, dtype=torch.float32, device=z_det.device)
            batch_axis.index_add_(0, labels, proj * resid)
            self.axis_moment.mul_(decay).add_(batch_axis, alpha=alpha)
            axis_norm = self.axis_moment.norm(dim=-1, keepdim=True)
            valid_axis = (axis_norm > 1e-12).squeeze(-1)
            if valid_axis.any():
                self.axes[valid_axis] = self.axis_moment[valid_axis] / axis_norm[valid_axis]

        # EMA usage update (all engines track occupancy N_j).
        old_usage = self.usage * decay
        new_usage = old_usage + alpha * counts

        if self.engine in ("emeans_fixed", "emeans_cosine", "polar_twin"):
            if touched.any():
                mean_batch = sums[touched] / counts[touched].unsqueeze(-1)
                weight = (alpha * counts[touched] / new_usage[touched].clamp_min(1e-30)).unsqueeze(-1)
                self.moment[touched] = self.moment[touched] + weight * (mean_batch - self.moment[touched])
            self.usage = new_usage
            if self.engine == "polar_twin":
                # UsuiTrack twin-inspired anchored spherical pull: polar(rho * c + m)
                self.centroids = F.normalize(self.rho * self.centroids + self.moment, p=2, dim=-1, eps=1e-8)
            else:
                # Standard spherical e-means: unit direction of EMA position m_j
                self.centroids = F.normalize(self.moment, p=2, dim=-1, eps=1e-8)

        elif self.engine == "polar_sum":
            # Pure rank-1 UsuiTrack twin: occupancy-scaled pull moment y_j, no division by n_j.
            mean_count = max(n / self.k, 1e-6)
            pull = sums / mean_count
            self.moment.mul_(decay).add_(pull, alpha=alpha)
            self.usage = new_usage
            self.centroids = F.normalize(self.rho * self.centroids + self.moment, p=2, dim=-1, eps=1e-8)

        elif self.engine == "tangent_momentum":
            # Tangent-space Polyak momentum on S^{d-1}.
            self.moment.mul_(decay)
            if touched.any():
                mean_batch = sums[touched] / counts[touched].unsqueeze(-1)
                c_t = self.centroids[touched]
                tang = mean_batch - (mean_batch * c_t).sum(dim=-1, keepdim=True) * c_t
                self.moment[touched] = self.moment[touched] + alpha * tang
            self.usage = new_usage
            self.centroids = F.normalize(self.centroids + self.eta * self.moment, p=2, dim=-1, eps=1e-8)

        self.step_count += 1
        revivals = 0
        if self.revival != "none" and self.k >= 2 and (self.step_count % self.revival_every == 0):
            revivals = self._revive()
            self.total_revivals += revivals

        # Telemetry (device reductions, converted once).
        cos_step = (c_prev * self.centroids).sum(dim=-1).clamp(-1.0, 1.0)
        step_rad = torch.acos(cos_step).mean().item()
        p = counts / max(n, 1)
        entropy = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum().item()
        dead_frac = (self.usage < _MASS_THRESHOLD * self.usage.mean()).float().mean().item()
        mean_res = self.moment.norm(dim=-1).mean().item()
        stats = BankStats(
            mean_cos=sim1.mean().item(),
            dead_frac=dead_frac,
            effective_k=math.exp(entropy),
            mean_resultant=mean_res,
            centroid_step_rad=step_rad,
            revivals=revivals,
        )
        self.last_stats = stats
        return targets, stats

    @torch.no_grad()
    def _revive(self) -> int:
        if self.revival == "mass_split":
            thresh = _MASS_THRESHOLD * self.usage.mean()
            dead_mask = self.usage < thresh
            donor_mask = (~dead_mask) & (self.usage > 0)
            n_split = min(int(dead_mask.sum().item()), int(donor_mask.sum().item()))
            if n_split == 0:
                return 0
            # Sample donors without replacement proportional to usage (Gumbel-top-k, matching Faiss).
            u = torch.rand(self.k, generator=self._gen, device=self.usage.device).clamp_min(1e-12)
            keys = torch.full((self.k,), -float("inf"), device=self.usage.device)
            keys[donor_mask] = self.usage[donor_mask].log() - (-u[donor_mask].log()).log()
            donors = keys.topk(n_split).indices
            targets = torch.nonzero(dead_mask, as_tuple=False).squeeze(-1)[:n_split]

            # Tangent perturbation on the sphere (delta = 1e-3, orthogonal to donor centroid).
            donor_c = self.centroids[donors]
            noise = torch.randn(n_split, self.dim, generator=self._gen, device=donor_c.device)
            noise = noise - (noise * donor_c).sum(dim=-1, keepdim=True) * donor_c
            offset = 1e-3 * F.normalize(noise, p=2, dim=-1, eps=1e-8)
            c_left = F.normalize(donor_c - offset, p=2, dim=-1, eps=1e-8)
            c_right = F.normalize(donor_c + offset, p=2, dim=-1, eps=1e-8)

            half_u = self.usage[donors] * 0.5
            self.centroids[donors] = c_left
            self.centroids[targets] = c_right
            self.usage[donors] = half_u
            self.usage[targets] = half_u
            if self.engine in ("polar_sum", "tangent_momentum"):
                half_m = self.moment[donors] * 0.5
                self.moment[donors] = half_m
                self.moment[targets] = half_m.clone()
            else:
                # Preserve resultant length of donor moment along the two split directions.
                r_len = self.moment[donors].norm(dim=-1, keepdim=True)
                self.moment[donors] = c_left * r_len
                self.moment[targets] = c_right * r_len
            return n_split

        if self.revival == "cost_axis_split":
            med = self.removal_cost.median()
            cand_mask = (self.removal_cost <= 0) | (self.removal_cost < _REMOVAL_THRESHOLD * med)
            cands = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
            if cands.numel() == 0:
                return 0
            # Sort candidates by lowest removal cost.
            cands = cands[torch.argsort(self.removal_cost[cands], stable=True)]
            donor_mask = self.usage > 0
            donor_mask[cands] = False
            donors_all = torch.nonzero(donor_mask, as_tuple=False).squeeze(-1)
            if donors_all.numel() == 0:
                return 0
            axis_norms = self.axis_moment.norm(dim=-1)
            donors_all = donors_all[torch.argsort(-axis_norms[donors_all], stable=True)]
            n_pair = min(cands.numel(), donors_all.numel())
            cands = cands[:n_pair]
            donors = donors_all[:n_pair]
            gain = _SPLIT_GAIN * axis_norms[donors]
            pays = (self.removal_cost[cands] <= 0) | (gain > self.removal_cost[cands])
            n_split = int(torch.cumprod(pays.to(torch.int64), dim=0).sum().item())
            if n_split == 0:
                return 0
            donors = donors[:n_split]
            targets = cands[:n_split]

            # Split along donor principal axis: c -/+ s * u, s = sqrt(2 ||U|| / (pi N)).
            donor_c = self.centroids[donors]
            u_axis = self.axes[donors]
            # Project split axis tangent to donor centroid on the sphere.
            u_tang = u_axis - (u_axis * donor_c).sum(dim=-1, keepdim=True) * donor_c
            u_tang = F.normalize(u_tang, p=2, dim=-1, eps=1e-8)
            spread = torch.sqrt((2.0 * axis_norms[donors] / (math.pi * self.usage[donors].clamp_min(1e-12))).clamp(0.0, 1.0))
            spread = spread.clamp_min(1e-3).unsqueeze(-1)
            c_left = F.normalize(donor_c - spread * u_tang, p=2, dim=-1, eps=1e-8)
            c_right = F.normalize(donor_c + spread * u_tang, p=2, dim=-1, eps=1e-8)

            half_u = self.usage[donors] * 0.5
            self.centroids[donors] = c_left
            self.centroids[targets] = c_right
            self.usage[donors] = half_u
            self.usage[targets] = half_u
            half_rem = self.removal_cost[donors] * 0.5
            self.removal_cost[donors] = half_rem
            self.removal_cost[targets] = half_rem.clone()
            half_axis = self.axis_moment[donors] * 0.5
            self.axis_moment[donors] = half_axis
            self.axis_moment[targets] = half_axis.clone()
            self.axes[targets] = self.axes[donors].clone()
            if self.engine in ("polar_sum", "tangent_momentum"):
                half_m = self.moment[donors] * 0.5
                self.moment[donors] = half_m
                self.moment[targets] = half_m.clone()
            else:
                r_len = self.moment[donors].norm(dim=-1, keepdim=True)
                self.moment[donors] = c_left * r_len
                self.moment[targets] = c_right * r_len
            return n_split

        return 0

    @torch.no_grad()
    def transport(self, q_old: Tensor, q_new: Tensor, mode: str = "polar") -> None:
        """Transport all subspace-coordinate centroid state from frame `q_old` to `q_new`."""

        if not self.initialized or mode == "none":
            return
        if mode not in TRANSPORTS:
            raise ValueError(f"Unknown transport mode {mode!r}; expected one of {TRANSPORTS}")
        ovlp = q_old.float().mT @ q_new.float()  # [r, r]
        mat = frame.retract(ovlp) if mode == "polar" else ovlp
        self.centroids = F.normalize(self.centroids @ mat, p=2, dim=-1, eps=1e-8)
        self.moment = self.moment @ mat
        if self.axis_moment is not None:
            self.axis_moment = self.axis_moment @ mat
            self.axes = F.normalize(self.axes @ mat, p=2, dim=-1, eps=1e-8)

    def loss(self, x: Tensor, *, update: bool = True) -> Tensor:
        """Compute spherical ANNA commitment loss mean ||z_i - sg(c_{a(i)})||_2^2."""

        flat = x.reshape(-1, x.shape[-1])
        z = normalize_activations(flat, mode=self.norm_mode)
        if update:
            targets, _ = self._update_centroids(z.detach())
        else:
            with torch.no_grad():
                if not self.initialized:
                    self._init_state(z.detach())
                labels = (z.detach() @ self.centroids.mT).argmax(dim=-1)
                targets = self.centroids[labels]
        return (z - targets).square().sum(dim=-1).mean()


def inverse_depth_clusters(num_layers: int, k_early: int = 16, k_late: int = 128) -> list[int]:
    """Geometric schedule increasing centroid count with depth (inverse of ANNA's shrinking k)."""

    if num_layers <= 1:
        return [k_late]
    ratio = k_late / k_early
    return [max(2, int(round(k_early * (ratio ** (i / (num_layers - 1)))))) for i in range(num_layers)]


class SubspaceAnnaRegularizer:
    """Attaches spherical e-means (or exact ANNA) hooks to chosen `nn.Linear` inputs.

    Works with `UsuiTrack` without touching `usuitrack/`: in `space="subspace"`,
    reads `optimizer.state[linear.weight]["frame"]` (`Q`) at forward and transports
    centroids across `optimizer.step()` via `snapshot_frames()` + `transport_frames()`.
    """

    def __init__(
        self,
        sites: list[tuple[str, nn.Linear, int]],
        optimizer: UsuiTrack | None = None,
        *,
        space: str = "subspace",
        method: str = "emeans",
        transport: str = "polar",
        token_index: int | None = None,
        **bank_kwargs,
    ) -> None:
        if space not in ("full", "subspace"):
            raise ValueError(f"space must be 'full' or 'subspace', got {space!r}")
        if method not in ("emeans", "exact"):
            raise ValueError(f"method must be 'emeans' or 'exact', got {method!r}")
        self.optimizer = optimizer
        self.space = space
        self.method = method
        self.transport_mode = transport
        self.token_index = token_index
        self.norm_mode = bank_kwargs.get("norm_mode", "bn_l2")
        self.enabled = True
        self._handles: list = []
        self._losses: list[Tensor] = []
        self._sites: list[tuple[str, nn.Linear, int, SphericalEmeansBank | None]] = []
        self._frame_snapshots: dict[str, Tensor] = {}

        for i, (name, linear, k) in enumerate(sites):
            dim = self._site_dim(linear)
            bank = None
            if method == "emeans":
                kw = dict(bank_kwargs)
                kw.setdefault("seed", 1000 + i)
                bank = SphericalEmeansBank(dim, k, **kw)
            self._sites.append((name, linear, k, bank))
            handle = linear.register_forward_pre_hook(self._make_hook(name, linear, k, bank))
            self._handles.append(handle)

    def _site_dim(self, linear: nn.Linear) -> int:
        if self.space == "full" or self.optimizer is None:
            return linear.in_features
        group = self.optimizer._group_of.get(linear.weight)
        if group is None:
            return linear.in_features
        shape = linear.weight.shape
        r = frame.rank(shape, group["rank_fraction"])
        if frame.is_full(shape, r) or frame.resolve_side(shape, group["side"], r) != "right":
            return linear.in_features
        return r

    def _current_frame(self, linear: nn.Linear) -> Tensor | None:
        if self.space != "subspace" or self.optimizer is None:
            return None
        q = self.optimizer.state.get(linear.weight, {}).get("frame")
        if q is None or q.shape[0] != linear.in_features:
            return None
        return q

    def _make_hook(self, name: str, linear: nn.Linear, k: int, bank: SphericalEmeansBank | None):
        def hook(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
            if not self.enabled or not torch.is_grad_enabled():
                return
            x = args[0]
            if self.token_index is not None and x.ndim == 3:
                x = x[:, self.token_index, :]
            q = self._current_frame(linear)
            if q is not None:
                # Detach Q: regularizer steers activations X inside span(Q), never differentiates Q.
                x = x @ q.detach().to(x.dtype)
            elif self.space == "subspace":
                # Frame not fitted yet (step 1 under range_finder); skip ANNA on fit step.
                return
            if self.method == "exact":
                self._losses.append(exact_anna_loss(x, k, norm_mode=self.norm_mode))
            else:
                self._losses.append(bank.loss(x, update=True))

        return hook

    def pop_loss(self) -> Tensor | None:
        """Mean ANNA loss across all hooked sites for this forward pass."""

        if not self._losses:
            return None
        total = torch.stack(self._losses).mean()
        self._losses.clear()
        return total

    @torch.no_grad()
    def snapshot_frames(self) -> None:
        """Call right before `optimizer.step()` to capture pre-step frames."""

        self._frame_snapshots.clear()
        if self.space != "subspace" or self.method != "emeans":
            return
        for name, linear, _k, _bank in self._sites:
            q = self._current_frame(linear)
            if q is not None:
                self._frame_snapshots[name] = q.detach().clone()

    @torch.no_grad()
    def transport_frames(self) -> None:
        """Call right after `optimizer.step()` to transport centroids to updated frames."""

        if self.space != "subspace" or self.method != "emeans":
            return
        for name, linear, _k, bank in self._sites:
            q_old = self._frame_snapshots.pop(name, None)
            q_new = self._current_frame(linear)
            if q_old is not None and q_new is not None and bank is not None:
                bank.transport(q_old, q_new, mode=self.transport_mode)

    def stats(self) -> dict[str, BankStats]:
        return {name: bank.last_stats for name, _lin, _k, bank in self._sites if bank is not None and bank.last_stats is not None}

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
