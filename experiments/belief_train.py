"""Self-contained belief-state pretraining benchmark for UsuiTrack (lab only).

Trains a modded-NanoGPT-style Transformer from scratch on a block-diagonal HMM
mixture with an exact Bayes-optimal entropy floor and linear latent-belief
probes (mid/final belief R², multi-step forecast R², residual effective rank),
paired with UsuiTrack's `weight_reads()` and per-step `diagnostics=True` reads.

Supports WSD, nGPT log-annealing, Tencent HY minus-sqrt (`1 - sqrt(r)`), and
cosine schedules. Importable by lab runners without touching `usuitrack/`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from usuitrack import Molegrad, UsuiTrack


# ---------------------------------------------------------------- processes


def mess3(x: float = 0.05, alpha: float = 0.85) -> torch.Tensor:
    """`T[a, i, j]`: transition to j (stay 1 - 2x, else x each), emit token a with prob alpha if a == j."""
    move = torch.full((3, 3), x).fill_diagonal_(1 - 2 * x)
    emit = torch.full((3, 3), (1 - alpha) / 2).fill_diagonal_(alpha)
    return move[None] * emit.T[:, None, :]


def random_hmm(states: int, vocab: int, stay: float, concentration: float, gen: torch.Generator) -> torch.Tensor:
    """Sticky transitions with sparse Dirichlet emissions per destination state."""
    off = torch.rand(states, states, generator=gen)
    off.fill_diagonal_(0)
    move = (1 - stay) * off / off.sum(1, keepdim=True)
    move += stay * torch.eye(states)
    gam = torch.empty(states, vocab).exponential_(generator=gen) ** (1 / concentration)
    emit = gam / gam.sum(1, keepdim=True)
    return move[None] * emit.T[:, None, :]


def stationary(t: torch.Tensor) -> torch.Tensor:
    """Left eigenvector of `sum_a T[a]` with eigenvalue 1, via power iteration."""
    m = t.sum(0).double()
    p = torch.full((len(m),), 1 / len(m), dtype=torch.float64)
    for _ in range(10_000):
        p = p @ m
    return (p / p.sum()).float()


class Process:
    """Block-diagonal HMM mixture; each component starts from its own stationary distribution."""

    def __init__(self, components: list[torch.Tensor], device: torch.device):
        vocab = components[0].shape[0]
        sizes = [c.shape[1] for c in components]
        n = sum(sizes)
        t = torch.zeros(vocab, n, n)
        init = torch.zeros(n)
        o = 0
        for c, s in zip(components, sizes):
            t[:, o : o + s, o : o + s] = c
            init[o : o + s] = stationary(c) / len(components)
            o += s
        self.t, self.init = t.to(device), init.to(device)
        self.vocab, self.states = vocab, n
        self.joint = self.t.permute(1, 0, 2).reshape(n, vocab * n)

    @torch.no_grad()
    def sample(self, batch: int, length: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokens `[B, L]` and exact posterior beliefs `[B, L, S]` after reading tokens `0..t`."""
        state = torch.multinomial(self.init.expand(batch, -1), 1, generator=gen).squeeze(1)
        belief = self.init.expand(batch, -1)
        tokens, beliefs = [], []
        for _ in range(length):
            pick = torch.multinomial(self.joint[state], 1, generator=gen).squeeze(1)
            tok, state = pick // self.states, pick % self.states
            belief = torch.einsum("bi,bij->bj", belief, self.t[tok])
            belief = belief / belief.sum(1, keepdim=True)
            tokens.append(tok)
            beliefs.append(belief)
        return torch.stack(tokens, 1), torch.stack(beliefs, 1)

    def predictive(self, beliefs: torch.Tensor) -> torch.Tensor:
        """Bayes-optimal next-token distribution `[..., V]` from beliefs `[..., S]`."""
        return torch.einsum("...i,aij->...a", beliefs, self.t)

    def forecast(self, beliefs: torch.Tensor, horizon: int) -> torch.Tensor:
        """Bayes distributions of the next `horizon` tokens concatenated: `[..., horizon * V]`."""
        move = self.t.sum(0)
        out, b = [], beliefs
        for _ in range(horizon):
            out.append(self.predictive(b))
            b = b @ move
        return torch.cat(out, -1)


def build_process(a, device: torch.device) -> Process:
    if a.process == "mess3":
        return Process([mess3()], device)
    gen = torch.Generator().manual_seed(a.world_seed)
    comps = [random_hmm(a.hmm_states, a.vocab, a.stay, a.concentration, gen) for _ in range(a.components)]
    return Process(comps, device)


# ---------------------------------------------------------------- model


def rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],))


class Rotary(nn.Module):
    def __init__(self, head_dim: int, length: int, base: float = 10_000.0):
        super().__init__()
        freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        ang = torch.arange(length).float()[:, None] * freq[None]
        self.register_buffer("cos", ang.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", ang.sin()[None, :, None, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        c, s = self.cos[:, : x.shape[1]], self.sin[:, : x.shape[1]]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def linear(fan_in: int, fan_out: int, zero: bool = False) -> nn.Linear:
    lin = nn.Linear(fan_in, fan_out, bias=False)
    if zero:
        nn.init.zeros_(lin.weight)
    else:
        bound = math.sqrt(3) * 0.5 * fan_in ** -0.5  # modded-NanoGPT CastedLinear init
        nn.init.uniform_(lin.weight, -bound, bound)
    return lin


class Block(nn.Module):
    def __init__(self, d: int, heads: int, length: int):
        super().__init__()
        self.heads, self.head_dim = heads, d // heads
        self.qkv = linear(d, 3 * d)
        self.attn_out = linear(d, d, zero=True)
        self.mlp_in = linear(d, 4 * d)
        self.mlp_out = linear(4 * d, d, zero=True)
        self.rotary = Rotary(self.head_dim, length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = self.qkv(rms(x)).view(b, l, 3, self.heads, self.head_dim).unbind(2)
        q, k = self.rotary(rms(q)), self.rotary(rms(k))
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.attn_out(y.transpose(1, 2).reshape(b, l, d))
        return x + self.mlp_out(F.relu(self.mlp_in(rms(x))).square())


class Transformer(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, length: int, grad_checkpoint: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, length) for _ in range(layers))
        self.head = linear(d, vocab, zero=True)
        self.checkpoint = grad_checkpoint

    def forward(self, tokens: torch.Tensor, keep: bool = False) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        x = self.embed(tokens)
        sites = [x] if keep else None
        for blk in self.blocks:
            x = checkpoint(blk, x, use_reentrant=False) if self.checkpoint and torch.is_grad_enabled() else blk(x)
            if sites is not None:
                sites.append(x)
        return self.head(rms(x)).float(), sites


# ---------------------------------------------------------------- optimizers, schedules & metrics


def matrix_roles(model: Transformer) -> dict[torch.Tensor, str]:
    roles: dict[torch.Tensor, str] = {}
    for name, p in model.blocks.named_parameters():
        if p.ndim == 2:
            roles[p] = name.rsplit(".", 2)[-2]
    return roles


def build_optimizers(model: Transformer, a, device: torch.device):
    matrices = [p for p in model.blocks.parameters() if p.ndim == 2] if a.opt == "usuitrack" else []
    rest = [p for p in model.parameters() if not any(p is q for q in matrices)]
    adamw = torch.optim.AdamW(rest, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=device.type == "cuda")
    if a.opt == "adamw":
        return [adamw], [a.lr], None
    by_fan_out: dict[int, list[torch.Tensor]] = {}
    for p in matrices:
        by_fan_out.setdefault(p.shape[0], []).append(p)
    groups = [{"params": ps, "step_rule": "fixed", "norm_bounds": (None, math.sqrt(f))} for f, ps in by_fan_out.items()]
    usui = UsuiTrack(groups, lr=a.usui_lr, beta=a.beta, rank_fraction=a.rank_fraction, diagnostics=a.diagnostics)
    mole = Molegrad(model, usui) if a.molegrad else None
    return [usui, adamw], [a.usui_lr, a.lr], mole


def lr_factor(step: int, steps: int, warmup: int, schedule: str, cooldown: float = 0.2,
              log_rho: float = 0.15, final_ratio: float = 0.0) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    r = (step - warmup) / max(steps - warmup, 1)
    if schedule == "wsd":
        cool = int(cooldown * steps)
        frac = min(1.0, (steps - step) / cool) if cool else 1.0
        return final_ratio + (1.0 - final_ratio) * frac
    if schedule == "log":
        shape = math.log(1.0 + r / log_rho) / math.log(1.0 + 1.0 / log_rho)
        return final_ratio + (1.0 - final_ratio) * (1.0 - shape)
    if schedule == "msqrt":
        return final_ratio + (1.0 - final_ratio) * (1.0 - math.sqrt(r))
    if schedule == "cosine":
        return final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + math.cos(math.pi * r))
    raise ValueError(f"unknown schedule {schedule!r}")


@torch.no_grad()
def participation_ratio(x: torch.Tensor) -> float:
    """Centered covariance participation ratio of residual activations `[N, d]`."""
    xf = x.float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    cov = (xc.mT @ xc / xf.shape[0]).double().cpu()
    vals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    total = vals.sum().item()
    return (total ** 2 / vals.square().sum().item()) if total > 0 else 0.0


def belief_r2(acts: torch.Tensor, beliefs: torch.Tensor) -> float:
    """Affine ridge from activations to beliefs, fitted on first half of tokens, R² on second."""
    n = len(acts) // 2
    x, y = acts.double(), beliefs.double()
    mx, my = x[:n].mean(0), y[:n].mean(0)
    xf = x[:n] - mx
    gram = xf.T @ xf
    gram += 1e-4 * gram.trace() / len(gram) * torch.eye(len(gram), device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(gram, xf.T @ (y[:n] - my))
    pred = (x[n:] - mx) @ w + my
    return 1 - ((pred - y[n:]).square().sum() / (y[n:] - y[n:].mean(0)).square().sum()).item()


@torch.no_grad()
def evaluate(model: Transformer, proc: Process, val: tuple[torch.Tensor, torch.Tensor], a) -> dict:
    tokens, beliefs = val
    model.eval()
    n_pred = tokens[:, 1:].numel()
    pred = proc.predictive(beliefs[:, :-1])
    bayes = -(pred.gather(-1, tokens[:, 1:, None]).clamp_min(1e-30).log()).mean().item()
    target = beliefs[:, :-1].flatten(0, 1)
    forecast = proc.forecast(beliefs[:, :-1], a.horizon).flatten(0, 1)

    losses, sites_all = [], None
    for s in range(0, len(tokens), a.batch):
        tok = tokens[s : s + a.batch]
        logits, sites = model(tok[:, :-1], keep=True)
        losses.append(F.cross_entropy(logits.flatten(0, 1), tok[:, 1:].flatten(), reduction="sum"))
        flat_s = [z.flatten(0, 1).float() for z in sites]
        sites_all = flat_s if sites_all is None else [torch.cat([p, q]) for p, q in zip(sites_all, flat_s)]

    loss = (torch.stack(losses).sum() / n_pred).item()
    row = {
        "loss": loss,
        "bayes": bayes,
        "gap": loss - bayes,
        "r2": [belief_r2(z, target) for z in sites_all],
        "r2_forecast": [belief_r2(z, forecast) for z in sites_all],
        "pr_resid": [participation_ratio(z) for z in sites_all],
    }
    if a.process == "mixture":
        comp_target = target.view(-1, a.components, a.hmm_states).sum(-1)
        row["r2_comp"] = [belief_r2(z, comp_target) for z in sites_all]
    model.train()
    return row


# ---------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description="Belief-state HMM Transformer pretraining bench for UsuiTrack.")
    p.add_argument("--process", choices=["mess3", "mixture"], default="mixture")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--world-seed", type=int, default=0)
    p.add_argument("--components", type=int, default=32)
    p.add_argument("--hmm-states", type=int, default=3)
    p.add_argument("--vocab", type=int, default=16)
    p.add_argument("--stay", type=float, default=0.9)
    p.add_argument("--concentration", type=float, default=0.5)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--opt", choices=["usuitrack", "adamw"], default="usuitrack")
    p.add_argument("--usui-lr", type=float, default=0.03)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--rank-fraction", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=3e-3, help="AdamW lr (embed/head, or full model under --opt adamw)")
    p.add_argument("--molegrad", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--warmup", type=int, default=250)
    p.add_argument("--schedule", choices=["wsd", "log", "msqrt", "cosine"], default="wsd")
    p.add_argument("--cooldown", type=float, default=0.2, help="WSD linear decay tail fraction")
    p.add_argument("--log-rho", type=float, default=0.15, help="nGPT log-annealing shape parameter")
    p.add_argument("--final-ratio", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--val-seqs", type=int, default=512)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out", type=Path, default=None, help="optional path to write JSON log")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    a = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    proc = build_process(a, device)
    val = proc.sample(a.val_seqs, a.length + 1, torch.Generator(device=device).manual_seed(10_000 + a.world_seed))
    data_gen = torch.Generator(device=device).manual_seed(a.seed)
    model = Transformer(proc.vocab, a.d, a.layers, a.heads, a.length, grad_checkpoint=a.grad_checkpoint).to(device)
    opts, peaks, _mole = build_optimizers(model, a, device)
    usui = opts[0] if a.opt == "usuitrack" else None
    roles = matrix_roles(model) if usui is not None else None
    mid_idx = a.layers // 2

    log, t0 = [], time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, "time": time.time() - t0, **evaluate(model, proc, val, a)}
            diag_str = ""
            if usui is not None:
                wr = usui.weight_reads(roles=roles)
                diag = usui.pop_diagnostics() if step > 0 and a.diagnostics else {}
                row["weight_reads"] = wr
                row["diagnostics"] = diag
                diag_str = (
                    f" | nr={wr['weights/norm_ratio']:.3f} sr={wr['weights/stable_rank']:.3f}"
                    f" part={wr['weights/participation']:.3f}"
                )
                if diag:
                    diag_str += (
                        f" cos={diag.get('grad_moment_cosine', float('nan')):+.3f}"
                        f" mpr={diag.get('moment_participation', float('nan')):.2f}"
                        f" spd={diag.get('transport_speed', float('nan')):.3f}"
                    )
            log.append(row)
            print(
                f"step={step:5d} t={row['time']:6.1f}s gap={row['gap']:.4f}"
                f" b{mid_idx}={row['r2'][mid_idx]:.3f} b{a.layers}={row['r2'][-1]:.3f}"
                f" fc{a.layers}={row['r2_forecast'][-1]:.3f} pr{a.layers}={row['pr_resid'][-1]:.1f}{diag_str}",
                flush=True,
            )
        if step == a.steps:
            break
        tokens, _ = proc.sample(a.batch, a.length + 1, data_gen)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
            logits, _ = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        loss.backward()
        f = lr_factor(step, a.steps, a.warmup, a.schedule, a.cooldown, a.log_rho, a.final_ratio)
        for opt, peak in zip(opts, peaks):
            for g in opt.param_groups:
                g["lr"] = peak * f
            opt.step()
            opt.zero_grad(set_to_none=True)

    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}, indent=2))
    return log


if __name__ == "__main__":
    main()
