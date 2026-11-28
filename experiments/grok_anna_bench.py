"""Real pretraining benchmark: modular division (x / y mod 97) grokking under
UsuiTrack + Molegrad with ANNA / Spherical E-Means (full vs subspace).

Matches ANNA's exact Transformer grokking setting (2-layer causal Transformer,
50/50 split of x / y mod 97, regularizing activations at the '=' token), sized
at d=256 so every block Linear is genuinely subspace-tracked (r=32 < 256/4)
under UsuiTrack's `lab` rules (`rank_fraction=0.05`, `side='right'`).

Measures both grokking speed (steps to 95% held-out accuracy) and mechanism
reads: `grad_capture_probe`, subspace variance fraction `var_in_Q`, effective
rank inside `Q` vs `Q_perp` (subspace cheating check), and bank health.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.anna_emeans import (
    SubspaceAnnaRegularizer,
    inverse_depth_clusters,
    normalize_activations,
)
from usuitrack import Molegrad, UsuiTrack

P = 97


def make_mod_div_dataset(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pairs = [(x, y, (x * pow(y, P - 2, P)) % P) for x in range(P) for y in range(1, P)]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pairs), generator=g).tolist()
    half = len(pairs) // 2

    def build(idxs):
        xs = torch.tensor([[pairs[i][0], P, pairs[i][1], P + 1] for i in idxs], dtype=torch.long)
        ys = torch.tensor([pairs[i][2] for i in idxs], dtype=torch.long)
        return xs, ys

    return (*build(perm[:half]), *build(perm[half:]))


class GrokTransformer(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.tok = nn.Embedding(P + 2, d)
        self.pos = nn.Embedding(4, d)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    dict(
                        ln1=nn.LayerNorm(d),
                        qkv=nn.Linear(d, 3 * d, bias=False),
                        out=nn.Linear(d, d, bias=False),
                        ln2=nn.LayerNorm(d),
                        fc1=nn.Linear(d, 4 * d, bias=False),
                        fc2=nn.Linear(4 * d, d, bias=False),
                    )
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, P, bias=False)
        self.n_heads = n_heads

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        for blk in self.blocks:
            u = blk.ln1(x)
            q, k, v = blk.qkv(u).chunk(3, dim=-1)
            q, k, v = [z.view(b, t, self.n_heads, -1).transpose(1, 2) for z in (q, k, v)]
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + blk.out(y.transpose(1, 2).contiguous().view(b, t, -1))
            x = x + blk.fc2(F.gelu(blk.fc1(blk.ln2(x))))
        return self.head(self.ln_f(x[:, -1]))


@torch.no_grad()
def effective_rank(x: torch.Tensor) -> float:
    """Roy-Vetterli effective rank of centered activation matrix `[N, d]`."""

    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(xc)
    e = sv.square()
    total = e.sum()
    if total <= 1e-20:
        return 0.0
    p = (e / total).clamp_min(1e-12)
    return math.exp(-(p * p.log()).sum().item())


@torch.no_grad()
def probe_subspace_geometry(
    model: GrokTransformer,
    opt: UsuiTrack | None,
    x_eval: torch.Tensor,
    site_name: str,
) -> dict[str, float]:
    """Measure activation variance inside `Q` vs `Q_perp`, effective ranks, and sphere collapse."""

    captured: dict[str, torch.Tensor] = {}
    handles = []
    target_linears = []
    for li, blk in enumerate(model.blocks):
        lin = getattr(blk, site_name)
        key = f"L{li}.{site_name}"
        target_linears.append((key, lin))
        handles.append(
            lin.register_forward_pre_hook(lambda _m, args, k=key: captured.__setitem__(k, args[0][:, -1, :].detach()))
        )
    model(x_eval)
    for h in handles:
        h.remove()

    out: dict[str, float] = {}
    var_in_q, er_q, er_perp, er_full, mean_pair_cos = [], [], [], [], []
    for key, lin in target_linears:
        x = captured[key].float()
        xc = x - x.mean(dim=0, keepdim=True)
        er_full.append(effective_rank(x))
        z_l2 = normalize_activations(x, mode="l2")
        mean_pair_cos.append((z_l2 @ z_l2.mT).mean().item())
        if opt is not None and "frame" in opt.state.get(lin.weight, {}):
            q = opt.state[lin.weight]["frame"].float()
            xq = xc @ q
            xperp = xc - xq @ q.mT
            tot_v = xc.square().sum().clamp_min(1e-20)
            var_in_q.append((xq.square().sum() / tot_v).item())
            er_q.append(effective_rank(xq))
            er_perp.append(effective_rank(xperp))
    out["erank_full"] = sum(er_full) / len(er_full)
    out["pair_cos_l2"] = sum(mean_pair_cos) / len(mean_pair_cos)
    if var_in_q:
        out["var_in_Q"] = sum(var_in_q) / len(var_in_q)
        out["erank_Q"] = sum(er_q) / len(er_q)
        out["erank_perp"] = sum(er_perp) / len(er_perp)
    return out


def lambda_schedule(step: int, warmup_start: int, warmup_end: int, lam: float, cooldown_start: int, max_steps: int) -> float:
    if lam <= 0.0 or step < warmup_start:
        return 0.0
    if step < warmup_end:
        return lam * (step - warmup_start) / max(1, warmup_end - warmup_start)
    if cooldown_start > 0 and step > cooldown_start:
        frac = min(1.0, (step - cooldown_start) / max(1, max_steps - cooldown_start))
        return lam * (1.0 - 0.9 * frac)
    return lam


def run_arm(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads)
    Xtr, Ytr, Xva, Yva = make_mod_div_dataset(seed=0)
    torch.manual_seed(args.seed)
    model = GrokTransformer(d=args.d, n_heads=4, n_layers=2)

    usui_opt: UsuiTrack | None = None
    mole = None
    if args.optimizer == "adamw":
        opts = [torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))]
    else:
        mat = [p for n, p in model.named_parameters() if p.ndim == 2 and "tok" not in n and "pos" not in n and "head" not in n]
        fb = [p for p in model.parameters() if not any(p is q for q in mat)]
        usui_opt = UsuiTrack(
            [{"params": mat, "frame_init": args.frame_init}],
            lr=args.lr,
            beta=args.beta,
            weight_decay=args.wd,
            rank_fraction=args.rank_fraction,
            side="right",
            diagnostics=True,
        )
        if args.molegrad:
            mole = Molegrad(model, usui_opt)
        fb_opt = torch.optim.AdamW(fb, lr=args.fallback_lr, weight_decay=args.fallback_wd, betas=(0.9, 0.98))
        opts = [usui_opt, fb_opt]

    reg: SubspaceAnnaRegularizer | None = None
    if args.method != "none":
        if args.method == "exact":
            # ANNA shrinks k geometrically with depth.
            ks = [args.k_early, args.k_late]
        else:
            ks = inverse_depth_clusters(len(model.blocks), args.k_early, args.k_late)
        sites = [(f"L{i}.{args.site}", getattr(blk, args.site), ks[i]) for i, blk in enumerate(model.blocks)]
        reg = SubspaceAnnaRegularizer(
            sites,
            optimizer=usui_opt,
            space=args.space,
            method=args.method,
            transport=args.transport,
            token_index=-1,  # '=' token, matching ANNA
            engine=args.engine,
            alpha=args.alpha,
            rho=args.rho,
            eta=args.eta,
            total_steps=args.max_steps,
            revival=args.revival,
            revival_every=5,
            norm_mode=args.norm_mode,
        )

    batch_gen = torch.Generator().manual_seed(args.seed + 99)
    t0 = time.perf_counter()
    history = []
    steps_to_50 = None
    steps_to_95 = None

    for step in range(1, args.max_steps + 1):
        ix = torch.randint(0, len(Xtr), (args.batch_size,), generator=batch_gen)
        lam = lambda_schedule(step, args.warmup_start, args.warmup_end, args.lam, args.cooldown_start, args.max_steps)
        if reg is not None:
            reg.enabled = lam > 0.0
        for o in opts:
            o.zero_grad()
        logits = model(Xtr[ix])
        task_loss = F.cross_entropy(logits, Ytr[ix])
        anna_val = 0.0
        if reg is not None and lam > 0.0:
            anna_loss = reg.pop_loss()
            if anna_loss is not None:
                anna_val = anna_loss.item()
                total_loss = task_loss + lam * anna_loss
            else:
                total_loss = task_loss
        else:
            if reg is not None:
                reg.pop_loss()
            total_loss = task_loss
        total_loss.backward()
        if reg is not None:
            reg.snapshot_frames()
        for o in opts:
            o.step()
        if reg is not None:
            reg.transport_frames()

        if step % args.eval_every == 0 or step == args.max_steps:
            if reg is not None:
                reg.enabled = False
            with torch.no_grad():
                tr_acc = (model(Xtr[:512]).argmax(-1) == Ytr[:512]).float().mean().item()
                va_logits = model(Xva)
                va_loss = F.cross_entropy(va_logits, Yva).item()
                va_acc = (va_logits.argmax(-1) == Yva).float().mean().item()
            if steps_to_50 is None and va_acc >= 0.50:
                steps_to_50 = step
            if steps_to_95 is None and va_acc >= 0.95:
                steps_to_95 = step
            geom = probe_subspace_geometry(model, usui_opt, Xtr[:512], args.site)
            diag = usui_opt.pop_diagnostics() if usui_opt is not None else {}
            bstats = reg.stats() if reg is not None else {}
            row = {
                "step": step,
                "sec": round(time.perf_counter() - t0, 1),
                "tr_loss": round(task_loss.item(), 4),
                "tr_acc": round(tr_acc, 4),
                "va_loss": round(va_loss, 4),
                "va_acc": round(va_acc, 4),
                "anna_loss": round(anna_val, 4),
                "lam": round(lam, 4),
                "cap": round(diag.get("grad_capture_probe", diag.get("grad_capture", 0.0)), 4),
                **{k: round(v, 4) for k, v in geom.items()},
            }
            if bstats:
                row["eff_k"] = round(sum(s.effective_k for s in bstats.values()) / len(bstats), 2)
                row["dead"] = round(sum(s.dead_frac for s in bstats.values()) / len(bstats), 3)
                row["c_cos"] = round(sum(s.mean_cos for s in bstats.values()) / len(bstats), 4)
                row["c_step"] = round(sum(s.centroid_step_rad for s in bstats.values()) / len(bstats), 4)
            history.append(row)
            if args.verbose:
                print(
                    f"[{args.name:20s}] step={step:4d} ({row['sec']:5.1f}s) "
                    f"tr={row['tr_acc']:.3f} va={row['va_acc']:.3f} vloss={row['va_loss']:.3f} "
                    f"cap={row['cap']:.3f} varQ={row.get('var_in_Q',0):.3f} "
                    f"erQ={row.get('erank_Q',0):.1f}/{row.get('erank_perp',0):.1f} "
                    f"ek={row.get('eff_k',0):.1f} dead={row.get('dead',0):.2f}",
                    flush=True,
                )
            if args.stop_at_99 and va_acc >= 0.99 and step >= args.warmup_end + 200:
                break

    if reg is not None:
        reg.remove()
    return {
        "name": args.name,
        "config": vars(args),
        "steps_to_50": steps_to_50,
        "steps_to_95": steps_to_95,
        "final": history[-1],
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="run")
    p.add_argument("--optimizer", choices=("usuitrack", "adamw"), default="usuitrack")
    p.add_argument("--molegrad", action="store_true", default=False)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=0.33)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--fallback-lr", type=float, default=1e-3)
    p.add_argument("--fallback-wd", type=float, default=1.0)
    p.add_argument("--rank-fraction", type=float, default=0.05)
    p.add_argument("--frame-init", choices=("random", "range_finder"), default="random")
    p.add_argument("--method", choices=("none", "exact", "emeans"), default="none")
    p.add_argument("--space", choices=("full", "subspace"), default="subspace")
    p.add_argument("--site", choices=("out", "fc1", "qkv", "fc2"), default="out")
    p.add_argument("--engine", default="emeans_fixed")
    p.add_argument("--revival", default="cost_axis_split")
    p.add_argument("--transport", default="polar")
    p.add_argument("--norm-mode", default="bn_l2")
    p.add_argument("--k-early", type=int, default=16)
    p.add_argument("--k-late", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=0.3)
    p.add_argument("--lam", type=float, default=0.3)
    p.add_argument("--warmup-start", type=int, default=200)
    p.add_argument("--warmup-end", type=int, default=500)
    p.add_argument("--cooldown-start", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--stop-at-99", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out-json", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = run_arm(args)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(
        f"RESULT {res['name']:22s} s50={str(res['steps_to_50']):>5s} s95={str(res['steps_to_95']):>5s} "
        f"va={res['final']['va_acc']:.4f} vloss={res['final']['va_loss']:.4f} "
        f"cap={res['final']['cap']:.3f} varQ={res['final'].get('var_in_Q',0):.3f} "
        f"erQ={res['final'].get('erank_Q',0):.1f}/{res['final'].get('erank_perp',0):.1f}",
        flush=True,
    )
