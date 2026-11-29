"""Lab runner: LFM3-1.7B finetune with ELSA on writer inputs (`mixers`, `writers`, `attn`, or `all`).

Follows AGENTS.md's runner pattern (patches `experiments.llm_synth_smoke` without
adding optimizer arguments). Supports:
- `--elsa-lam`: constant ELSA strength after warmup (default 0.0 = disabled / pure baseline)
- `--elsa-warmup-start` / `--elsa-warmup-end`: linear warmup window for lam (0/0 = no warmup)
- `--elsa-k`: constant centroid count per site (default 64)
- `--elsa-period`: apply ELSA every P steps starting at step 1 (default 1)
- `--elsa-revival`: `none` or `cost_axis_split`
- `--elsa-sites`: `mixers` (`o_proj` + `conv.out_proj`), `attn` (`o_proj`), `writers` (`mixers` + `w2`), or `all`
- `--elsa-mask-labels` / `--no-elsa-mask-labels`: respect classic causal loss mask (`labels[:, 1:] != -100`, default on)
- `--elsa-probe-lams`: comma-separated lams for a quick 1-step-per-lam gradient-ratio check (exits after probe)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ELSA_ROOT = ROOT.parents[2] / "elsa" if ROOT.parts[-2:] == ("worktrees", "anna-emeans") else ROOT.parent / "elsa"
if ELSA_ROOT.exists():
    sys.path.insert(0, str(ELSA_ROOT))

import torch
from elsa import Elsa
import experiments.llm_synth_smoke as smoke


def _site_filter(kind: str):
    if kind == "mixers":
        return lambda name, _m: name.endswith((".self_attn.o_proj", ".conv.out_proj"))
    if kind == "attn":
        return lambda name, _m: name.endswith(".self_attn.o_proj")
    if kind == "writers":
        return lambda name, _m: name.endswith((".self_attn.o_proj", ".conv.out_proj", ".feed_forward.w2"))
    if kind == "all":
        return lambda name, _m: name.startswith("model.layers.")
    raise ValueError(f"Unknown --elsa-sites {kind!r}")


def _lam_at(step: int, lam: float, w_start: int, w_end: int) -> float:
    if lam <= 0.0:
        return 0.0
    if w_end <= w_start:
        return lam if step >= w_start else 0.0
    if step < w_start:
        return 0.0
    if step < w_end:
        return lam * (step - w_start) / max(1, w_end - w_start)
    return lam


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--elsa-lam", type=float, default=0.0)
    p.add_argument("--elsa-warmup-start", type=int, default=0)
    p.add_argument("--elsa-warmup-end", type=int, default=0)
    p.add_argument("--elsa-k", type=int, default=64)
    p.add_argument("--elsa-period", type=int, default=1)
    p.add_argument("--elsa-alpha", type=float, default=0.05)
    p.add_argument("--elsa-rho", type=float, default=1.0)
    p.add_argument("--elsa-engine", type=str, default="polar_sum")
    p.add_argument("--elsa-revival", type=str, default="none")
    p.add_argument("--elsa-revival-every", type=int, default=5)
    p.add_argument("--elsa-sites", type=str, default="writers")
    p.add_argument("--elsa-mask-labels", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--elsa-probe-lams", type=str, default="")
    elsa_args, rest = p.parse_known_args()

    period = max(1, int(elsa_args.elsa_period))
    state: dict = {
        "elsa": None,
        "step": 0,
        "probe_lams": [float(x) for x in elsa_args.elsa_probe_lams.split(",") if x.strip()],
    }

    orig_compile = smoke.maybe_compile_training_model
    orig_train_step = smoke.train_step
    orig_cce_loss = smoke.cce_causal_lm_loss
    orig_wandb_log = smoke.wandb_log

    def wrapped_compile(model, enabled):
        if elsa_args.elsa_lam > 0.0 or state["probe_lams"]:
            elsa = Elsa.attach(
                model,
                site_filter=_site_filter(elsa_args.elsa_sites),
                k=elsa_args.elsa_k,
                lam=0.0,
                accum_steps=1,
                engine=elsa_args.elsa_engine,
                alpha=elsa_args.elsa_alpha,
                rho=elsa_args.elsa_rho,
                revival=elsa_args.elsa_revival,
                revival_every=elsa_args.elsa_revival_every,
                diagnostics=True,
            )
            state["elsa"] = elsa
            print(
                f"[ELSA] attached to {len(elsa.banks)} sites ({elsa_args.elsa_sites}): "
                f"k={elsa_args.elsa_k}, P={period}, engine={elsa_args.elsa_engine}, "
                f"alpha={elsa_args.elsa_alpha}, revival={elsa_args.elsa_revival} (every {elsa_args.elsa_revival_every}), "
                f"mask_labels={elsa_args.elsa_mask_labels}, lam={elsa_args.elsa_lam} "
                f"(warmup {elsa_args.elsa_warmup_start}->{elsa_args.elsa_warmup_end})",
                flush=True,
            )
        else:
            print("[ELSA] disabled (pure baseline)", flush=True)
        return orig_compile(model, enabled)

    def wrapped_cce_loss(model, batch, *args, **kwargs):
        elsa: Elsa | None = state["elsa"]
        if elsa is not None and elsa.active and elsa_args.elsa_mask_labels and torch.is_grad_enabled():
            labels = batch["labels"]
            mask = torch.zeros_like(labels, dtype=torch.bool)
            mask[:, :-1] = labels[:, 1:] != -100
            elsa.set_token_mask(mask)
        return orig_cce_loss(model, batch, *args, **kwargs)

    def wrapped_train_step(model, optimizer, trainable, batches, start_index, grad_accum_steps, *args, **kwargs):
        elsa: Elsa | None = state["elsa"]
        state["step"] += 1
        step = state["step"]
        active = False
        if elsa is not None:
            if state["probe_lams"]:
                active = True
                idx = min(step - 1, len(state["probe_lams"]) - 1)
                lam = state["probe_lams"][idx]
            else:
                active = ((step - 1) % period) == 0
                lam = _lam_at(step, elsa_args.elsa_lam, elsa_args.elsa_warmup_start, elsa_args.elsa_warmup_end)
            elsa.set_active(active)
            if active:
                elsa.set_strength(lam, accum_steps=grad_accum_steps)
        result = orig_train_step(model, optimizer, trainable, batches, start_index, grad_accum_steps, *args, **kwargs)
        if elsa is not None and active:
            elsa.step()
            if state["probe_lams"]:
                d = elsa.pop_diagnostics()
                print(
                    f"[ELSA-PROBE] step={step} lam={elsa.lam:.4g} "
                    f"grad_ratio={d.get('grad_ratio', 0):.5f} elsa_loss={d.get('elsa_loss', 0):.4f} "
                    f"cos={d.get('mean_cos', 0):.4f} eff_k={d.get('effective_k', 0):.2f} "
                    f"dead={d.get('dead_frac', 0):.3f} c_step={d.get('centroid_step_rad', 0):.4f}",
                    flush=True,
                )
        return result

    def wrapped_wandb_log(wandb_run, data, step):
        elsa: Elsa | None = state["elsa"]
        if elsa is not None and not state["probe_lams"] and any(k.startswith(("opt/", "usuitrack/")) for k in data):
            d = elsa.pop_diagnostics()
            if d:
                data = dict(data)
                data["elsa/lam"] = elsa.lam
                for k, v in d.items():
                    data[f"elsa/{k}"] = v
                print(
                    f"[ELSA] step={step} lam={elsa.lam:.4g} "
                    f"grad_ratio={d['grad_ratio']:.4f} loss={d['elsa_loss']:.4f} "
                    f"cos={d['mean_cos']:.4f} eff_k={d['effective_k']:.1f} "
                    f"dead={d['dead_frac']:.3f} c_step={d['centroid_step_rad']:.4f} rev={d['revivals']:.0f}",
                    flush=True,
                )
        return orig_wandb_log(wandb_run, data, step)

    smoke.maybe_compile_training_model = wrapped_compile
    smoke.cce_causal_lm_loss = wrapped_cce_loss
    smoke.train_step = wrapped_train_step
    smoke.wandb_log = wrapped_wandb_log

    if os.environ.get("HF_HUB_OFFLINE") == "1":
        orig_hf_first = smoke.hf_first_parquet_texts

        def offline_hf_first(repo_id: str, limit: int, dataset_format="auto", offset: int = 0):
            hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
            snaps = sorted((hub / f"datasets--{repo_id.replace('/', '--')}" / "snapshots").glob("*"))
            for snap in reversed(snaps):
                parquets = sorted(snap.rglob("*.parquet"))
                if parquets:
                    rel = str(parquets[0].relative_to(snap))
                    return smoke.parquet_texts(parquets[0], limit, dataset_format, offset), rel
            return orig_hf_first(repo_id, limit, dataset_format, offset)

        smoke.hf_first_parquet_texts = offline_hf_first

    sys.argv = ["llm_synth_smoke.py", *rest]
    smoke.main()


if __name__ == "__main__":
    main()
