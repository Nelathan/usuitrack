# Training Lanes & Operational Traps

Runbooks for the two lab harnesses. Both measure this working tree, so they run
whichever branch is checked out. **Always launch training or calibration jobs in
the background, never in the foreground.**

## Olmicro-275M / 1.4B — the lab harness (`experiments/`)

From the repo root on `lab`. `uv sync` installs the `lab` dependency group by
default (`flash-linear-attention` is included; Olmicro and LFM3 do not need
`causal-conv1d`). Defaults are `allenai/olmicro-275m-base` pinned to `04437a6`
(`--model allenai/olmicro-1.4b-base --model-revision fa0993b` for 1.4B), with
`expandable_segments`, input side everywhere, and Molegrad on (`--no-molegrad`
forms `G`):

```bash
uv run python experiments/llm_train.py \
  --max-steps 1000 --batch-size 16 --eval-every 100 --wandb-log-every 25 \
  --seed 1 --usuitrack-lr 4e-4 --beta 0.95 \
  --lr-warmup-steps 100 --lr-decay-steps 100 --lr-decay linear --lr-final-ratio 0.0 \
  --rank-fraction 0.05 --no-final-sample --wandb-run <name>
```

At `0.53 s/step` (`2.24 GiB` peak), 1k steps on `olmicro-275m-base` take ~9.2 min.

**LFM3-1.7B** (`--model LiquidAI/LFM3-1.7B-Base --model-revision 545fc8f`):
~3.9 s/step at bs16 (`7.5 GB` peak), so 500 steps take ~33 min and 1k steps over
an hour. Run 500 (or 250 for a quick read), keeping length a multiple of the
eval cadence (100). Pass `--beta`, `--usuitrack-lr`, `--lr-final-ratio`, and
`--rank-fraction` explicitly so logs name their own arm. `--basis-lag-diagnostic
--basis-lag-interval 10` adds frame-tracking reads (use for tracker diagnostics,
not regular runs). Read `usuitrack_final_val_loss` (target),
`usuitrack_final_retention_val_loss` (source), and `usuitrack_last_logged_*` at
the end of the log.

**LFM2.5-350M** (legacy lane): needs `uv sync --group lfm25` and
`--model LiquidAI/LFM2.5-350M-Base --model-revision main --rank-fraction 0.1
--usuitrack-lr 1e-4 --lr-decay linear --max-steps 1000` (~0.89 s/step at bs16,
2.7 GB peak).

**Experiment knobs the release does not expose** — module constants such as
`TRACKER_ETA`, `FULL_SHARE`, or `BLOCK_BYTES` — are patched by a runner, never
by adding an optimizer argument:

```python
import sys; sys.path.insert(0, "/home/djg/Projects/usuitrack")
import experiments.llm_train as train
import usuitrack.optimizer
usuitrack.optimizer.TRACKER_ETA = 0.05
sys.argv = ["llm_train.py", *sys.argv[1:]]
train.main()
```

`tests/test_llm_harness.py` guards the harness wiring and runs with the suite.

## Anima — ai-toolkit

From `/home/djg/Projects/ai-toolkit` (branch `usuitrack-molegrad`, `uv`-managed `.venv`):

```bash
/home/djg/Projects/ai-toolkit/.venv/bin/python run.py config/<run>.yaml
```

2B Cosmos DiT full finetune (`optimizer: usuitrack`, `side: right` everywhere, `molegrad: true`, `release_matrix_grads: false`, `rank_fraction: 0.05`, `beta: 0.95`, `fallback_lr = 0.4 * lr`, `fallback_betas: [0.95, 0.95]`, `fallback_weight_decay: 0.0`, `lr_scheduler: warmup_stable_linear_decay`). With `train_text_conditioner: true` and `ignore_if_contains: ["text_conditioner.embed"]`, UsuiTrack covers all 515 2D linears across `transformer` + `time_embed` + `text_conditioner` (`2058.10M` params; `514` tracked + `1` full-space `proj_out`), `StochasticAdamW` covers `169` 1D tensors (`69.1k`), and `block_compile: true` compiles all 34 blocks (`28` transformer + `6` conditioner).

- **Batching on the 12 GB card:** Use **`bs4 x 4` without activation offloading** (`7.12 GiB` peak alloc / `7.46 GiB` reserved, `~9.2–9.4 s/it`, zero OOMs across 2,800+ steps). `bs8 x 2` without offloading OOMs on aspect-ratio buckets (and `ai-toolkit` silently skips batches).
- **Standing Anima cadence & schedule defaults:** `log_every: 20`, `sample_every: 96` (half-epoch on the 192-step dataset), `save_every: 192` (every epoch), linear decay over the final epoch to `min_lr_ratio: 0.0`. For longer curated-data runs (10–20 epochs), **`lr = 2e-5`** (`lr_eff = 1.25e-4`, `fallback_lr = 8e-6`) is the clean operating point (`4e-5–5e-5` moves fast early but degrades on multi-epoch plateaus; `docs/FACTS.md`).
- **Warm-load continuation:** Each diffusers checkpoint directory stores its own `optimizer.pt` (`485.8 MB`, `~4.4 GB` total per checkpoint). To continue or step down LR from a checkpoint without losing `M`, point `model_paths` at `{transformer: <ckp>, text_conditioner: <ckp>, optimizer: <ckp>/optimizer.pt}` with `num_warmup_steps: 0` (the loader moves optimizer state via CPU and restores the new YAML LR into `param_groups`).
- **Output goes on `/mnt/luna`, not `/mnt/mars`.** Mars is full; `/mnt/pluto` is read-only. Budget `~4.4 GB` per saved checkpoint (~26 GB for 6 checkpoints). Luna (`ntfs3`, ~98 MB/s) supports sqlite WAL.
- **Read Anima from sqlite and samples.** `<output>/loss_log.db` (tables `steps`, `metric_keys`, `metrics`, column `value_real`) holds live `train/loss`, `train/lr`, `train/lr_eff`, `usuitrack/*`, and per-role `norm_ratio/*`, `stable_rank/*`, `step_norm/*` weight reads. Flow-matching loss does not rank checkpoints — the user reviews the samples.
- **Base distance reads the rounding walk.** `scripts/usuitrack_base_distance.py` on bf16 Anima checkpoints mostly measures the `sqrt(steps)` stochastic-rounding walk, not learning (`docs/FACTS.md`). Never use it to rank runs.
- **Note on `weight_decay`:** `UsuiTrack` dropped `weight_decay` (`22745ae`); strip it from any stale `ai-toolkit` YAML `optimizer_params` before running.

## Operational traps

- **ai-toolkit always saves at the end of a job.** `save_every` past the last
  step suppresses periodic saves only; budget disk or delete throwaway
  checkpoints afterwards.
- **Poll long runs every ~25 minutes**, not 50, to keep the session context
  cache warm.
- **A `nohup` wrapper exiting is not the run finishing.** Check the log.
- **Running a script by path puts its own directory on `sys.path`**, not the
  repo root. Insert `/home/djg/Projects/usuitrack` in scratch runners.
- **LR is not anchored across batch changes.** Scale by `sqrt(tokens per step)`.
- **Noise floor** (`docs/FACTS.md`, "Run-to-run noise"): same-seed deltas under
  ~1e-3 target / 2–6e-3 source (LFM2.5) or 6e-4 / 1e-3 (LFM3) are not claims.
  Compare at a shared eval step and seed to cancel batch wiggle.
