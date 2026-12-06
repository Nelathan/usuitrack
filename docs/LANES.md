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
uv run python experiments/llm_synth_smoke.py \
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
`TRACKER_ETA`, `FULL_SHARE`, or `KERNEL_RANK` — are patched by a runner, never
by adding an optimizer argument:

```python
import sys; sys.path.insert(0, "/home/djg/Projects/usuitrack")
import experiments.llm_synth_smoke as smoke
import usuitrack.frame
usuitrack.frame.TRACKER_ETA = 0.05
sys.argv = ["llm_synth_smoke.py", *sys.argv[1:]]
smoke.main()
```

`tests/test_llm_harness.py` guards the harness wiring and runs with the suite.

## Anima — ai-toolkit

From `/home/djg/Projects/ai-toolkit` (`uv`-managed `.venv`):

```bash
uv run python run.py config/train_full_fine_tune_anima_usuitrack.yaml
```

2B Cosmos DiT full finetune (`optimizer: usuitrack`, `optimizer_params` carrying
`rank_fraction` and `fallback_lr`). On the 12 GB card, bs16 fits with
`Molegrad` (or `release_matrix_grads`) + `gradient_checkpointing` +
`block_compile`; accumulation without activation offloading (`bs8 x 2` or
`bs4 x 4`) beats offloading on both speed and peak VRAM (`docs/FACTS.md`). Set
`name` in the config for the output directory.

- **Output goes on `/mnt/luna`, not `/mnt/mars`.** Mars is full; `/mnt/pluto` is
  read-only. Each Anima checkpoint is 3.9 GB plus optimizer state (~20 GB for 5
  checkpoints). Luna (`ntfs3`, ~98 MB/s) supports sqlite WAL.
- **Read Anima from sqlite, not wandb.** `<output>/loss_log.db` (tables `steps`,
  `metric_keys`, `metrics`, column `value_real`) has live `usuitrack/*` metrics.
  Flow-matching loss does not rank checkpoints — the user reviews the samples.
- **Base distance reads the rounding walk.** `scripts/usuitrack_base_distance.py`
  on bf16 Anima checkpoints mostly measures the `sqrt(steps)` stochastic-rounding
  walk, not learning (`docs/FACTS.md`). Never use it to rank runs.
- **Note on `weight_decay`:** `UsuiTrack` dropped `weight_decay` (`22745ae`);
  strip it from any stale `ai-toolkit` YAML `optimizer_params` before running.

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
