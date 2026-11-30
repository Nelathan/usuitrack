# Handover

Written 2026-10-28, updated 2026-11-16. Orientation only; `PLAN.md` carries the questions,
`FACTS.md` the insights, `AGENTS.md` how to run things.

## ELSA on LFM3, 2026-11-30 (read first)

`docs/topics/elsa.md` carries the working setup, wiring contract and paired 1k
record (writers, K=64, P=10, masked, SR: target `+0.0021`, p50 `-0.0053`, faster
step, `+1.55 GB`). `../elsa` is pushed (`9f6cd60`). Runner: `experiments/elsa_lfm3.py`
(`37ad769`). Offline wandb runs sit in `wandb/offline-run-2026112*`; sync with
`uv run --no-sync wandb sync <dir>`. Not measured: nanodit, packed/zero-padded LFM3
(new baseline needed), seed noise of the quantile gains, source per-step series.
To review: `37ad769` and the topic rewrite. `tests/test_llm_harness.py` showed 3
failures while the GPU was busy (c10d double-registration, `Lfm2ForCausalLM`
import, CUDA error); see the suite result in the commit following this entry.

## Group V, 2026-11-15 (read this first)

A new arc: `docs/topics/fast-step.md` carries the decisions, the six chapters in order, the nanodit baselines and
the open nuance. Chapter 1, the defaults, is in: the twin with Newton-Schulz every step is the release's
tracker (`063dc18`), its frame moment stored split with the in-span part in fp32 (FACTS, "The frame moment's
in-span part needs fp32"); `side` defaults to `right`, and the harness runs Molegrad, so the diagonal aim, by default.
Chapter 2 (`||Z||` once, phase two per matrix) and chapter 3 (blocks: SPEC "Blocks", FACTS "Blocks take
nanodit's `step()` from 140 to about 62 ms") are in. A block is a run of same-shaped matrices in param order under a
256 MiB cap, not a model block, which the optimizer cannot see. Compact after each chapter is committed.
Night of 2026-11-16 into the day: chapter 6 is in, the weight write a Triton kernel on CUDA with the eager
write as the CPU path (`8cba722`; FACTS, "The CUDA write takes nanodit's `step()` from 79 to 45 ms"); chapter 5's
graph is dropped (you). Molegrad reads a held frame at backward (`0718526`), which frees chapter 4's deferred
tracker to move frames during the next forward. Chapter 4 is next, its seam around tiny-dit's loop, which
knows its last micro-batch. The frame's polar stays Newton-Schulz's five steps: one Polar Express step loses
most of the capture, since `Q+Y` has a condition number of 35-55 (FACTS, "One polar step cannot follow").
Both polar maps now run on the `r x r` Gram, a Triton kernel up to `r = 96` (`usuitrack/gram.py`; topic,
"the polar on the Gram"). Ranks now come in steps of 32, to the nearest, capped at 256 (SPEC "Coordinates"); FACTS
numbers before 2026-11-16 ran the old per-plane rule. `StochasticAdamW` steps in one Triton launch on
CUDA (`usuitrack/adamw.py`; FACTS, "The fused fallback"). The 32 grid holds above 128 too (user; aligned ranks
run no slower than their unaligned neighbours, `outputs/rank_grid_bench.log`, one noisy read).
Agreed next, in order (user, 2026-11-16):
1. PLAN X5: the full space is in (`df79f02`, a quarter of `s`, no frame). Next the read of which module
   gets how much step on nanodit, `ada` full against tracked at `c = 0.1`. Checkpoints that tracked a
   matrix now full are refused on load.
2. A whole-iteration CUDA graph probe on nanodit: capture forward and backward of tiny-dit's step, the
   optimizer outside, and read how much of the ~34 ms GPU idle (19 forward, 15 backward over 4
   micro-batches) comes back. A graph would need device-side `lr` and AdamW scalars (both host floats
   now, baked at capture) and static inputs; it reopens chapter 5, dropped for the step alone.
3. Chapter 4's seam is `optimizer.arm()` before the last backward (user); `arm()` is captured with the
   iteration under a graph. Its overlap ceiling is ~10 ms of 258 unless a side stream shares SMs.
float64 is unsupported (user).
To review, each read by a review subagent: `af8ef61`, `6698f19`, `ea3092b`, `5ba1ae4`, `b4edb07`, `0718526`,
`8cba722`, and the write-up after them.

## Group X, 2026-11-15

State: `docs/topics/subspace-evolution.md` (Status, Candidates) and FACTS, "A
warm frame matches an exact Gram EMA's" and "Residual writers on the input
side". The twin is the release's tracker. The input side's writer step costs
source in finetuning, at writer `lr` x1, 0.6 and 0.35 and for `o_proj` alone;
every matrix takes it by default anyway (user; ARCHIVE, "every matrix on the
input side"), which closes X5.

Open in X: X1-X4 as in the topic doc. Parked:
1. The bubbleforce note in the nanodit repo (negative cosine, `lr` and `beta`
   under moment plus polar), unread; it bears on the maximum step, not on
   tracking.
2. `outputs/stream/` (48 GB) stays until the user agrees no more replays are
   needed. Unexplained: `record_stream.py`'s hooks do not fire under compiled
   decoder layers though the retired S4 instrument's hooks did; it records with
   `--no-torch-compile`.

## Where it stands

The release cleanup is on `lab`: one optimizer with a minimal surface, its
maths in `docs/SPEC.md`, history moved to `docs/notes/` and `docs/ARCHIVE.md`.
PLAN holds N (norm), S (subspace gradients: S1 accumulation, S2 weight
gradients from both streams), M1 (where magnitude is dropped), T (side), and a
one-line index of the parked ones. Closed: L1, `lr` does not transfer across
sizes, the release defaults to `4e-5`, LFM3's; S3 and S4, frames track from
the streams, the input side from `X` weighted by `delta`'s token norms; every
matrix on the input side by default, over a measured source cost in finetuning
(ARCHIVE, "every matrix on the input side"); a live aim does not make rank 0.1 pay.

**Molegrad is in the package and on `lab`** (fast-forwarded from
`projected-grads` 2026-10-31; old `lab` was `068d85c`): `Molegrad(model, optimizer)` beside the `G` path, the
harness default and README's recommended path since 2026-11-15, SPEC "Molegrad". No `dW`, the diagonal
aim, no step ever holds `G`, accumulation works; ties `G` through 1k steps on
LFM3 at 3.66 against 4.09 s/step, and both beat a memory-matched LoRA (R2
closed, README's Result). Resume is tested; a review subagent's five
silent bugs are fixed, each with a test. M1 closed: the magnitude goes at `Z`.
On CUDA the weight write is a Triton kernel (fast-step chapter 6); `rank_fraction` defaults to 0.05.

- **Package:** `frame.py` (fit, aim, the twin's `follow`, retraction),
  `polar.py` (balanced Newton-Schulz), `optimizer.py`, `molegrad.py`,
  `diagnostics.py`, `stochastic.py`. Left is right on the transpose; state per matrix is `frame`,
  `moment`, `frame_moment` and `frame_moment_span` (fp32). **Old checkpoints do not load** (a `left` moment is now
  `[n,r]`); one without the frame moment starts it at zero. Phase two runs batched per block (SPEC "Blocks"), with no `eigh`
  and no host read after the first frame's fit.
- **Surface:** `lr`, `beta`, `weight_decay`, `rank_fraction`, `side`,
  `release_matrix_grads`, `diagnostics`; per group also `step_rule`,
  `frame_init` and `norm_bounds`; `Molegrad` wraps a model and the
  optimizer. Accumulation works without release, raises with it, works under
  molegrad. The lr schedule is the trainer's.
- **Telemetry:** on/off, self-describing reads (`READS`). Transport,
  persistence and role breakouts are `LabDiagnostics`, installed
  by the harness; `transport_spin` is gone.
- **Harness:** LFM3-1.7B pinned at `545fc8f` is the default model, at the
  standard arm (constant `4e-5` after a 50-step warmup, rank 0.05, 500
  steps, eval every 100); a shorter run is a prefix of a longer one, 1k only
  for the late plateau. The LFM2.5 lane's
  arm is in AGENTS. Lag reads only for tracker diagnostics. The S3 and S4
  shadow-frame instruments are retired (ARCHIVE has their closure).
- **Fixed:** fp16 targets were stochastically rounded on bf16's grid; a stale
  group index after `load_state_dict`; hooks missing on later param groups;
  `pop()` making two transfers; a NaN gradient turning `grad_capture` NaN; lab
  frame-motion reads sampling only the first param group.
- **Verified:** 89 tests on `lab` (CPU and the GPU, torch 2.14); golden trajectories from the old code reproduced to
  ~5e-6 relative; `release-clean-s1`, the standard arm: 1.652230 / 3.057482 against the
  reference 1.652199 / 3.058867, 1.133 s/step (FACTS).
  `examples/train_pytorch.py`, `train_hf_trainer.py` and `train_unsloth.py`
  (unsloth 2026.10.11, env `outputs/unsloth/env`) run in both modes.

## Release

`main` is reset to `origin/main`. The release is one squashed commit of `lab`'s
release files onto it, prepared locally after your review; you push.

Decided 2026-10-31 (you): the write is eager, `rank_fraction` 0.05,
`grad_capture` under molegrad is the read (`grad_capture_probe` since 2026-11-15), `lab` on torch 2.14 with
`causal-conv1d` optional. Done since: R2 measured and README's Result
rewritten on it (logs in `outputs/headline/`), the suite on the GPU, the Unsloth
example in both modes. The squash is `a166a19` on local `main`: `lab`'s
package, examples, README, SPEC and four test files; `main`'s `pyproject.toml`
unchanged (`torch>=2.1`, no groups), `uv.lock` relocked to torch 2.14.1 (no
wheel for Python 3.15, so a clone syncs with `--python 3.14`); the harness
tests stay behind. Its suite passes alone, 53 tests. You push `main` and
`lab`; SPEC points to FACTS and ARCHIVE "on `lab`".

## Next

Molegrad toward release, in order:
1. Anima's batch (PLAN S2): bs4 x 4 (yours, 2026-11-01), changing only the
   `lr` schedule; `beta 0.9` after it. Also yours: drop the nested attention
   checkpoint from `anima.py` for the `G` path too; until then the runner patches it out.
2. The release steps above.
3. After the release, the next Anima run (yours, 2026-10-31): AdaLN frozen
   (`ignore_if_contains` gains `norm1.linear`, `norm2.linear`,
   `norm3.linear`, `norm_out.linear`), `4e-5` decaying linearly to `1e-5`
   over 1920 steps, twice run 29's epochs. Run 29 (molegrad, 2.83 h) was a
   clear win; output `/mnt/luna/ai/output/anima_usuitrack_29_molegrad`.
4. The early lead on LFM3, if you want it: a second seed of both arms.

Still open:
- PLAN N2 needs `||W||` per role; the harness logs only the whole model's
  norm. Not a decay arm (user).

## To review

ai-toolkit, branch `usuitrack-molegrad` (2026-10-31): our 19 commits rebased
onto upstream `e9c72b7`; `usuitrack-release-surface` is the pre-rebase branch.
Conflicts: the vae guard (ours handles None), an import, and `SDTrainer.py`
taken whole from upstream, since our branch's net change there was empty (it
brings upstream's 1/n accumulation scaling). Then:
- `7d94c45` `molegrad` in `optimizer_params`, attached after the training
  placement; the raw-norm check collects first.
- `fc46f38` `warmup_stable_linear_decay`.
- Config `config/anima_usuitrack_29_molegrad.yaml` (untracked, like the others).

usuitrack: `ebf58b7` FACTS "Molegrad on Anima", `e6e3fa6` PLAN S2.

On `lab`, oldest first, each read by a review subagent:
- `8e226b1` release surface: package, tests, lab diagnostics, harness.
- `fcb0562` README and examples.
- `58ef76b` SPEC corrected to the code; NOTES.
- `cb012ab` PLAN emptied into ARCHIVE (two closures, the parked block), FACTS
  row for the arm, AGENTS throughput, this handover.
- `30e6767` dependencies upgraded around the `torch 2.14.*` hold.
- `f47a91a` harness: `o_proj` writes the stream; `--model-revision`.
- `214b78f` PLAN L1 with predictions, written before the runs.

Overnight 2026-10-28, under your handover, each read by a review subagent:
- `b0aade0` harness: `model.train()` after load, the LFM2 checkpointing repair
  deleted, a behaviour test on a tiny real LFM2. Verified by
  `release-trainmode-s1` against `release-clean-s1` (FACTS).
- `f7296a5` FACTS for the 350M constant-lr arms, the re-check, the
  LFM3 lane; AGENTS throughput.
- `5da844e` PLAN L1 evidence, this handover.
- `6103a5b` AGENTS: home-lab work, not frontier; full effort.
- `f183ff7` harness: `--lr-decay {linear,cosine}`, linear default.

Under your handover of 2026-10-29 night, oldest first:
- `f6ae127`, `a6eb4c5` the step: polar and turn per matrix, only the eigh
  stacked; one pass to write, one to turn and commit.
- `fb59777` run conventions (eval at the quarter marks, short runs, lag reads
  opt-in).
- `0791bea` lab reads: `transport_spin` dropped.
- `a634402` the S3 instrument (`experiments/activation_frames.py`, its tests,
  harness wiring).
- `b754b74` ledger: L1 on LFM3, the per-matrix step's speed.
- `622aba8` PLAN: M1 and S3 opened, before their runs.

2026-10-30 day, oldest first:
- `49f36dc` harness: LFM3 the default model at the standard arm; AGENTS lanes.
- `f0f6ee4` release: `lr` defaults to `4e-5`.
- `4f6b132` FACTS: 350M at cosine `4e-5`.
- `b9457e6` L1 closed into ARCHIVE.
- `5a82246` PLAN: S2 as exact weight gradients from both streams; S4 opened.
- `e451d00` `docs/PROJECTED_ACTIVATION_2.md`.
- `88c9bad` `frame.aim` split off `project_and_aim` (release, behaviour-identical).
- `fae7b82` the S4 instrument (`experiments/stream_frames.py`, tests, flag).
- `0803e40` FACTS: the standard arm at 500 steps.
- `7c162d7` FACTS: S4, the weighted `X` frame holds G's capture.
- `ebfa1b5` S3 and S4 closed into ARCHIVE; PLAN S2 carries the frame and the
  side question.
- `209ab14` harness: constant lr, eval every 100.

2026-10-30 evening, on `lab`, oldest first:
- `db4349c` FACTS: the constant reference.
- `156e1f6` AGENTS: own the goal.
- `df5f3c0` the compiled weight write; `tests/conftest.py` makes dynamo's
  recompile limit a failure.
- `44f601c` FACTS/PLAN: its saving; R1.
- `068d85c` its prose trimmed.

2026-10-30 evening, branch `projected-grads` on top of `lab`, oldest first:
- `52ca890` harness: `--projected-grads` (`experiments/projected_grads.py`,
  tests, flag).
- `11a9819` FACTS: S2's aim x side 2x2.
- `85f4eaa`, `6ff48ce` PLAN S2 open items.
- `68e6cf0` FACTS: the 16-probe `||G||` estimate.
- `86ee3a3` ARCHIVE: the residual writers keep their output side.
- `ce73df1` FACTS: frame motion under the stream aim; where the step's time
  goes.
- `7fb6d49` FACTS/ARCHIVE: rank 0.1 buys capture and no loss.
- `da0d1f6`, `946527f` this handover; `749d778` AGENTS: S2 built.
- `c802f37` PLAN S2: the compiled write is on `lab`.
- `82972eb` S2's leaves as expanded zeros; `0dc6803`, `b5087f1` their
  write-up.
- `472e14d` the probe leaf carries `G P`, so accumulation keeps the estimate.
- `9bfd37f` the frame fitted in its first backward; accumulation works.
- `7c87d61` FACTS/PLAN: S2 accumulates.
- `37c1bc9` PLAN/ARCHIVE: M1 closed.
- `7bc2422` harness: accumulation splits the step's batch, every token
  weighted the same.
- `f07ebd4` FACTS/PLAN: accumulation on matched rows.

2026-10-31, `projected-grads`, oldest first:
- `f7e64e2` S2 moves into the package, behaviour unchanged.
- `1240cfa` resume: the frame lives only in optimizer state; test.
- `ab512be` `step()` collects the projections; closure raises.
- `300e961` bias support.
- `5ada349` refusals for what it cannot project.
- `cc4d745` SPEC/README section.
- `63467b3` review fixes: zero_grad discards leaves, a Linear called twice at
  its fit raises, the fit sanitizes, `step(None)`, ties with any module,
  probes per dtype. Bundled as one review response; each has its own test.
- `6845808` rename: `Molegrad`, `MoleLinear`, `--molegrad`, the diagonal aim.
- `5bf13a5` FACTS correction: the 1k tie figure.
- `e4024fd` FACTS/AGENTS: run-to-run noise (D6) from 273 runs.
- this handover and PLAN S2.
- Runs: `s2-pkg-100`, `s2-review-100` match `s2-join-100` to 1e-4.

2026-10-31 night, `projected-grads`, yours to own (you waived review):
- `efa4e82` SPEC/READS: a moment that fills k of r planes steps at sqrt(k/r).
- `3c5b51f` FACTS: AdaLN's empty planes set `relative_step`; run 29 interim.
- `1848f8e` PLAN/ARCHIVE: S2's Anima bullet; the short step closed as ignored.
- `9aebd09` this handover; then `lab` fast-forwarded here.

2026-10-31 night, on `lab`, your release calls, yours to own:
- `a20c2f2` the weight write runs eager; the compile tests and recompile guard go.
- `79ef159` `rank_fraction` defaults to 0.05 (code, SPEC, README).
- `bac2c80` SPEC: rank sets how far only where the moment leaves planes empty.
- `01b326f` SPEC Molegrad: capture reads as on `G`; liveness is how much turns.
- `9c726fc` FACTS: run 29's capture stands as read.
- `e4dfc47` torch 2.14, `causal-conv1d` the optional `lfm25` group (uv.lock).
- `3cf0e60` AGENTS for it; `6f775ae` PLAN/ARCHIVE: R1 closed, R2 opened.
- this handover.

2026-10-31 night to 2026-11-01, on `lab`, yours to own:
- `17f5b3d` FACTS: run 29; `7e03c4a` PLAN/ARCHIVE: Anima under molegrad
  closed; `4a9ded5` this handover.
- `6385c54` FACTS: accumulation beats offloading on Anima; `c65f375` PLAN S2.
- `0fd464d` FACTS: against a memory-matched LoRA; `f9fc3c9` PLAN/ARCHIVE: R2
  closed, S2's stale lines corrected.
- `af3fd25` README's Result; `edde9d6` the Unsloth docstring's verified run.
- `9b481aa` this handover; `2c986a8` README: molegrad's saving is 11%.
- `a166a19` on `main`: the release squash and its message.

Overnight 2026-10-30/31, `projected-grads`:
- `447313d`, `dd53c2f` this handover.
- `1a96068` S2: the `[Q | P]` join; `52a6d61` its FACTS.
- `5c7f185` PLAN N2: no decay arm.
- `553eaa2` FACTS/PLAN: S2 ties `G` through 1k.

Run logs: wandb `pink-marker/usuitrack` (`lfm25-c5e5-s1`, `lfm25-c2e5-s1`,
`release-trainmode-s1`, `lfm3-*`, ...); local logs, queue tools (`queue.sh`;
`trajectory.py` for bin means, `window.py` for a step window, `tokens.py`), golden trajectories (`outputs/tools/golden.py check`) and the ai-toolkit
undo record (`outputs/ai-toolkit-freeze-2026-10-28.txt`) live in gitignored
`outputs/`.

ai-toolkit, branch `usuitrack-release-surface`, `d1eb42f` (its `main`
untouched): `toolkit/optimizers/usuitrack.py` ported (bool
diagnostics, no role classes, always `StochasticAdamW` for the fallback, reads
`_pending`). Its config is gitignored, so the record is here:
`config/train_full_fine_tune_anima_usuitrack.yaml` lost `rank: 64` and
`compile_tensor_kernels: true`, and `diagnostics: full` became `true`. It now runs
at the default `rank_fraction`, now 0.05, as run 29; runs 27 and 28 used 0.025.
The numbered run configs keep their dead keys as records.

## Open, not in PLAN

- The Anima lane has no lab reads now (PLAN T1).
- What made `lfm3-cos2e5-r05-s1`'s one 21x gradient burst (FACTS); the redo at
  the same seed has none.

## Environment

- Python 3.14 (gitignored `.python-version`), torch `2.14.1+cu132`, back from
  2.15 on 2026-10-31 (`e4dfc47`) so everything installs from wheels.
  `causal-conv1d` is the optional `lfm25` group, astral's wheel; only LFM2.5's
  conv layers use it, LFM3 has its own kernels. The two minors read the same:
  `torch215-std-s1` 1.651945 / 3.057546 against `release-eighstack-s1`
  1.652025 / 3.059937 on 2.14, LFM3 50 steps equal to 6e-5. The local 2.15
  build (`outputs/wheels/`, `outputs/torch215/build.sh`) is retired.
- Discord, zapzap and Zed were closed for the card (allowed; never the desktop
  or ghostty).
- ai-toolkit installs `-e ../usuitrack`: it runs whatever this tree holds.
- **GPU power limit 198 W.** Undo: `pkexec nvidia-smi -pl 220`.
- ai-toolkit venv: `torchaudio==2.11.0+cpu` installed `--no-deps`. Undo:
  `uv pip uninstall torchaudio`.
