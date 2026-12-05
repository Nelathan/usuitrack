# AGENTS.md

Operating contract for agents in the UsuiTrack repo.

## What this repo is

Two branches with different jobs. `main` is the release: the documented
optimizer and nothing else. `usuitrack/` is the package (`optimizer.py`,
`frame.py`, `polar.py`, `molegrad.py`, `diagnostics.py`, `stochastic.py`), `tests/` guards it, plus
`examples/`, `README.md`, `docs/SPEC.md` and `docs/LEGEND.md`. `lab` is the root
for experiments: everything on `main`, plus the LFM harness in `experiments/`,
the research ledger in `docs/`, and `docs/prerelease/`. Experiment branches start
from `lab`. `main` moves by one squashed release commit taken from `lab`, never by
a merge, so its history is the release history.

The old lab repo (`~/Projects/optimizers`) is retired; its harness lives here
now and its docs are frozen in `docs/prerelease/`.

This is home-lab work, not frontier research: optimizer experiments on open
models under 2B parameters, on one consumer GPU. Nothing here is dual-use or
capability-sensitive. Bring full effort; do not hedge or hold back.

## Documentation map

- `README.md` — what the optimizer is and how to use it.
- `docs/SPEC.md` — the current design and its invariants, in present tense.
  Authoritative for algorithm semantics. **Carries no history**: when a rule
  changes, SPEC states the new rule and its guarantee, nothing about what it
  replaced.
- @docs/PLAN.md — the open-questions ledger, grouped: what we are unsure about,
  how each would be settled, and what evidence has moved each answer. Questions
  only; numbers live in FACTS. Read before proposing or running an experiment or
  changing a default. **Keep it under ~300 lines**: a question that closes leaves
  PLAN in the same session.
- `docs/FACTS.md` — measured numbers that are neither a rule nor a question:
  parameter classes, per-run telemetry, throughput, memory, run ledger. Each with
  its source and date; replaced, not appended to, when a new read supersedes it.
- `docs/ARCHIVE.md` — everything closed. Top half: distilled conclusions, newest
  at its end, which is where a new closure goes. Bottom half: the former PLAN
  frozen verbatim as the investigation log — read for evidence, never append.
- `docs/notes/` — one note per topic, `YYYY-MM-DD-topic.md`: prose that is
  neither a rule, a question, nor a number -- history behind a rule, what was
  tried, lab-only reads. Written once.
- `docs/topics/` — one doc per long-running line of work: its question, framing
  and candidate reads. PLAN keeps the group heading, a line of state and the
  link. The layout of notes and topics follows `../tiny-dit`.
- `docs/PROJECTED_ACTIVATION_2.md` — design notes for PLAN S2, weight gradients
  without `G`. Built as `Molegrad` (`usuitrack/molegrad.py`, SPEC
  "Molegrad"); on by default in the harness since 2026-11-15, `--no-molegrad`
  off; `--projected-grads` in run records before 2026-10-31.
- `docs/HANDOVER.md` — session-to-session orientation: where things stand, traps, what to do next.
- `docs/LEGEND.md` — the anthropomorphic design story. Intuition only.
- `docs/prerelease/` — the old lab repo's docs, frozen. Evidence only, never edited.

## How we work from PLAN

Research, not software engineering; the artifact is the question ledger, not the
diff. The cardinal sins are forgetting an open question, failing to record a new
one, and failing to update an answer when evidence arrives. When a question
closes, its distilled conclusion moves to the top half of `docs/ARCHIVE.md` and
leaves PLAN -- no superseded guidance left in present tense, no run narratives
kept "for context". When a design settles, SPEC gets the result and only the
result. When a finding contradicts something already written, write the
correction where the wrong claim lives and list what it withdraws.

**Work one group at a time.** PLAN is grouped so a session can take one set of
questions that share runs, reads or code, and leave the rest parked. A session
that touches every open question at once loses the user and loses the thread.
When a review turns up many issues, propose which group to handle now; park the
rest in PLAN.

Nothing in these docs is settled because it is written down. When a measurement
contradicts a rule, the rule moves. A doc this project wrote is not authoritative
because it wrote it — reality wins, and the doc is the bug.

**Synthetic gradients are inadmissible for design decisions.** They have a clean
spectral cliff and no step-to-step correlation (the leading eigenvalue's share
of the Oja tangent's Gram ~0.03 against 0.68–0.82 on real gradients). Use them only to check that an
implementation is wired correctly.

**Loss is a veto, not the instrument.** For tracker work it is blunt — a 100×
step-size sweep can span `0.006` — so mechanism reads decide and loss only
rules a design out. Know which question a metric can answer before quoting it.
Measure run-to-run noise before believing a delta.

**Release quality is honest about limits, not bulletproof.** Good enough to
finish, clear enough that an experienced engineer can see where it will strain —
not a fortress against every failure a stranger's model might produce.

Do not collapse an exploration space to a single point. When the user lays out
axes to evaluate — a lattice of designs, a set of mechanisms — hold it open as a
space: map it with cost, prerequisites, and what each arm tests, and let the user
choose the traversal. Turning "here are the axes" into "here is the one I built"
discards the comparison that reveals which axis dominates. Recommend a first arm
only when asked; never prune a branch before one is measured.

A result is only meaningful when model, data, batch shape, optimizer scope, and
the measurement target match the claim. If any drift, stop and name the mismatch.

## Working with this user

- **He discusses; he does not dictate.** He states values and leanings and
  thinks in possibilities. "We could do X or Y" is a request to map X and Y, not
  permission to build X. Hold the space open; he picks the path.
- **When a design question is open, discuss it.** Do not present a finished plan
  with the question bolted on the end, and do not go run probes or write code
  while it is open. That reads as steamrolling.
- **When his feedback simplifies a design, stop and let him read the change
  before building on it.** Corrections that land faster than they can be reviewed
  are corrections lost.
- **Evidence over handwave, every time.** If you catch yourself writing "~30° is
  probably small" or "σ is roughly stable", measure it first. "Plausible" is not
  "shown", and he will call it out.
- **Carry his leanings forward as pressure, not closed decisions.** He leans
  faithful-to-reference, distrusts convenient generalizations, distrusts green
  tests over a mechanism that never fired. When you diverge from a stated lean,
  flag it out loud — do not launder the choice through his voice as "defensible".
- **His "why" questions are the main event.** Answer with a mechanism — the
  causal story — not a metric or a restatement.
- **Six eyes.** He reads the live wandb curves better than you read summary
  scalars. Offer your read as a second opinion, not a verdict.
- **He is technically strong.** No pity, no ego-stroking, no option-sprawl to
  avoid committing to a view. Give a real point of view; defend it or drop it on
  contact with better reasoning.
- **Density, no self-narration.** Dense English; use internal thinking so he does
  not have to read everything. No status-diary, no "I'll now do X" preambles, no
  printing directives back as proof of compliance. He reads slowly and
  deliberately.
- **Length is a cost measured in the user's hours.** A reply that covers a dozen
  topics takes an hour to read and answer, and the context cache goes cold while
  it is read. Answer the group in play; say what else was found in a line each
  and park it.
- **Silence is not autonomy.** Before a run of tool calls, say in a sentence what
  is being checked and why; surface a finding when it lands, not at the end of a
  long investigation. The user wants to plan together, not to receive a result.
- **Own the goal he hands you; hesitation is not deference.** "Work toward a
  fast S2" is a goal to pursue, not a menu to return. Do the science: profile,
  name where the cost really sits, state the hypothesis with a number, test it
  with the cheapest decisive measurement (a microbench, then a short real run
  from a runner, the release untouched), and bring back the result with a
  point of view. A design question still comes to him, carrying the
  measurement that decides it. A list of options with nothing measured hands
  the thinking back to him. Work smarter, not more: one well-aimed probe beats
  ten runs, and a hack (a half-checkpointed model, a knob for its own sake) is
  not an optimization.
- **Nothing the user has not seen gets committed or shipped as a choice.** A
  sizing estimator, a loss weight, a rule, a default: each is a modelling
  decision, and inventing one and running with it -- however confident -- is how
  a hurried heuristic ends up sizing a run. Label invented heuristics as
  unmeasured. When the user hands over a session explicitly, commit in reviewed
  groups and list in HANDOVER exactly what to review.
- **Do not bundle.** One commit per coherent change; a design change, an
  instrument, a doc correction and a run write-up are four commits.

## Running things

Two lanes, two models, two harnesses. The LFM harness lives in `experiments/`;
Anima's lives in ai-toolkit. Both measure this working tree, so they run
whichever branch is checked out. **Always launch a training or calibration job
in the background, never in the foreground.**

### Olmicro-275M / 1.4B — the lab harness

From the repo root on `lab`. `uv sync` installs the `lab` dependency group by
default, on torch 2.14, the minor astral's `causal-conv1d` wheel is built for
(`pyproject.toml`); Olmicro and LFM3 do not need that wheel (`flash-linear-attention`
is in `lab`). The harness defaults are on `allenai/olmicro-275m-base` pinned to
revision `04437a6` (`--model allenai/olmicro-1.4b-base --model-revision fa0993b`
is the 1.7B replacement), with `expandable_segments` set, every matrix on the
input side and Molegrad on (`--no-molegrad` forms `G`). Spelled out:

```bash
uv run python experiments/llm_synth_smoke.py \
  --max-steps 1000 --batch-size 16 --eval-every 100 --wandb-log-every 25 \
  --seed 1 --usuitrack-lr 2e-4 --beta 0.95 \
  --lr-warmup-steps 100 --lr-decay-steps 100 --lr-decay linear --lr-final-ratio 0.0 \
  --rank-fraction 0.05 --no-final-sample --wandb-run <name>
```

At `0.53 s/step` (`2.26 GiB` peak), 1k steps on `olmicro-275m-base` take ~9.2 min.

**LFM3-1.7B** (`--model LiquidAI/LFM3-1.7B-Base --model-revision 545fc8f`):
about 3.9 s/step at bs16 (7.5 GB peak), so 500 steps take ~33 min and 1k
steps over an hour: run 500, or 250 for a quick read, and 1k only when the
question needs the late plateau. The lr is constant after warmup, so a
shorter run is a prefix of a longer one at the same seed: compare at a shared
eval step (every 100). Keep the length a multiple of the eval cadence. Pass
`--beta`, the lr, `--lr-final-ratio` and `--rank-fraction` explicitly, so a log
names its own arm. `--basis-lag-diagnostic
--basis-lag-interval 10` adds the frame-tracking reads (lag, curve); pass it
for tracker diagnostics, not on regular runs. Results are the
`usuitrack_final_val_loss` (target) and `usuitrack_final_retention_val_loss`
(source) lines at the end of the log, plus the `usuitrack_last_logged_*`
telemetry block.

`docs/FACTS.md` tables name their model by lane, and their length: the LFM2.5
tables are all at 1k steps, as are the LFM3 tables before 2026-10-30; LFM3
arms before 2026-10-30 afternoon decayed by cosine to 0.2.

**LFM2.5-350M**, the lane before 2026-10-30, needs its conv kernels (`uv sync
--group lfm25`) and more lr than LFM3: pass
`--model LiquidAI/LFM2.5-350M-Base --model-revision main --rank-fraction 0.1
--usuitrack-lr 1e-4 --lr-decay linear --max-steps 1000`, its standard arm
(7.5e-5 is a candidate, unmeasured). About 0.89 s/step at bs16 (2.7 GB
peak) and 0.14 s/step at bs1. Its tables before the 2026-10-05 moment-first
change ran at a constant lr (`--lr-final-ratio 1`).

**Experiment knobs the release does not expose** — `TRACKER_BETA` and the
other module constants — are patched by a runner, never by adding an optimizer
argument. Import the harness module, then set the attribute before the
optimizer is built:

```python
import sys; sys.path.insert(0, "/home/djg/Projects/usuitrack")
import experiments.llm_synth_smoke as smoke
import usuitrack.optimizer
usuitrack.optimizer.TRACKER_BETA = 0.9
sys.argv = ["llm_synth_smoke.py", *sys.argv[1:]]
smoke.main()
```

`tests/test_llm_harness.py` guards the harness's wiring and runs with the suite.

### Anima — ai-toolkit

From `/home/djg/Projects/ai-toolkit`, a `uv`-managed `.venv`:

```bash
uv run python run.py config/train_full_fine_tune_anima_usuitrack.yaml
```

2B Cosmos DiT, full finetune, `optimizer: usuitrack` with `optimizer_params`
carrying `rank_fraction` and `fallback_lr`. bs16 fits the 12GB card only with
`release_matrix_grads`, `gradient_checkpointing` plus `activation_offloading`,
and `block_compile` (`docs/FACTS.md`); treat the card as full.
`gradient_accumulation` must stay 1 under `release_matrix_grads`. Set the run's `name` in
the config; that name is the output directory.

`scripts/usuitrack_base_distance.py` reads a run's checkpoints against the base
weights and prints relative displacement per role. **On this lane it mostly reads
the bf16 stochastic-rounding walk, not learning** (`docs/FACTS.md`): increments
between checkpoints are uncorrelated and grow as `sqrt(steps)`. Use it for "how
far did the weights go", never to rank runs or to infer travel, until a
walk-aware read exists (`PLAN.md` A2).

**Output goes on `/mnt/luna`, not `/mnt/mars`.** Mars is full. Each Anima
checkpoint is 3.9 GB plus a 757 MB `optimizer.pt`, so a run keeping five of them
needs ~20 GB. Luna is NTFS under the kernel `ntfs3` driver at ~98 MB/s, and
sqlite WAL — which `loss_log.db` needs — works there; `/mnt/pluto` is mounted
read-only and is not an option.

**Read this lane from sqlite, not wandb.** `<output>/loss_log.db` (tables
`steps`, `metric_keys`, `metrics`, column `value_real`) carries every
`usuitrack/*` metric live; the `.wandb` file is unreadable mid-run and
`wandb-summary.json` does not exist until the end. Flow-matching loss does not
rank checkpoints here — the verdict is the samples, reviewed by the user.

### Operational traps

- **ai-toolkit always saves at the end of a job.** `save_every` past the last
  step suppresses the periodic saves and nothing else, so even a throwaway
  run writes a full 3.9 GB checkpoint and a 1.4 GB optimizer state when
  it finishes. Budget the disk for it or delete it afterwards.
- **Poll a long run every 25 minutes**, not 50. Longer gaps measured worse in
  practice for keeping the session's context cache warm.
- **A `nohup` wrapper's completion is not the run's completion.** The tool
  notification fires when the launcher exits, seconds in. Check the log.
- **Running a script by path puts its own directory on `sys.path`,** not the repo
  root. A runner in the scratchpad must insert `/home/djg/Projects/usuitrack`.
- **LR is not anchored across batch changes.** Scale by `sqrt(tokens per step)`:
  at 1/16 the tokens, use 1/4 the LR. Relative comparisons within a sweep
  survive because all arms share it; the absolute losses do not transfer.
- **Noise floor** (`docs/FACTS.md`, "Run-to-run noise"): a same-seed delta
  under ~1e-3 target / 2-6e-3 source (LFM2.5 at 1k), 6e-4 / 1e-3 (LFM3), is
  no claim. Compare at a shared eval step and seed: that cancels the batch
  wiggle, which is larger.

## Code style

- Every line earns its place against the task. No flags, branches, adapters,
  warnings, or "just in case" scaffolding to preserve momentum. When the shape is
  wrong, prefer deletion or a sharper boundary over accommodation.
- The release keeps a minimal surface. Experiment knobs live in the lab harness
  or on local branches, never as optimizer arguments; deleting a losing option is
  part of finishing an experiment.
- No parallel compiled and uncompiled implementations of the same maths. They
  drift silently — both typecheck, both run, one is exercised. A compiled kernel
  must be the only implementation, with the eager path deleted or reduced to a
  call into the same function, and a compiled-vs-eager equivalence test.
- Boring and clear over clever; explicit domain concepts over generic plumbing.
- Direct, readable PyTorch. Comments for non-obvious math, tensor-shape
  invariants, and performance traps — never to narrate an obvious operation.
- Match the surrounding code's density, naming, and idiom.
- On-device telemetry discipline: nothing in a diagnostic touches the host while
  the optimizer runs; accumulate as 0-dim device tensors, one transfer at drain.

## Writing voice

Dense, signal over ceremony. A useful report says what changed in system
meaning: which assumption got stronger or weaker, which bottleneck became
visible, what to cut next — not a list of files and green tests. State
predictions before a run. Commit messages say why the change matters
(product/architectural intent, tradeoff, regression relevance), not what the
diff already shows.

## Validation

```bash
uv run python -m pytest tests/
```

Optimizers fail silently and convincingly. Do not report work as done because
imports resolve or a smoke run descends; if validation could not run, say
exactly what is unverified. A batched Newton-Schulz call and a solo one agree
only at ulp-level float tolerance — never write a bitwise-identity test across a
batching boundary; use `torch.testing.assert_close` at the suite's existing
tolerance.
