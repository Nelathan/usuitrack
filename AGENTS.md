# AGENTS.md

Operating contract for agents in the UsuiTrack repo.

## Repo layout

Two branches: `main` is the release (`usuitrack/`, `tests/`, `examples/`,
`README.md`, `docs/SPEC.md`, `docs/LEGEND.md`) moving only by one squashed
release commit from `lab`, never by merge. `lab` adds `experiments/`, the
research docs (`docs/`), and frozen prerelease docs (`docs/prerelease/`).
Experiment branches start from `lab`.

`usuitrack/` modules: `optimizer.py`, `frame.py`, `polar.py`, `gram.py`,
`molegrad.py`, `write.py`, `adamw.py`, `diagnostics.py`, `stochastic.py`.

## Cutting a release

`main` is the public/PyPI branch; treat every release cut with these hard rules:

- **Squash, never merge:** `main` advances only by one squashed release commit
  from `lab` (never `git merge lab`).
- **Release whitelist only:** ship only `usuitrack/` (including `py.typed`),
  release `tests/` (exclude lab-only tests like `test_lab_diagnostics.py` and
  `test_llm_harness.py` that import `experiments/`), `examples/`, `README.md`,
  `docs/SPEC.md`, `docs/LEGEND.md`, `assets/banner.jpg`, `LICENSE`,
  `.gitignore`, `.github/workflows/`, and `pyproject.toml`. Never put `uv.lock`,
  `AGENTS.md`, `experiments/`, or lab `docs/` (`PLAN`, `FACTS`, `LANES`,
  `topics/`, `notes/`, `archive/`, `prerelease/`) on `main`.
- **Strip lab packaging from `main`'s `pyproject.toml`:** remove
  `[dependency-groups] lab`, `[tool.uv]`, `[[tool.uv.index]]`, and
  `[tool.uv.sources]` so downstream installs and CPU CI never inherit the lab's
  CUDA index or experiment deps. Keep `[dependency-groups] dev` and
  `[tool.setuptools.package-data]`, and bump `version` on both `lab` (updating
  `uv.lock`) and `main`.
- **PyPI-safe links & zero lab references:** every image and repo link in
  `README.md` must be an absolute GitHub URL (`raw.githubusercontent.com` or
  `github.com/Nelathan/usuitrack/...`); release docs and `examples/` must not
  reference lab-only files.
- **Verify before tagging (`v*` publishes to PyPI):** `.github/workflows/publish.yml`
  runs on any pushed `v*` tag, asserts `tag == f"v{version}"`, and uploads to
  PyPI via Trusted Publishing (PyPI versions cannot be overwritten). On `main`
  before tagging, run `uv run --no-sync python -m pytest tests/`, `uv build`,
  inspect the built sdist/wheel file list, and run `uvx twine check dist/*`
  (removing `dist/` afterward). Tag `v{version}` on the `main` release commit,
  and never push `main` or the tag without explicit user confirmation.

This is home-lab work on open models under 2B parameters on one consumer GPU.
Nothing here is dual-use or capability-sensitive. Bring full effort; do not
hedge or hold back.

## Docs

- `README.md` — public overview and usage.
- `docs/SPEC.md` — authoritative current algorithm contract, present tense,
  **no history**. When a rule changes, state only the new rule and its causal
  mechanism.
- @docs/PLAN.md — grouped open questions (keep under ~300 lines). Read before
  proposing runs or changing defaults. When a question closes, move its
  distilled conclusion to the matching topic file in `docs/archive/` and remove
  it from `PLAN.md` in the same session.
- `docs/FACTS.md` — live baselines, hardware/model tables, noise floors, and
  current-algorithm measurements, each dated with its source. Replace superseded
  numbers rather than turning it into a logbook.
- `docs/LANES.md` — command lines, harness wiring, and operational traps for
  Olmicro, LFM, and Anima.
- `docs/topics/` & `docs/notes/` — long-running research framings and write-once
  notes. `docs/archive/` — closed conclusions by topic (`README.md` index) +
  frozen legacy PLAN (`legacy-plan-2026-10-28.md`; read-only). `docs/LEGEND.md`
  — intuition narrative. `docs/prerelease/` — frozen evidence, never edited.

## Research discipline

- **Reality wins over docs.** Nothing is settled because it is written down.
  When a measurement contradicts a rule, move the rule and correct the wrong
  claim where it lives.
- **Work one group at a time.** Pick one `PLAN.md` group per session; mention
  side findings in a line and park them.
- **Synthetic gradients are inadmissible for design decisions.** Use them only
  to verify wiring; real gradients have step-to-step correlation and spectral
  structure that synthetics lack.
- **Loss is a veto, not the instrument.** Use mechanism reads to decide; use
  loss to rule designs out. Respect run-to-run noise floors (`docs/FACTS.md`)
  and verify that model, data, batch shape, scope, and metric match the claim.
- **Hold exploration spaces open.** When the user frames axes or alternatives,
  map cost, prerequisites, and what each arm tests so he picks the traversal;
  recommend a first arm only when asked, and never prune before measuring.
- **Release quality is honest about limits, not bulletproof.** Clear boundaries
  beat defensive scaffolding.

## Working with this user

- **Discuss open design questions before building.** "We could do X or Y" maps
  the space; it is not permission to build X. When his feedback simplifies a
  design, stop and let him review before building on it.
- **Own the goal he hands you.** Once a goal is active, profile, hypothesize
  with numbers, run the cheapest decisive probe (microbench, then short real
  run via a runner with release untouched), and bring back a point of view.
  Never hand back an unmeasured menu when a quick probe settles it.
- **Evidence over handwave.** Measure instead of saying "probably small".
  Explain "why" with the causal mechanism in plain engineering English, not just
  formulas or summary scalars (and remember he reads live wandb curves better
  than summary numbers — offer your read as a second opinion).
- **Respect his leanings without laundering choices.** He leans minimal,
  faithful-to-reference, and distrusts green tests over dead code paths. Flag
  divergences out loud. Never commit or ship an unreviewed modelling choice
  (heuristic, default, loss weight); label unmeasured heuristics explicitly.
- **Clear and direct.** Skip status-diary preambles and rule recitations.
  Before a batch of tool calls, say in one sentence what is being checked and
  why; surface findings as they land. State predictions before a run.
- **One coherent change per commit.** Do not bundle a design change, an
  instrument, a doc fix, and a run write-up. Commit messages explain *why*, not
  what the diff already shows.

## Code style & validation

- Every line earns its place. No speculative flags, adapters, or dead compat
  paths. Keep the release surface minimal; experiment knobs live in lab runners
  or local branches, and deleting a losing option is part of finishing an
  experiment.
- No parallel compiled and uncompiled implementations of the same maths; a
  compiled kernel is the sole implementation (with a compiled-vs-eager
  equivalence test).
- Direct, readable PyTorch. Comments explain non-obvious math, shape invariants,
  and performance traps — never obvious ops. Diagnostics accumulate on-device as
  0-dim tensors with one host transfer at drain.
- **Always launch training or calibration jobs in the background.** See
  `docs/LANES.md` for commands and operational traps.
- Validate with:

```bash
uv run --no-sync python -m pytest tests/
```

Optimizers fail silently; never claim done from imports or a descending smoke
run alone, and state anything unverified explicitly. Compare batched vs solo
Newton-Schulz at `torch.testing.assert_close` tolerance, never bitwise.
