# Open design questions

What we are unsure about, how each would be settled, and the evidence that has
moved each answer. `SPEC.md` says what the optimizer does; `FACTS.md` holds the
numbers; `ARCHIVE.md` holds everything closed. See `AGENTS.md` for how this file
is worked.

Questions are grouped so a session can take **one group** and leave the rest
alone. Inside a group the items share runs, reads, or code. Nothing here has a
run yet; each "how to settle" is a proposal, not an agreed arm.

---

## Group N. Weight norm

### N1. Can the step force an ideal weight norm?

The step is relative to `||W||` (SPEC step 8), so a zero matrix would never move (a trust group refuses one)
and a small-norm init moves slowly in absolute terms, however much its gradient
says. Fine-tuning starts from trained norms; pretraining inits are non-zero but
far from the final norm. The user's question: since the design favours geometry,
can it target a norm rather than inherit one -- size the step against an ideal
`||W||` for the shape, or move the norm toward it explicitly? Open: what "ideal"
means (an init-scale rule, a measured trained-model norm per role), and whether
that is the optimizer's job at all. How to settle: a small model trained from
scratch, where the init is a free variable.
State: a group's `step_rule="fixed"` moves a zero matrix, and `norm_bounds`
clamps the norm into absolute bounds the caller states per group (SPEC step 8), so
a target norm is a bound; nanodit pretrains under a ceiling. Open still: the fixed
rule's lr against the trust rule's, and which norm per role to state.

### N2. Rising weight norms, and weight decay

Weight norms rise over runs; the whole model's norm rises linearly and only
+0.01% over 1k LFM3 steps (FACTS, "S2 ties `G` through 1k steps"), which says
nothing per role. A step at a fixed
fraction of `||W||` compounds when it correlates with `W`, so the rise may be
N1's issue seen from the other end. Weight decay is not the remedy for a
Muon-type step (user, 2026-10-30), though `weight_decay` is in the release. How
to settle: `||W||` per role over a standard LFM arm first (cheap, a lab read).

### N3. A per-matrix angular rate, as a generalization of the trust step

Under the trust rule every matrix turns by about `lr` per step, whatever its
shape or radius. The generalization: an angle `lr * f(shape, ||W||)` per
matrix, giving more movement to the matrices that carry a large step well. The
`fixed` rule is one such `f`, `sqrt(max(1, m/n) r) / ||W||`, picked by shape
rather than by what a matrix tolerates. *Hypothesis:* a principled `f` exists
(from dimensions and the radius a norm bound holds). An optional feature, not a
default; nothing is planned until an `f` with a reason behind it is written down.

---

## Group R. The first frame and `range_finder`

### R1. Retire `range_finder` in favor of `random` init everywhere?

Under the persistence aim `G_t^T M_{t-1}`, `frame_init="random"` beat `range_finder`
on `elsa` pretraining (`.0173` vs `.0175`) and tied it within noise on `olmicro-275m`
finetuning (`9gd2z9v7`: `2.2239` target, `2.1884` p50, `3.1967` source vs `retract1`
`2.2235 / 2.1963 / 3.1920`; ahead by `-0.0039` at step 200; FACTS "Post-persistence
component audit"). Retiring `range_finder` removes ~60 lines of autograd fit-hook
machinery from `molegrad.py` and the one step where Molegrad still forms full `G`.
Pending user decision (and an Anima/zero-warmup check if desired).

---

## Group S. Subspace gradients

### S1. Accumulation under `release_matrix_grads`

Release frees each gradient in its hook, so it currently takes one backward per step.
Because both `Z = G_o Q` and the persistence aim `A = G_o^T M_{t-1}` are now **linear
in `G`** (the old quadratic `G^T G Q` aim is gone), micro-batch accumulation under
`release_matrix_grads` is mathematically exact by simply summing `Z` and `A` into
`_pending` (as `Molegrad` already does). Open: whether to wire that sum into `_prepare`
for non-Linear users on the `G` path.

### S2. Weight gradients without `G` (molegrad)

Built as `Molegrad` in the package (SPEC, "Molegrad") and the harness default:
exact `Z` and exact persistence aim `G_o^T M_{t-1}` from `X`, `delta`, and held `M`
(matching the `G` path across steps and micro-batch accumulation; probes skipped when
`diagnostics=False` for `+9–13%` faster linear backward). Open:

- Anima's batch under molegrad. Accumulation without offloading beats
  offloading: bs8 x 2 is 8% faster, bs4 x 4 3.5% faster at 2.1 GiB less peak
  (FACTS, "Accumulation beats offloading on Anima"). Open: whether bs4 x 4's
  headroom buys a larger batch, and whether the nesting goes from `anima.py`
  for the `G` path too.
- **Tracked 3D stacks (e.g. MoE experts `[E, out, in]`) under Molegrad:** `UsuiTrack`
  accepts contiguous 3D `[k, m, n]` stacks, and `Molegrad` leaves full-space
  3D stacks (e.g. grouped convs) on autograd while refusing tracked 3D stacks.
  Large MoE expert stacks are where skipping `G` saves the most wall-time; open:
  a clean forward/backward interface (`StackedLinear` or batched/grouped matmul
  hook) so `Molegrad` can project tracked 3D stacks too.

---

## Group X. Subspace evolution

Can the frame's rank evolve faster, and is energy the right thing for it to
follow? Question, gates, the paper behind it and the candidate reads:
`docs/topics/subspace-evolution.md`. State (2026-12-06): **X1, X2, and X3
closed** (`ARCHIVE.md`, "persistence aim `G_t^T M_{t-1}` and Grassmann geodesic
replace the energy aim and twin"; shipped in `a80593d`). `G_t^T M_{t-1}`
cancels `Cov(G)` variance bias, repels overshooting walls, drops `Y`/`S`
buffers (`-29.4%` matrix state on `olmicro-275m`), makes Molegrad exact
(`X^T (delta M_{t-1})`) and linear in `G`, beats `twin` on both `elsa` 12L and
`olmicro-275m-base`, and unlocks 2x LR headroom (`2.2273` 2-seed mean at `4e-4`
vs `twin` `2.2407`).

- X4. Does aggregate-then-polar (now with persistence-aimed frame tracking) reach
  the attention lock-in wall? Needs pretraining on tiny-dit.
- X5. Narrow matrices and empty planes (user, 2026-11-16). Full space now sits
  at half of `s` (`FULL_SHARE = 2`; ARCHIVE, "the full space at half"). Open:
  which module gets how much step (user). A moment filling `k` of `s` planes
  steps at `sqrt(k/s)` of `lr` (FACTS, "`relative_step` under `lr` on Anima is
  AdaLN's empty planes"); a matrix that cannot fill its space has a low-rank
  gradient and should step less (user). The read: per-module realized step and
  polar norm on nanodit, which modules fall short of norm 1, with `ada`
  (4608x768) full against tracked. Parked candidate: the unit sized by the
  polar's own norm in place of `1/sqrt(r)`; it changes only matrices with empty
  planes (AdaLN about 1.5x), and AdaLN's shrink is wanted (user: its gradient
  is per image, not per token).

---

## Group V. A fast step for small, deep models

The step is launch-bound on small, deep models. Decisions, chapters, baselines and open nuance:
`docs/topics/fast-step.md`. State (2026-11-16): chapters 1-3 are in (the defaults; `||Z||` once; blocks,
FACTS "Blocks take nanodit's `step()` from 140 to about 62 ms") and 6 (the CUDA write); chapter 5's graph
is dropped; chapter 4, the write in the last backward, is next, its seam shaped around tiny-dit's loop.

- V1. Clip instead of normalize `Z`? Measured under persistence aim (2026-12-06, FACTS
  "Post-persistence component audit"): `z_raw` slightly trailed `Z / ||Z||_F` on `elsa`
  after step 200 (`.0180` vs `.0177`) and on `olmicro-275m` tied target (`2.2231` vs `2.2235`)
  at `+0.010` worse source (`3.2020` vs `3.1920`) with no burst protection; `z_softclip`
  also trailed (`.0182`) and adds state. Ready to close in favor of `Z / ||Z||_F`.
- **V2. Rank/full-space/kernel-cap rules (`RANK_CAP`, `FULL_SHARE`, `KERNEL_RANK`):**
  End-to-end `UsuiTrack.step()` benchmarked across `olmicro-275m`, `olmicro-1.4b`, and `nanodit-d768x24`
  (FACTS, "V2 end-to-end `UsuiTrack.step()` benchmark"). Settled: `FULL_SHARE = 2` (full at `r >= s/2`,
  2.2x faster and 1.76x less state than `4` on `olmicro-275m c=0.10`), and `KERNEL_RANK = 96` (current
  single-CTA `gram.py` loses from `r = 128` up). Open: a multi-CTA kernel for `r >= 128` if rank grows,
  a per-group full-rank override (e.g. for `ada`), and whether `RANK_CAP = 256` stays or is removed.

---

## Group T. Side

### T1. Anima: its side table against the input side everywhere

ai-toolkit carries a hardcoded side table (residual-facing, plus cross-attention
K/V). The release's `right` everywhere may do as well, with one or two exceptions.
Settling it needs the per-role reads the release no longer has: open is how the
ai-toolkit lane gets `LabDiagnostics`, which lives in this repo's `experiments/`.

---

## Parked at release

Moved whole to `ARCHIVE.md`, "PARKED at release"; reopen by moving the text
back.

- A1. Does the bf16 stochastic-rounding walk harm the model?
- A2. A walk-aware displacement read.
- D1. The matrix lr's peak and decay shape on each lane.
- D6. LFM run-to-run spread: three seeds of the default arm.
- E4. An arrival sensor for the constant turn.
- E7. Anima's `rank_fraction`.
- E9. Which roles move, and should step or rank follow them?
- F1-F5. Per-matrix lr from the overshoot meter; magic numbers; device syncs;
  stratified timesteps; BFD packing on LFM.
- "Already tried. Do not repeat." is there too.
