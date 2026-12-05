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

## Group R. The first frame and `eigh`

### R1. Range finder against eigh for a finetune's first frame

The first frame is a range finder with one power step, not the exact top-`r`
eigenspace of the first Gram (SPEC step 2). On a flat spectrum it is approximate.
Open: how much `grad_capture` it gives up over the first steps of an LFM or Anima
finetune, where the first gradient carries the subspace. How to settle: a
first-steps read on the LFM lane against the eigh fit of `lab` at `be3f298`.

---

## Group S. Subspace gradients

### S1. Accumulation under `release_matrix_grads`

Release frees each gradient in its hook, so it takes one backward per step; a
model whose weights plus gradients do not fit needs both release and
accumulation. Projecting per micro-batch is rank-sized, but the frame's aim is
quadratic in `G` (`A = G^T G Q`), so summed per-micro-batch aims are not the
summed gradient's aim. The in-optimizer fold that did this was removed
(`ARCHIVE.md`, "accumulation is removed"); its open questions (B1-B4 there) are
this one's prior.

### S2. Weight gradients without `G` (molegrad)

The goal (user, 2026-10-30): a FLOP win under checkpointing, not a VRAM win.
Built as `Molegrad` in the package (SPEC, "Molegrad"), beside the `G` path,
and the harness default since 2026-11-15: `Z` exact and the diagonal aim from `X` and `delta`,
~0.1 of `dW`'s FLOPs at rank 0.05; design notes in
`docs/PROJECTED_ACTIVATION_2.md`. On LFM3 it ties `G` through 1k steps at 3.66
against 4.09 s/step (FACTS, "UsuiTrack against a memory-matched LoRA"). Open:

- Anima's batch under molegrad. Accumulation without offloading beats
  offloading: bs8 x 2 is 8% faster, bs4 x 4 3.5% faster at 2.1 GiB less peak
  (FACTS, "Accumulation beats offloading on Anima"). The next run takes
  bs4 x 4 (user, 2026-11-01) and the new `lr` schedule alone; `beta 0.9` is
  considered for after it (user).
  Open: whether bs4 x 4's headroom buys a larger batch, and whether
  the nesting goes from `anima.py` for the `G` path too (it fits unnested at
  rank 0.05). Batch is the noise lever: `beta` only buys staleness, lower `lr`
  is the other lever (user, 2026-10-31); for scale, lodestone trains Chroma at
  bs64.
- The early lead: target under `G` at all ten evals, 1.4e-3 at step 100, above
  the LFM3 null pair (FACTS, "Run-to-run noise"); repeated with other rounding
  draws at the same seed, 1.3e-3 at step 100 and under at all ten. A second
  seed of both arms says whether the diagonal aim buys it.
- The next saving is Group V's (`docs/topics/fast-step.md`): on CUDA the
  weight write is a Triton kernel, and the CUDA graph is dropped (user).
- Accumulation works under molegrad (FACTS, "S2 accumulates"), 6e-4 from the
  unsplit step, holding no gradient: S1's answer for a user who opts in. S1
  stays open for the `G` path.
- **Tracked 3D stacks (e.g. MoE experts `[E, out, in]`) under Molegrad:** `UsuiTrack`
  now accepts contiguous 3D `[k, m, n]` stacks, and `Molegrad` leaves full-space
  3D stacks (e.g. grouped convs) on autograd while refusing tracked 3D stacks.
  Large MoE expert stacks are where skipping `G` saves the most wall-time; open:
  a clean forward/backward interface (`StackedLinear` or batched/grouped matmul
  hook) so `Molegrad` can project tracked 3D stacks too.

---

## Group X. Subspace evolution

Can the frame's rank evolve faster, and is energy the right thing for it to
follow? Question, gates, the paper behind it and the candidate reads:
`docs/topics/subspace-evolution.md`. State (2026-12-05): all 6 Track 1 audit
shortcuts closed (exact Grassmann `H`, exact `r x r` `G_T`, speed-matched
`mprot`, Molegrad `h_rms`, noisy-batch check, post-fix probes). Breakthrough on
X1/X2/X3: the cross-step persistence aim `A = G_t^T M_{t-1}` (exact under
Molegrad as `X^T (delta M_{t-1})`, linear in `G` so micro-batch accumulation is
exact, drops `Y`/`S` buffers for ~1/3 less tracked state VRAM) breaks `W`'s MP
edge lock on `elsa` (`edge k: 34/37 -> 54/59`; `blend80` `.0169`, `pure`
`lr=3e-2` `.0173` vs `twin` `.0205`) and on `olmicro-275m-base` beats `twin` at
`lr=2e-4` (`2.2354` vs `2.2407` target, `3.1511` vs `3.1676` source) and opens
2x LR headroom (`2.2260` at `lr=4e-4` vs `twin` `2.2435`). Open before landing
in `usuitrack/` (awaiting user review): `persist_pure` vs `blend80`, whether
`mprot` (`alpha=1`) is still needed with `G_t^T M_{t-1}`, 2nd seed / noisy-batch
/ `pow05` checks under `G_t^T M_{t-1}`, and `olmicro` `lr > 4e-4` upper bracket.

- X1. Archetype or detail: where does the gradient's energy lie?
- X2. Settled or starved: is there persistent gradient outside a settled frame?
- X3. Is energy the right admission rule?
- X4. Does aggregate-then-polar reach the paper's wall?
- X5. Narrow matrices and empty planes (user, 2026-11-16). The full space is built at a quarter of `s`
  (SPEC "Coordinates"; ARCHIVE, "the full space at a quarter"). Open: which module gets how much step
  (user). A moment filling `k` of `s` planes steps at `sqrt(k/s)` of `lr` (FACTS, "`relative_step` under
  `lr` on Anima is AdaLN's empty planes"); a matrix that cannot fill its space has a low-rank gradient
  and should step less (user). The read: per-module realized step and polar norm on nanodit, which
  modules fall short of norm 1, with `ada` (4608x768, full at `c = 0.1`) full against tracked. Parked candidate: the unit sized by the
  polar's own norm in place of `1/sqrt(r)`; it changes only matrices with empty planes (AdaLN about
  1.5x), and AdaLN's shrink is wanted (user: its gradient is per image, not per token).

---

## Group V. A fast step for small, deep models

The step is launch-bound on small, deep models. Decisions, chapters, baselines and open nuance:
`docs/topics/fast-step.md`. State (2026-11-16): chapters 1-3 are in (the defaults; `||Z||` once; blocks,
FACTS "Blocks take nanodit's `step()` from 140 to about 62 ms") and 6 (the CUDA write); chapter 5's graph
is dropped; chapter 4, the write in the last backward, is next, its seam shaped around tiny-dit's loop.

- V1. Clip instead of normalize `Z`, and clip to what? (topic, "Open nuance")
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
