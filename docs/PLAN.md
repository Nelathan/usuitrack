# Open design questions

What we are unsure about, how each would be settled, and the evidence that has
moved each answer. `SPEC.md` says what the optimizer does; `FACTS.md` holds the
numbers; `docs/archive/` holds everything closed. See `AGENTS.md` for how this
file is worked.

Questions are grouped so a session can take **one group** and leave the rest
alone. Inside a group the items share runs, reads, or code. Nothing here has a
run yet; each "how to settle" is a proposal, not an agreed arm.

---

## Group N. Weight norm

Closed (2026-12-11): MuonGS (`arXiv:2610.37647`) does not replace `norm_bounds`
(`docs/archive/step-and-norm.md`, "MuonGS does not replace `norm_bounds`"); keep
`norm_bounds`. **2026-12-13 update (N1/N3):** `target_rad` (`ΔW = -θ · R_target · O_t`,
`R_target = sqrt(fan_out)`) beat `"fixed"` on both `genome_train` `v2` (eliminating
the `4×` `kv` vs `q/o` mismatch, clean bowl at `θ = 0.006 rad`, `-0.0036` NLL) and
`belief_train` rank-invariance across `r = 32/64/256` (identical `nr` curves,
`-33%` gap at `full`; `FACTS.md`). Open: whether to replace `"fixed"`'s
`sqrt(max(1, m/n) * r)` with `target_rad` in `usuitrack/`.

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

### N2. Rising weight norms

Weight norms rise over runs; a step at a fixed fraction of `||W||` compounds
when it correlates with `W`, so the rise may be N1's issue seen from the other
end. Weight decay is not the remedy for a Muon-type step (`UsuiTrack` dropped
`weight_decay` in favor of `norm_bounds`). How to settle: measure `||W||` per
role over a standard Olmicro/LFM arm first (cheap, a lab read).

### N3. A per-matrix angular rate, as a generalization of the trust step

Under the trust rule every matrix turns by about `lr` per step, whatever its
shape or radius. The generalization: an angle `lr * f(shape, ||W||)` per
matrix, giving more movement to the matrices that carry a large step well. The
`fixed` rule is one such `f`, `sqrt(max(1, m/n) r) / ||W||`, picked by shape
rather than by what a matrix tolerates. *Hypothesis:* a principled `f` exists
(from dimensions and the radius a norm bound holds). An optional feature, not a
default; nothing is planned until an `f` with a reason behind it is written down.

---

## Group S. Subspace gradients

### S2. Weight gradients without `G` (molegrad)

Built as `Molegrad` in the package (SPEC, "Molegrad") and the harness default:
exact `Z` and exact persistence aim `G_o^T M_{t-1}` from `X`, `delta`, and held `M`
(matching the `G` path across steps and micro-batch accumulation; random frames
and no probes). Supports 2D `nn.Linear` plus 3D `[k, out, in]` stacks via
`StackedLinear` (shared-input QKV / SwiGLU), `GroupedLinear` (ragged MoE via
`F.grouped_mm`), and `custom=` functional bindings (`mole.stacked_linear` /
`mole.grouped_linear`). Closed: S1 (accumulation under `release_matrix_grads`,
`docs/archive/frame-and-subspace.md`). Open:

- Anima's batch under molegrad. Accumulation without offloading beats
  offloading: `bs4 x 4` runs at `9.22–9.40 s/it` (`7.12 GiB` alloc / `7.46 GiB`
  reserved, zero OOMs across Runs 30–32), while `bs8 x 2` OOMs on aspect-ratio
  buckets with desktop VRAM (FACTS, "Accumulation beats offloading on Anima").
  Open: whether `bs4 x 4`'s headroom buys a larger effective batch, and whether
  the nesting goes from `anima.py` for the `G` path too.

---

## Group X. Subspace evolution

Can the frame's rank evolve faster, and is energy the right thing for it to
follow? Question, gates, the paper behind it and the candidate reads:
`docs/topics/subspace-evolution.md`. State (2026-12-06): **X1, X2, and X3
closed** (`docs/archive/frame-and-subspace.md`, "persistence aim `G_t^T M_{t-1}`
and Grassmann geodesic replace the energy aim and twin"; shipped in `a80593d`). `G_t^T M_{t-1}`
cancels `Cov(G)` variance bias, repels overshooting walls, drops `Y`/`S`
buffers (`-29.4%` matrix state on `olmicro-275m`), makes Molegrad exact
(`X^T (delta M_{t-1})`) and linear in `G`, beats `twin` on both `elsa` 12L and
`olmicro-275m-base`, and unlocks 2x LR headroom (`2.2273` 2-seed mean at `4e-4`
vs `twin` `2.2407`).

- X4. Does aggregate-then-polar (now with persistence-aimed frame tracking) reach
  the attention lock-in wall? Needs pretraining on tiny-dit.
- X5. Narrow matrices and empty planes (user, 2026-11-16). Full space now sits
  at half of `s` (`FULL_SHARE = 2`; `docs/archive/frame-and-subspace.md`, "the full space at half"). Open:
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

- **V2. Rank/full-space/kernel-cap rules (`FULL_SHARE`, kernel speed & VRAM):**
  Settled: `FULL_SHARE = 2` (full at `r >= s/2`, 2.2x faster and 1.76x less state than `4` on `olmicro-275m c=0.10`),
  `RANK_CAP` removed so large models scale freely with `rank_fraction`, and `KERNEL_RANK = 96` retired (`gram.py` v2
  covers all ranks with in-register `r<=64` + multi-CTA symmetric `r>64` + 2-step retraction; combined with `frame.follow`,
  fused blend/rounding, chunked 3D blocks, and `write.py` v2, cutting `step()` by 24–40% and transient VRAM by 33–63%;
  FACTS, "V2 kernel & transient-VRAM overhaul"). Open:
  - Per-group full-rank override (e.g. for `ada`).
  - **H100-scale `tf32x3` rectangular Gram & close (`tall.mT @ tall`, `tall @ C`):** Currently `22–25%` of `step()` in
    SIMT `ieee_fp32` cuBLAS; modest gain on RTX 4070 SUPER, ~5x Tensor Core headroom on H100 for 27B/35B-A3B (`r = 256..480`).
  - **27B / 35B-A3B pending Molegrad leaf VRAM (~7.5–8.5 GiB):** Real-gradient probe showed Molegrad `action` (`G^T M`)
    must stay fp32 under `grad_accum > 1` (bf16 accumulation noise gets amplified by `polar(H)`; FACTS); reclaiming that
    VRAM requires stepping blocks in the final backward hook (Chapter 4 above).
  - **`diagnostics=True` overhead (`+3.7–7.2 ms`):** `diagnostics.frame_move` recomputes `start @ (start.mT @ end)` and
    `diagnostics.moment` recomputes `after.mT @ after`; negligible on LLM runs, only noticeable on small `nanodit` steps.

---

## Group T. Side

### T1. Anima: its side table against the input side everywhere

`ai-toolkit` (`usuitrack-molegrad`, `f116f70`) retired the hardcoded side table
and now runs `side="right"` everywhere with per-role `norm_ratio`/`stable_rank`/`step_norm`
reads via `SplitOptimizer.weight_reads()` (Runs 30–32, `FACTS.md`). Open only if
a controlled A/B against residual-facing side exceptions is ever wanted.

---

## Group P. Polar & Aurora

Closed (2026-12-12): nGPT v4 per-vector ALR, horizon-bound schedules (`log15`/`msqrt` vs WSD for extendable pretraining), and `k=1.0` mean-anchored bounded Aurora (`docs/archive/step-and-norm.md`).

### Bounded Aurora (`D_ii = 1 / max(a_i, ...)`)

Measured across all three lanes (`FACTS.md`): `no_aurora` loses `+0.0035` NLL on `genome_train` `v2` (`3.7599` vs `3.7564`); `k=1.0` regresses both `olmicro-275m` (`+0.0025/+0.0087`) and `genome_train` `v2` (`+0.0017`, `3.7581`) by unbalancing `54–65%` of active rows; `k=0.5` has zero regressions (`-0.0005` on `elsa`, `-0.0010/-0.0017` vs same-day `olmicro` within drift floor, plateau `-0.0013..-0.0023` and `0.0000` final tie `3.7564` on `genome_train` `v2`). Ready to decide: close in favor of shipped hard Aurora (`k=0.0`, simplest) or keep `k=0.5` as a candidate.

---

## Parked at release

Moved whole to `docs/archive/legacy-plan-2026-10-28.md` ("PARKED at release");
reopen by moving the text back.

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
