# Open design questions

What we are unsure about, how each would be settled, and the evidence that has
moved each answer. `SPEC.md` says what the optimizer does; `FACTS.md` holds the
numbers; `docs/archive/` holds everything closed. See `AGENTS.md` for how this
file is worked.

Questions are grouped so a session can take **one group** and leave the rest
alone. Inside a group the items share runs, reads, or code. Nothing here has a
run yet; each "how to settle" is a proposal, not an agreed arm.

---

## Group N. Weight norm — CLOSED (2026-12-13)

Closed into `docs/archive/step-and-norm.md`: MuonGS does not replace hard
ceilings (2026-12-11), and `max_norm: float | None = None` replaces both
`step_rule` (`trust`/`fixed`) and `norm_bounds` (2026-12-13, `e4c0537`). Fine-tuning
uses `max_norm=None` (`lr · ||W||_F`, unbounded; drift `< 0.3%`); pretraining
uses `max_norm=sqrt(fan_out)` (`lr · R`, radially capped at `R`). Only open if
we ever test `8×` Chinchilla overtraining horizons where slow ceiling growth
might matter.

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
