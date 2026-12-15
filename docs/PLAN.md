# Open design questions

What we are unsure about, how each would be settled, and the evidence that has
moved each answer. `SPEC.md` says what the optimizer does; `FACTS.md` holds the
numbers; `docs/archive/` holds everything closed. See `AGENTS.md` for how this
file is worked.

Questions are grouped so a session can take **one group** and leave the rest
alone. Inside a group the items share runs, reads, or code. Nothing here has a
run yet; each "how to settle" is a proposal, not an agreed arm.

---

## Group X. Subspace evolution

Can the frame's rank evolve faster, and is energy the right thing for it to
follow? Question, gates, the paper behind it and the candidate reads:
`docs/topics/subspace-evolution.md`. State (2026-12-14): **X1, X2, X3, and the
anti-tracking audit closed** (`docs/archive/frame-and-subspace.md`; persistence
aim shipped in `a80593d`, smooth `eigh`-free post-polar alignment gate
`soft_raw` shipped in `1174457`). `G_t^T M_{t-1}` cancels `Cov(G)` variance bias
and makes Molegrad exact (`X^T (delta M_{t-1})`), while `soft_raw` brakes
oscillating curvature walls smoothly without `eigh` or binary column deletion
(beating raw on `belief_train`, setting a record on `genome_train`, and beating
binary `eigh` on `genome_train`, `olmicro-275m`, and `nanodit`). AB2 midpoint
aim is archived on branch `arm/ab2` (`50cd86e`).

- X4. Does aggregate-then-polar reach the attention lock-in wall? Predates the
  persistence-aim + coherence-scaled tracker and may already be solved by it;
  check on `belief_train` / `genome_train` (or `tiny-dit` pretraining).
- X5. Narrow matrices and empty planes (user, 2026-11-16). Full space now sits
  at half of `s` (`FULL_SHARE = 2`; `docs/archive/frame-and-subspace.md`, "the full space at half").
  Also predates the new tracker — worth checking per-module realized step and
  polar norm on `belief_train` / `genome_train` (or `nanodit`). A moment filling
  `k` of `s` planes steps at `sqrt(k/s)` of `lr` (FACTS, "`relative_step` under
  `lr` on Anima is AdaLN's empty planes"); a matrix that cannot fill its space
  has a low-rank gradient and should step less (user). Parked candidate: sizing
  by the polar's own norm in place of `1/sqrt(r)` changes only matrices with
  empty planes (AdaLN ~1.5x), and AdaLN's shrink is wanted (user: its gradient
  is per image, not per token).

---

## Group V. Future speed & large-scale VRAM (postponed)

Fast-step chapters 1–3, 6, and V2 (`FULL_SHARE = 2`, `RANK_CAP` removal,
`gram.py` v2, `write.py` v2, fused `blend_moment`/`round_stochastic`, per-group
full-rank via `rank_fraction=1.0`, and `diagnostics.frame_move` overlap reuse)
are **closed** into `docs/archive/precision-and-memory.md`; chapter 5's CUDA
graph is dropped (`docs/topics/fast-step.md`). Postponed for future scale/speed
work:

- **Fast-step Chapter 4 — stepping blocks in the final backward hook:** Reclaims
  `~7.5–8.5 GiB` of pending fp32 Molegrad `action` leaves on 27B/35B-A3B under
  `grad_accum > 1` (bf16 `action` is ruled out by `polar(H)` amplification;
  FACTS) and overlaps `step()` with backward/forward via a training-loop seam
  (`docs/topics/fast-step.md`, Ch. 4).
- **H100-scale `tf32x3` rectangular Gram & close (`tall.mT @ tall`, `tall @ C`):**
  Currently `22–25%` of `step()` in SIMT `ieee_fp32` cuBLAS; modest gain on RTX
  4070 SUPER, ~5x Tensor Core headroom on H100 for 27B/35B-A3B (`r = 256..480`).
- **Residual `diagnostics=True` overhead (`moment_participation`):** After
  `frame_move` overlap reuse eliminates the two `[b, d, r]` matmuls, the
  remaining diagnostic cost is `after.mT @ after` in `diagnostics.moment`
  (`~1.3 ms` on `nanodit`, `~0.1 ms` on `olmicro-1.4b`; cannot trivially reuse
  `unit_polar`'s Gram because Aurora row-scales first). Keep open if squeezing
  full speed on small deep models with `diagnostics=True`.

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
