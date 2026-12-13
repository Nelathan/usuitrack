# Archive: Precision, Memory, Systems & Anima Runs

Closed questions on bf16 rounding walk and basis spin, gradient accumulation, polar dtype, release surface/kernels, memory-matched LoRA, and Anima fallback/run records. Newest closures at the bottom.

---

## P7. CLOSED -- bf16 basis storage costs 0.6% of the moment's smear. Keep bf16.

`transport_spin` measures a numerical property rather than a loss delta, so a
synthetic gradient is admissible here: the question is what rounding does to a
frame. An ideal geodesic has zero spin (`Q^T Q+ = V cos(theta) V^T`, exactly
symmetric). fp32 reads `7e-8` at window 1 growing linearly -- genuine holonomy.
bf16 reads `5.6e-4` at window 1 where exact arithmetic gives zero, and `spin^2`
is linear in the window with **zero intercept**: a pure random walk, no
measurement floor. So bf16 does inject real in-span rotation, and in-span
rotation is the one motion that scrambles the projected moment's coordinates for
no subspace progress.

It is immaterial. Over the moment's memory at `beta=0.9`, spin is `0.0018`
against `0.0194` of legitimate smear; in quadrature, 1.936% to 1.948%. Against
+50% of matrix optimizer state, not a trade worth making. Stochastic rounding on
the basis write is worse by `sqrt(2)` at every window -- recorded at the write
site so it is not re-proposed.

**Scoped to the basis, and deliberately so.** The frame has no sub-ulp update to
lose. The projected moment is an EMA whose increment shrinks as `beta` rises, so
it does, and this result says nothing about it: see `PLAN.md` P2 lead 3.


---

## CLOSED -- the parked items, none of which came back

**Parameter eligibility and routing.** The exclusion rules -- lookup tables,
multiplicative gates -- stay in the ai-toolkit adapter, which exists for good
reasons. A library-side `RoutingPolicy` was prototyped and parked on branch
`study/rotation-clamp-eligibility`; nothing since has wanted it, and the side
question it was partly for is now answered by the `build_usuitrack_param_groups`
heuristic. Show a concrete alternative before arguing for one.

**`basis_update_interval != 1`.** The default is per-gradient motion. A larger
interval is a distinct estimator-variance and systems trade -- fewer geodesics
run, and a larger harmonic move is not automatically equivalent to several small
ones. Never measured, and nothing in the current design wants it.

**Full-spectrum rotation vs rank-1 drift.** Framed as a way to avoid spinning the
frame on the near-isotropic noise tail. Answered from the other side: the tail is
not the problem -- turning only the top planes was *worse* than baseline, while
orthogonalizing the tangent so every plane turns by the same angle was better.
The leading plane's magnitude dominating the turn was the problem, and the
shipped controller addresses it. Superseded.

**`nan_to_num` placement.** Moot: both the tangent `nan_to_num` and the jittered
`eigh` retry are deleted. Across four LFM 1k runs and a 2304-step Anima
finetune -- two models, two architectures, two ranks -- `nonfinite_grads` read
**0** and `eigh_jitter_retries` never fired once. A failing `eigh` now fails,
because its result steers the frame and a silently rescued decomposition is worse
than a stopped run. Two guards deliberately survive and are not covered by that
evidence: the raw-gradient sanitize at the clip (a different thing at a different
place -- it is what stops a bad batch reaching any consumer) and
`_side_gram_eigh`'s try-then-jitter on the *initial fit* (a different matrix,
decomposed once per parameter rather than once per step).


---

## CLOSED -- Anima's rank table, runs 9 to 12

Full working notes: `PLAN.md` at commit `e533bdf`, P13.

- **Cross-attention K/V track the attention inner side.** Same structure, fewer
  planes, half the window `std`, and per-1000-dimension density falls from the
  top of the model (20.9, 14.2) into the ordinary range (10.0, 6.6). Free: basis
  plus moment is `3072 r` either way.
- **Role structure transfers to a DiT, not LFM's shape.** Attention carries the
  rank and self-attention K wants ~2.7x V; feed-forward sits near 20 despite
  being the largest weights; `time_embed` is ~1.7 planes, so the time module is
  frozen.
- **Rank is the measured live count, unrounded.** Run 9 rounded up to multiples
  of 8 and ran at `live_fraction` 0.79.
- **Demand contracts with rank as `live ~ r^0.6`** between runs 11 and 12 (per
  role 0.37-0.70, `ff_up` the unchanged control at +1.5%), so `rank <- live /
  target` under-corrects about 2.5x near the table. The converging rule
  `r * (target/frac)^-2.5` does not extrapolate from a calibration rank: fed
  rank-256 fractions it puts most roles at 1-4 planes.


---

## CLOSED -- freezing the fallback class, run 12

Full notes: `PLAN.md` at `e533bdf`, P18.

`fallback_lr: 0` took (every fallback role exactly `0` displacement). Samples:
progressed, slightly harmed, one steady trajectory, the mid-run degradation
during the anneal gone -- and the creative and aesthetic advance of earlier runs
gone with it. The class is not optional; what it should travel stays open
(`PLAN.md` D2, D3).

Ruled out on the way: the anneal degradation was not the fallback's lr ratio
drifting. `warmup_stable_cosine_decay` holds both sub-optimizers at one
multiplicative `min_lr_ratio`.

Withdrawn: the derivation that set the next run's `fallback_lr` to `2e-6`
("AdamW moves `lr` per coordinate per step, so relative displacement is
`lr * steps / w_rms`, with `w_rms` near one"). The class's rms is 0.026-0.041,
not one, so the formula was off ~30x, and its apparent 1.5x match on run 10 was
two errors cancelling on walk-dominated displacement.


---

## CLOSED -- gradient accumulation is built and validated end to end

Full notes: `PLAN.md` at `e533bdf`, P20.

**Design.** `accumulate(weight, final)` folds a micro-batch in projected space;
`release_matrix_grads` stays intact. The frame is held across the group, so the
Oja tangents are vectors in one tangent space and their arithmetic mean is
correct. Each micro-batch is orthogonalized before the average. The moment and
frame move once per step.

**The step prices its own lr.** The mean of `k` polar directions shrinks by
`sqrt(a + (1-a)/k)`; on a toy within 3% over `k` in 1-8. On Anima `a` is
0.002-0.003, so `k=4` halves the step and `lr 1e-4` at `k=4` holds `5e-5`'s step.

**Liveness rises under averaging.** At equal rank 256, `k=4` live counts were
2.1-3.6x `k=1`'s (fleet fraction 0.094 -> 0.235). Not a rounding artifact
(`FACTS.md`). What drove it is open (`PLAN.md` B1).

**Memory.** fp32 running sums OOMed a rank-256 `k=4` calibration; bf16 sums fit.
The final fold is unrounded because nothing follows it (added 2026-09-14; run 13
itself rounded every fold, including the last).

**Weights.** Micro-batches are weighted token-exactly -- each loss scaled by its
element count relative to the group's first, fallback grads divided into the
group mean before the clip -- in the ai-toolkit trainer (2026-09-14). This
replaced a per-micro-batch timestep weight that was invented without a
measurement and is gone. Run 13 ran with the timestep weight and with the
fallback clip reading the *sum* of four micro-batch gradients.

**Run 13** (`k=4`, 576 steps, table sum 595, `lr 1e-4`, `fallback_lr 2e-6`):
clean, samples good and undertrained. Reads in `FACTS.md`.

**Retired from "already tried":** tangent accumulation -- averaging `n` Oja
tangents in a held frame while the weights kept stepping between them -- cost
target loss at bs16 and was inert at bs4. Its verdict does not carry to
accumulation, where nothing moves inside the group, and run 13 is the evidence.


---

## CORRECTION -- distance from base reads the rounding walk

2026-09-14. Anima weights are bf16 with stochastically rounded writes, and at
this lane's step size the walk dominates checkpoint displacement (`FACTS.md`).
What that withdraws or weakens:

- **P20's "run 13 travelled further than run 12 in a quarter of the steps,
  unexplained."** Wrong twice: every matrix role moved *less* in run 13, and the
  whole-model excess was the fallback class, frozen in run 12. Both columns are
  mostly walk.
- **"Matrices travel nearly straight"** (stated in session 2026-09-13, from
  displacement ~ steps x `update_to_param_ratio`). The increments are
  uncorrelated; that match was the walk's magnitude.
- **P18's "the fallback class is the largest mover" and its run 9/10 table.** It
  does move most -- by `lr / rms`, not by lr -- but the magnitudes are walk.
- **P18's run 12/run 10 per-role residuals within 3% of `sqrt(r)`.** A pure walk
  predicts `r^(1/4)`; the residuals sit between, over 2300 steps where coherent
  travel has had longer to grow. Not a clean confirmation of either.
- **P13's run-10 "the anneal did not drag the model home; displacement rises
  monotonically."** A walk rises monotonically whatever the learning did, so it
  cannot rule dragging-home in or out.

Still true: displacement is a budget, not a quality read. It is now also mostly
not a learning read.


---

## CLOSED -- the polar map's dtype is worth nothing end to end

bf16 Newton-Schulz is 2.5-3.5x faster per kernel and 1.5-2.0x through
`_balanced_polar_direction`, and a 1k-step LFM arm took 854 s against fp32's
847 s with losses inside twice their floors in opposite directions. Forward and
backward dominate. This also retires the iteration count as a speed lever. Our
coefficients are HeavyBall's Muon-lineage quintic, not Polar Express; the
projector's retraction does use Polar Express's `(1.875, -1.25, 0.375)`.


---

## CLOSED -- `k`, not the rank table, sets the tangent spectrum

2026-09-14, run 14 (run 13 at `k=1`, `lr 5e-5`) against run 13, same table,
matched step (3.64e-6 vs 3.71e-6). At `k=1` the table runs at
`tangent_live_fraction` 0.55 against 0.90, `tangent_concentration` 0.85 (run 12's
value on a table half the size) against 0.57, and about half the
`moment_persistence`. `grad_capture` is mostly the table: 0.640 (run 12) -> 0.716
(big table, `k=1`) -> 0.747 (`k=4`). Consequences: a rank table is sized at the
`k` it will run at -- run 14 carried nearly half its planes dead -- and what the
extra live planes are stays open (`PLAN.md` B1). Numbers in `FACTS.md`.


---

## CLOSED -- AdaLN modulation trains under UsuiTrack

2026-09-28, closes D3 and, with it, D2 (the fallback lr that was sized for the
gates).

The modulation linears (`normN.linear_1/2`, `norm_out.linear_*`, 178M, the
`adaln` and `other` roles) go to UsuiTrack at the matrices' lr, with no special
case. They are shared linear maps: the timestep embedding is one common space
across samples. At bs16 over 19 steps nothing went non-finite -- gradient or
weight -- and they moved 0.2-0.8x as far from base as attention and ff. The
fallback AdamW keeps only the 112 qk-norm gains, and its state shrinks by
~0.45 GiB.

Withdrawn: the "multiplicative gates" eligibility family (SPEC, README, the
ai-toolkit exclude list) and its evidence, `norm2.linear_2` non-finite one step
into training. That failure did not reproduce, and it predated dead-plane
masking, the constant turn and ortho-first. Also withdrawn: the argument that a
gate's tracking error compounds downstream -- any optimizer's error on a gate
does, so it is not an argument for AdamW. D2's nudge-sized fallback lr is moot:
its subject left the fallback. Open, in E7: at `rank_fraction 0.1` these
matrices track 72 and 125 planes against a per-step gradient of rank at most the
batch.


---

## CLOSED -- accumulation is removed; a real batch replaces it

2026-09-28, closes Group B. Offloaded checkpointing fits a real bs16 on the
12 GB card (`FACTS.md`), so `accumulate()`, its held-frame folds and bf16
running sums, and the ai-toolkit token-exact hook are deleted. The step is
sum-then-polar over the whole batch, the estimator autograd gives; weights and
state match the old un-accumulated path bitwise. A real batch also aims better
than accumulated micro-batches in the write roles (`FACTS.md`, subspace read).

Closed without an answer, because the estimator they asked about is gone: B1
(are `k=4`'s extra live planes signal or span), B3 (per-sample polar), B4
(`micro_batch_agreement` falling with lr; the meter is deleted). B2 -- polar per
micro-batch against sum first -- was never measured; the design now takes sum
first by construction. What would reopen it: a bs16 run reading worse than run
13 (bs4 x k4, polar first) at a matched per-module step, with `eta` raised
with the batch.

Withdrawn: the SPEC accumulation contract and `micro_batch_agreement`; the
`sqrt(a + (1-a)/k)` step shrink as a live rule. Consequence, derived and not
measured: a real batch has no such shrink, so bs16 at run 13's `lr` steps
about twice as far (`a` ~0.003, `k=4`). The step's unit is D5's question.


---

## CLOSED -- the release surface

2026-10-28, the cleanup before the first `main` release from `lab`. Decisions,
each the user's:

- **The lr schedule is the trainer's.** The optimizer owns no schedule and no
  per-role step; the harness's linear decay to a fifth is a harness default.
- **Gradient accumulation works without `release_matrix_grads`** (both phases
  run in `step()` on the accumulated gradient) **and raises with it**: release
  is a memory feature, not the core, and a second gradient for a pending matrix
  cannot be folded into rank-sized work. Subspace accumulation under release is
  a PLAN question. This corrects "accumulation is removed" above where it reads
  as "accumulation is unsupported": what was removed is the in-optimizer
  micro-batch fold.
- **`side` stays a per-group override** (`auto`/`left`/`right`), so Anima keeps
  a hardcoded table; the residual-facing policy leaves SPEC as a rule and stays
  as one measured option. Anima under `auto` is a PLAN question.
- **Telemetry is on or off**, six reads, each carrying its own reading guide
  (`usuitrack.diagnostics.READS`). Transport, concentration, persistence and
  role breakouts are lab reads (`experiments/lab_diagnostics.py`): under a
  constant turn the transport reads answer to `eta` and batch size, persistence
  lags and drains at a large lr, and role breakouts serve fleet debugging.
- **Fallbacks are a mask or a loud error.** Liveness masking removed the
  ill-conditioned failures the fallbacks existed for; `nan_to_num` plus the
  `nonfinite_grads` count stays, the `eigh` jitter retries, `eps`, the compiled
  kernels, `basis_update_interval`, `consume_grad` and the `stochastic_rounding`
  flag go.
- **Kept:** `weight_decay` and `StochasticAdamW`.

Two bugs fixed on the way: `copy_stochastic_` wrote fp16 targets on bf16's grid,
and `load_state_dict` left the group index stale. One layout change: a
`left` matrix's moment is stored `[n,r]`, so checkpoints from before do not load.

Withdrawn: SPEC's residual-facing recommendation and decision 2, the diagnostics
tiers and `diagnostic_roles`, `prepare()` as API, the jitter retry in the fit.


---

## CLOSED -- S2's leaves hold no storage

PLAN S2, 2026-10-30 (FACTS, "S2's leaves hold no storage"). Expanded zeros
save the leaves' 0.44 GB; S2's backward peak matches the `G` path's.


---

## CLOSED -- Anima trains under molegrad, a clear win

PLAN S2, 2026-10-31 (FACTS, "Molegrad on Anima"; ledger row 29). The
release's deciding check on the user's model: run 29, molegrad at rank 0.05,
no nested attention checkpoint, `2e-5` decaying linearly to `1e-5` over 960
steps, trained at 10.0 s/step against the release path's 11.0 at the same
9.3 GiB, and its samples evolve more stably and look better than run 28's
(user). Capture and live fraction rose through the run, so more of the frame
turned as it went. Rank, lr and aim all changed from run 28, so the win is the
arm's, not the aim's alone.


---

## CLOSED -- the release's weight write is eager

PLAN R1, 2026-10-31 (FACTS, "The compiled weight write saves 0.22 s/step").
The user's call: the release stays pure PyTorch. Compiling asked every user for
inductor and a toolchain, a first-step compile, and an 8-graph budget past
which it ran eager silently; the eager write is the only implementation, on
`lab` too, and a runner can compile it when lab wants the 0.22 s/step back.


---

## CLOSED -- UsuiTrack beats a memory-matched LoRA on what it keeps

PLAN R2, 2026-11-01 (FACTS, "UsuiTrack against a memory-matched LoRA"). LFM3
at 1k steps, release code, LoRA at rank 56 holding the state of rank 0.05, at
`1e-4` and `2e-4`. LoRA leads target early and loses the lead by step 400 or
900; at 1k `G` and molegrad are ahead on target by 1.6-4.9e-3, and LoRA's
source loss rises 1.8-2.2x as far. Raising LoRA's lr trades source for target
at about nine to one. LoRA steps 9-18% faster and peaks 0.16 GB higher. The
prediction held on every count except the size of the source gap, ten times
the 3e-3 it named. README's Result is this comparison; the prerelease LFM2.5
one (LoRA rank 44 against rank 128) is withdrawn from it.



---

## CLOSED -- S2: Molegrad accumulation without offloading beats offloading on Anima

PLAN S2, 2026-12-13 (FACTS, "Accumulation beats offloading on Anima under molegrad" and "Persistence-aim Anima full-FT chain: Runs 30–32"). On 12 GB RTX 4070 SUPER, `bs4 x 4` without offloading under persistence-aim Molegrad + V2 write ran 2,800+ steps across Runs 30–32 at `9.22–9.40 s/it` (`7.12 GiB` alloc / `7.46 GiB` reserved, zero OOMs), beating both offloaded `bs16` (`10.78 s/it`, `9.29 GiB` alloc) and `bs8 x 2` (aspect-ratio bucket OOMs). `experiments/anima.py` is retired; Anima training lives in `ai-toolkit` (`usuitrack-molegrad`).


---

## CLOSED -- V2: Triton kernel & transient-VRAM overhaul, `RANK_CAP` removed, and per-group full-rank via `rank_fraction=1.0`

PLAN V2, 2026-12-13 (`52d2c32`..`9580880`, `77a45e8`; FACTS, "V2 kernel & transient-VRAM overhaul"). Four pieces landed together:
- **`gram.py` v2 & `RANK_CAP` removal:** Retired `KERNEL_RANK = 96` and `RANK_CAP = 256`; `gram.py` v2 covers all ranks via in-register single-CTA `r <= 64` (0 scratch) and multi-CTA upper-triangle symmetric `tf32x3` with fused quintic epilogue and exact diagonal symmetrization for `r > 64`, also carrying the 2-step retraction.
- **`write.py` v2 & fused elementwise ops:** `GROUP_M=8` L2 swizzle, native bf16/fp16 Tensor Core dots with fp32 accumulate, 1-float unbounded partials, fused Triton `blend_moment` and `round_stochastic`, `frame.follow` `T = cos Q + sin U_H` with fused `addmm`/`baddbmm`, and `BLOCK_BYTES` chunking of oversized 3D stacks cut `step()` by 24–40% and transient VRAM by 33–63% across `olmicro-275m`, `olmicro-1.4b`, `nanodit`, `27b-2layers`, and `moe-1layer`.
- **Per-group full-rank override:** Already supported with no new API via per-group `rank_fraction=1.0` (`FULL_SHARE = 2` promotes any group with `r >= s/2` to full space).
- **Why Molegrad `action` stays fp32:** Real-gradient probes on `olmicro-275m` (`K ∈ {1, 4, 16}`) showed bf16 accumulation noise on `A = G^T M` gets amplified by `polar(H)` (`dQ cos p50 = 0.863 / 0.722` at `K=4 / 16`); reclaiming pending-leaf VRAM on 27B/35B-A3B therefore stays postponed to fast-step Chapter 4 (stepping in the final backward hook).
- **`diagnostics.frame_move` overlap reuse:** Reusing `overlap = Q^T Q_+` from `frame.follow` avoids two `[b, d, r]` matmuls per block (`||Q_+ - Q(Q^T Q_+)||_F^2 = ||Q_+||_F^2 - ||Q^T Q_+||_F^2`), cutting `frame_move` from `2.30 ms -> 0.19 ms` on `nanodit-d768x24` and `2.04 ms -> ~0.1 ms` on `olmicro-1.4b`.
