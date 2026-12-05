# Subspace evolution

Topic doc for PLAN group X, opened 2026-11-13. It holds this line's questions,
framing and candidate reads; measured numbers go to FACTS, closures to ARCHIVE.

## Status (2026-12-05)

- **X2 answered on `elsa` 12L pretraining** (FACTS, "X2: Residual persistence, MP edge lock, NS geodesic & moment counter-pull"): `Q` beats single-batch cross-batch top-32 (`cap = 0.975–0.988`), yet `G_perp` carries strong persistent signal (`cos(G_perp) = 0.52 -> 0.17`, top-8 overlap `0.58–0.62` vs `0.189` random) with only ~3% of `||G||^2`, 82–96% in `W`'s MP bulk while `Q` locks onto `W`'s upper edge (`in_Q = 0.85–0.89`, `drift -> 0.04`).
- **Fast NS geodesic + moment counter-pull + power-law (`geo_raw_mprot_a1`, `geo_mprot_pow05`):** Replacing `eigh` with `polar_ns(H)` on the horizontal tangent of raw `aim` (no `Y`/`S` buffers, ~1/3 less tracked state VRAM) and anchoring `Q` by `I + alpha * M^T M / mean` beats `twin` on both `elsa` 12L (`.0183`–`.01875` vs `.01990`) and `olmicro-275m-base` (`2.2394`–`2.2397` vs `2.2407` target, `3.1656`–`3.1657` vs `3.1676` source).
- **Coherent `Q_perp` rotation (`geo_raw_mprot_cohrot8`, no moment reset):** Steering the 8 weakest-moment columns toward a 25-step refreshed Molegrad-compatible `G_perp` probe (`G_perp P = G P` for `Q^T P = 0`) improves `elsa` 12L further to `.01810` 2-seed mean (`.0174` s1 / `.0188` s2, nearly matching `r=64` `.0171` while beating `full` on `b12_r2`).
- **Wall assessment:** Pure `G^T G Q`-aimed geodesic variants at `r=32` cluster tightly at `.0182–.0188` on `elsa` s1 (hitting the Krylov blind-spot wall), while `Q_perp` probing already broke through to `.0174`. A physical bandwidth floor remains short of `full` (`.0113`) on 1k-step pretraining because `r=32` must time-share 256 directions over `~1/(1-beta)` integration windows; on finetuning (`olmicro`) the adaptation is genuinely low-rank.
- **Earlier (2026-11-15):** On LFM3, from step ~200 the turn held what an exact Gram EMA's frame held; every matrix takes the input side by default (ARCHIVE, "every matrix on the input side"), closing X5.

## Open audit items (shortcuts to close before shipping the new tracker)

1. **Speed & retraction confound on `mprot`:** `(1 + alpha) / (1 + alpha * lambda)` is strictly convex in `lambda` (`mean = 1`), so Jensen's inequality raised `olmicro` `transport_speed` from `0.050` (`nsgeo-raw005`) to `0.070` (`geo_raw_mprot_a1`) while retraction depth also jumped from 1 step to 7 (`retract(newton_schulz(target, FOLLOW_SCHEDULE))`). Need speed- and retraction-matched `nsgeo-raw` (`eta=0.07`) to separate moment protection from speed.
2. **Molegrad `h_rms` calibration & 2nd seed:** `0.08 * h_rms^0.5` was calibrated on exact `G^T G Q` (`elsa`), never logged under Molegrad's token-diagonal aim (`olmicro`), and `pow05` has only 1 seed on both lanes.
3. **Raw-`H` numerics & single-NS `r x r` simplification:** `FOLLOW_SCHEDULE` was tuned for `Q + Y` (`sigma >= 1`), not spiky/rank-deficient raw `H` (e.g. AdaLN), and `gram_polynomial` squares `H`'s condition number. Measure `||U_H^T U_H - I||`, `||Q^T U_H||`, `||Q_new^T Q_new - I||`, and `R_s` at `tau_max = 0.5`. Replace the second `[b, d, r]` `newton_schulz(target)` with `r x r` `gram_polynomial(A^2 + s^2 (U_H^T U_H))` since `Q^T U_H = 0`.
4. **Live fp32 `M_t` and partial-block indexing:** Prototype monkeypatch read stale bf16 `M_{t-1}` from `block.buffers["moment"]` (updated after `_follow`) and ignored partial-block `index`.
5. **Post-fix mechanism probe & noisy-batch check:** Re-run the `x2_elsa_probe` reads (`edge_in_Q`, `drift`, `cos(G_perp)`, `W` bulk) on `geo_raw_mprot` and `cohrot`; test `TRACKER_BETA = 0` vs `0.9` on a small/noisy batch where single-step `polar(H)` may thrash noise planes.
6. **`cohrot` basis invariance, regression ablation, and `olmicro` check:** Replace coordinate-dependent `diag(M^T M)` slot indexing (`weak_idx`, which can permute mid-turn), separate what caused `pow05_cohrot`'s `.01810 -> .01895` regression (1-power `polar_ns` vs `pow05`), and test on `olmicro-275m` under Molegrad.

## Next design approaches (past `{geodesic, mprot, power-law}`)

1. **Free Molegrad `Q_perp` scouting, steered basis-invariantly (breaks the Krylov blind spot):** Once `Q` hits an invariant eigenspace of `E[G^T G]`, `H = (I - Q Q^T) G^T G Q` vanishes in expectation regardless of persistent signal in `Q_perp`. `Molegrad` already computes `delta^T (X P)` for 16 probes every backward; orthogonalizing probes against `Q` lowers `grad_capture_probe` variance and opens a view into `Q_perp` to feed into `M^T M`'s weak eigenmodes without column-index swapping.
2. **Cross-step persistence aim `G_t^T M_{t-1}` (removes `Cov(G)` variance bias; tests X1/X3):** Same-batch `E[G^T G] = E[G]^T E[G] + Cov(G)` permanently locks `Q` onto high-variance chatter / "archetype" directions even at zero mean gradient. Because `M_{t-1}` is independent of batch `t`, `E[G_t^T M_{t-1}] = E[G]^T E[M_{t-1}]` has zero `Cov(G)` bias, needs zero extra state, and is **exact** under Molegrad (`X^T (delta M)`, no diagonal approximation). Open risk: sign flips / low SNR on white late-finetune streams (`moment_persistence ~ 0.005`), may need blending or smoothing.
3. **Spectral relief / bulk sweep (breaks the re-lock gravity well):** After a bulk direction enters `Q`, evicted edge spikes (`25..32`) carry ~10x more `G^T G` energy and yank `Q` back, confining `cohrot` to ranks `~1..48`. Candidates: down-weighting `Q_perp` scout candidates by `||W v||` (cheap via `W V`, targeting `W`'s bulk where 82–96% of persistent `G_perp` sits), or an explicit explorer budget decoupled from `G^T G Q`'s edge pull until its moment finishes striding.
4. **Smooth momentum shedding on fast turns (`M (Q^T Q_+)` vs `M R_s`):** Parallel transport `M <- M R_s` carries 100% of `u_old`'s momentum onto an orthogonal `v_new` during rapid exploration (`pow05` up to `0.5 rad` or `cohrot`). Exact ambient projection `M <- M (Q^T Q_+)` contracts each plane by `cos(theta_j)` (`0.99995` on striding `0.01 rad` planes, smooth decay on fast-turning planes) with zero reset and full basis invariance.

## The goal

Two aims (user, 2026-11-13), the second the crucial one:

1. Can what this repo has learned break the wall the paper below ends at?
2. Can both sets of insight be used to make the frame's rank evolve faster?

The underlying problem, the user's *subspace evolution problem*: how to get the
tracker to explore the full-rank space, which is hard when activations cluster.

## Source

Eyler et al., "Stuck in a Loop: Runaway credit ratcheting in attention
matrices", 2026-09-09, https://hyperstition.cc/stuck-in-a-loop (read
2026-11-13). Motivation, not evidence: it says nothing on weight-gradient
rank, on optimizers past plain gradient descent, or on activations; every link
to the frame below is ours.

- For one head, `y_i = sum_j a_ij v_j`. The value gradient per key is
  `a_ij delta_i`; the query gradient is `(1/sqrt d) sum_j a_ij [delta_i .
  (v_j - y_i)] k_j`. Every term carries `a_ij`, so a key at attention `eps`
  gets `eps` of the signal however useful it is ("softmax deadlock"). No key
  gradient is given.
- Jacobian `dy_i/dq_i`, 128x128, Qwen2.5-1.5B, head 0 of layers 2, 14, 26, 56
  sequences: the text says 99% of tokens under effective rank 10 on the squared
  spectrum; its table's medians are 10.94 / 3.23 / 13.28 under a row labelled
  "normalized sigma". Unreconciled.
- Lock-in: attention at step 1k is closer to its own step-10k state than two
  runs' ends are to each other. No metric, model or seed count named.
- NATQ: each query's gradient preconditioned by the damped inverse Fisher of
  its attention row, then rescaled to its original norm; query gradient only.
  124M model, 5k steps: attention entropy 3.75 -> 4.69 nats, validation loss
  worse (a plot; 0.035-0.110 nats excess by group). No code.

## Three gates of one shape

Each scales a direction's learning signal by how much the model already uses
it.

1. **The softmax gate** (the paper's), inside attention: a key's signal is
   scaled by its attention weight.
2. **The activation gate**, the model's: a Linear's gradient is `delta^T X`, so
   its input side lies in the span of the batch's activations. Where no
   activation is, there is no gradient, even if one would improve the model
   (user). No optimizer sees past it.
3. **The frame gate**, the optimizer's: the step uses `Z = G Q` only, and the
   frame turns along the horizontal part of `G^T G Q`, toward what the batch's
   gradient couples to the frame, ranked by energy. A frame is selected; tails
   are not cut, but they are seen by the tracker alone.

What this repo knows that bears on them:

- **Polar after aggregation is the placement that works** (many variants
  tried; SPEC step 5). NATQ whitens per query, before any sum, and loses. "A
  healthy polar output can hide a sick input" (SPEC): equalizing cannot recover
  what fell under the noise before it.
- **Inside the frame nothing is rich-get-richer.** The moment blends
  `Z/||Z||` and the step is its unit polar factor, so an admitted low-energy
  direction steps at full length. Energy decides admission only.
- **Following energy is natural under noise** (user): the gradient is already
  very noisy, and high energy is where noise is the smaller fraction. An
  admission rule that leaves energy has to pay for that.
- **A settled frame is not evidence of lock-in.** It orbits by design (FACTS,
  "The turn matters while the aim moves, and not once it has settled"), and low
  speed with low curve does not separate settled from starved
  (`docs/notes/2026-10-28-diagnostics-tiers-and-transport-reads.md`).
- **Side decides what the frame can filter.** A square `W_Q`/`W_K` resolves to
  the input side, so `Z` keeps its output side, where a change to the attention
  score gradient lands, whole; with `d_head_total < d_model` under `auto` the
  frame sits on the output side and would filter it. Check per role before
  reading tiny-dit's backward-temperature experiment.

## Questions

### X1. Archetype or detail: where does the gradient's energy lie?

*Hypothesis* (user, 2026-11-13, stated as a guess): there is a large gradient
where there are large activations, and there may be a core strong activation
line that carries no nuance. If the energy lies in that archetype, an
energy-ranked frame spends its planes on it; if it lies in the details, energy
is doing the right thing. Unknown which.

How to settle: undecided. First reads belong on the `G` path, where the real
residual is in hand; Molegrad's probe sketch is not a residual read.

### X2. Settled or starved?

For a frame that has stopped travelling: is there gradient outside it that
persists across steps and is never admitted, or only batch noise?
`1 - grad_capture^2` says how much lies outside; no read says whether it is the
same directions each step. ARCHIVE's parked E4 (an arrival sensor) is adjacent.

One number bears on it (FACTS, "The left aim's row weighting changes nothing"):
under `G`'s own aim the 48 residual writers turn 0.567 of their planes a step
against 0.972 on the input side, and a frame aimed by `delta^T delta Q` turns
all of them and holds as much of `G`.

A second (FACTS, "Output-side capture is low for rank on most writers"): a rank-`r` frame
could hold 0.87-0.94 of one step's gradient on either side, but one batch's best
frame holds only 0.42-0.46 of the next batch's on the output side, 0.69-0.81 on
the input side. Over 50 steps the output-side Gram has effective rank 91-269
against 5-15 on the input side, and its top `r` holds 0.48-0.72 of the energy.

How to settle: undecided. One candidate, unendorsed: at fixed weights, the
agreement of two half-batches on the leading directions of `G (I - Q Q^T)`,
against the same number for `Z`.

### X3. Is energy the right admission rule?

Only if X1 or X2 finds something energy keeps out: an archetype that fills the
frame, or a persistent residual that never enters. Open then: what else could
rank a direction, and what it costs in capture and in noise. No mechanism is
proposed.

### X4. Does aggregate-then-polar reach the paper's wall?

The paper's fix equalizes per query and fails. A polar step on the aggregated
`W_Q`/`W_K` update is the same intent at the placement that works here, and
UsuiTrack already takes it. *Hypothesis:* a buried key's pull, consistent over
tokens, forms a direction of the aggregate and gets a full-length step, if it
clears the noise and the frame admits it. Whether attention then spreads, or
locks in later, is unmeasured. It needs pretraining, so the lane is tiny-dit.

### X5. Does pretraining want every matrix on the input side?

Closed 2026-11-15 by the user's choice (ARCHIVE, "every matrix on the input side").

Raised 2026-11-15 (user). On LFM3's finetune the input side everywhere at full
`lr` leads target at every eval, 8.5e-3 at step 100 shrinking to 0.9e-3 at 500,
and pays 9e-3 of source (FACTS, "Residual writers on the input side"). The
finetune closure rests on that source cost; pretraining has none, and arrival
speed is what nanodit needs (user). The lead closes over the run, so it reads
as faster arrival; a 1.7B finetune at 500 steps motivates the question and does
not predict a small model's 6k pretrain. How to settle: nanodit's 6k run with
`side="right"` on every group against its baseline, `lr` 2e-3 (the user's
baseline, 2026-11-15; the tiny-dit session measured it 0.011 ahead of 4e-3 at
6k), with a 4e-3 pair beside it (tiny-dit, branch `arm/xside`).

First read (tiny-dit session, 2026-11-15; d768x12, 6k steps, seed 41, caption
eval loss, resolves ~3e-3; runs `/mnt/mars/ai/tiny-dit/runs/128_d768x12_6k*`):
at 2e-3 xside starts slower (+0.011 at 1k, +0.008 at 2k, +0.004 at 3k), is
level at 4k and 1.1e-3 ahead at 6k, within noise; at 4e-3 it is 8.9e-3 ahead
at 6k, behind at 1k, which reads as tolerating a too-hot `lr`. The opposite of
LFM's fast start. Its slope from 3k to 6k is steeper in both pairs (0.0252
against 0.0205 at 2e-3, 0.0188 against 0.0151 at 4e-3), so it is still gaining
when the run ends; one seed each.
Not run: an `lr` scaled by measured `bite` per module, which needs `bite` on
every matrix, not the three recorded writers.

## Candidates

### The twin: the frame as the moment's construction

Not adopted (2026-11-14). The moment aggregates `G Q` over steps and takes one
polar factor; today's frame instead orthonormalizes each batch's pull and
averages through small turns. The twin gives the frame the moment's order:

    a = G^T G Q / mean(diag(Q^T G^T G Q))
    Y = beta_f Y + (1 - beta_f) a
    Q = polar(rho Q + Y)

The polar factor comes from Newton-Schulz with one retraction after, which
reads as the Gram `eigh` does and leaves the frame within 1.5e-4 of
orthonormal (FACTS, "In replay under the diagonal aim, the twin's polar from
Newton-Schulz reads as `eigh`'s"; input side). Newton-Schulz alone leaves it up to 0.06 off
there (worst over the run, `k` 1). The earlier "Newton-Schulz leaves weak planes
up to 0.26 off orthonormal" (`f230e85`, setup not recorded) does not reproduce
for this shifted twin under the diagonal aim on the input side. `rho Q + Y` has its singular
values at or above `rho`, so it has no weak planes; the 0.26 may have come from
the unshifted `polar(Y)` or from aim `G` (unmeasured). It has no horizontal projection, no liveness floor, no
geodesic and no `eta`, and it takes the same action today's turn takes, so it
runs under Molegrad's Gram. It costs one fp32 frame-sized state per matrix.

What it buys (FACTS, "A warm frame matches an exact Gram EMA's"): arrival. On
the writers under `G`'s own aim it is at its plateau within 100 steps from a
fitted or a random frame. Readers tie except from a random start at `eta` 0.02,
and the diagonal aim ties. In loss it matches `eta` 0.05, ahead at step 100 and level from 300. Its
case is the deleted machinery and a first frame that stops mattering; over a
long run arrival matters little (user). Runner: `outputs/tools/twin_frame.py`.

## Dropped or elsewhere

- Turning less often, on fewer planes, or without the polar map, on the input
  side: dropped 2026-11-15 (FACTS, "Cutting the input side's turn"). The
  low-rank accumulator, the form that saves state, loses most. Hypothesis,
  unmeasured: each batch's tangent is large where that batch is idiosyncratic,
  what consecutive batches agree on sits in each one's tail, and truncating
  every step discards it before it can add up. A read: the agreement of
  consecutive tangents outside each one's top `p`.

- Frame rotation as a sensor for attention lock-in: withdrawn, it conflates
  frame evolution with q/k evolution.
- "Activation-side tracking explores worse because it is PCA of the inputs":
  withdrawn. Molegrad's right aim is weighted by `||delta_t||^2`.
- Consensus-gated boosting of buried keys (the paper's own rule): dropped by
  the user; a gate that requires agreement rewards redundancy, and the wish is
  diversity.
- Backward temperature on the attention score gradient, and Interleaved Head
  Attention as a priming device: tiny-dit's.
