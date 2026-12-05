# Subspace evolution

Topic doc for PLAN group X, opened 2026-11-13. It holds this line's questions,
framing and candidate reads; measured numbers go to FACTS, closures to ARCHIVE.

## Status (2026-12-05, late update)

- **X1, X2, and X3 answered together by the persistence aim `A = G_t^T M_{t-1}` (FACTS, "X2: Residual persistence, MP edge lock, NS geodesic & moment counter-pull"):**
  - **Audit shortcuts closed:** Removing `sym(Q^T a)` from the Grassmann horizontal projection (`H = A - Q(Q^T A)`), re-projecting `U_H = U_H - Q(Q^T U_H)`, using live fp32 `M_t`, and forming the exact `r x r` Gram `G_T = A_m^T(Q^T Q)A_m + s(A_m^T Q^T U_H + U_H^T Q A_m) + s^2(U_H^T U_H)` cut `max||Q^T U_H||` from `0.73` to `1e-7–5e-4`, `max||Q_new^T Q_new - I||` to `1e-4` (fp32) / `2e-3` (bf16), and `corr` in half (`3e-5` on `elsa`, `6e-4` on `olmicro`). Speed-matched `mprot` (`alpha=1, eta=0.05`) beats unprotected `nsgeo_raw_007` on `elsa` (`.0177` vs `.0189`) and `olmicro` (`2.2394` vs `2.2397`). On 16x noisier tiny batches (`bs=16`), `TRACKER_BETA=0.9` beats `0.0` (`@400 .1691` vs `.1710`). Molegrad diagonal-aim `h_rms` (`med 0.32`) transfers cleanly from `elsa` (`med 0.25`).
  - **Breakthrough — Cross-step persistence aim `A = G_t^T M_{t-1} = X^T (delta M_{t-1})`:** Because `M_{t-1}` is independent of batch `t`, `E[G_t^T M_{t-1}] = E[G]^T E[M_{t-1}]` has zero `Cov(G)` variance bias, and its sign actively repels `Q` off overshooting sharp walls (`<Z_t, M_{t-1}> < 0`) onto calm persistent bulk directions. It needs **zero extra state** (drops `Y`/`S`, ~1/3 less tracked state VRAM), is **exact under Molegrad** (`X^T (delta M_{t-1})`, no diagonal approximation or `||delta_t||^2` pass), and is **linear in `G`** (micro-batch accumulation is exact, addressing S1).
  - **Measured on `elsa` 12L (`r=32`):** `persist_pure` expanded `W`'s MP upper edge from `k = 34/37` to **`53.5/58.6`** (`in_Q = 0.35–0.37`, `pr12 = 20.8` matching `full`), crushed `r=96` across steps 200–800 (`.0691/.0681 -> .0315/.0310` on s1/s2 at `lr=2e-2`), reached **`.0173`** at `lr=3e-2`, and `persist_blend80` (`0.8 H_p + 0.2 H_e`) hit **`.0169`** at `2e-2` (beating `r=64` `twin` `.0171` at half the rank).
  - **Measured on `olmicro-275m-base` (1k WSD, Molegrad ON, seed 1):** At `lr=2e-4`, `persist_pure` beat `twin` by `-0.014` across the plateau and **`-0.0053` final** (`2.2354` vs `2.2407`) while **simultaneously improving source by `-0.0165`** (`3.1511` vs `3.1676`) at lower `grad_capture_probe` (`0.624` vs `0.770`). At `lr=4e-4` (where `twin` regressed to `2.2435` target / `3.2414` source), `persist_pure` dropped to **`2.2260`** (`-0.0147` vs `twin 2e-4`, `-0.0175` vs `twin 4e-4`) with `-0.0338` better source than `twin 4e-4` (`3.2076`).
  - **Open before shipping into `usuitrack/` (awaiting user review):** (1) Pure `G_t^T M_{t-1}` vs blended `0.8 H_p + 0.2 H_e` (`pure` wins `olmicro` target + source and removes the diagonal aim/extra pass; `blend80` won `elsa` `2e-2` cooldown `.0169`, while `pure` at `3e-2` hit `.0173`); (2) whether `mprot` (`alpha=1`) is still needed or redundant when `M_{t-1}` is already in `A = G_t^T M_{t-1}`; (3) 2nd seed on `olmicro-275m` + `pow05` / `h_rms` check under `A = G_t^T M_{t-1}` + noisy small-batch (`bs=16`) check for `G_t^T M_{t-1}` (where `M_{t-1}` already denoises `H` without `Y`); (4) `olmicro` `lr > 4e-4` upper bracket.
- **Earlier (2026-11-15):** On LFM3, from step ~200 the turn held what an exact Gram EMA's frame held; every matrix takes the input side by default (ARCHIVE, "every matrix on the input side"), closing X5.

## Closed audit items (2026-12-05)

1. **Speed & retraction confound on `mprot` — closed:** Clean single-NS `r x r` `geo_mprot_a1` (`alpha=1, eta=0.05`) beat speed- and retraction-matched `nsgeo_raw_007` (`alpha=0, eta=0.07`) on `elsa` (`.0177` vs `.0189`) and `olmicro` (`2.2394` vs `2.2397`).
2. **Molegrad `h_rms` calibration & 2nd seed — closed:** Molegrad plateau `h_rms` (`0.24 / 0.32 / 0.61`) matches `elsa` (`0.15 / 0.25 / 1.1`); `pow05` 2-seed `elsa` mean is `.01875` (`.0183 / .0192`).
3. **Raw-`H` numerics & single-NS `r x r` — closed:** Exact Grassmann `H = A - Q(Q^T A)` + `U_H` re-projection + exact `G_T` fixed the `0.73` skew leakage and `0.08` non-orthonormality bug; all invariants hold across `elsa` (including rank-16 layer-0 `qkv`) and all 80 `olmicro` bf16 matrices.
4. **Live fp32 `M_t` & partial-block indexing — closed** in the clean single-NS implementation.
5. **Post-fix mechanism probes & noisy-batch check — closed:** Re-probed `geo_mprot_a1`, `bi_cohrot8`, `bi_cohrot8_wrelief`, `persist_pure`, `persist_G_Mt`, and `persist_blend80`; verified `bs=16` noisy-batch tax on raw `G^T G Q` (`0.9` beat `0.0` by `-0.0019`).
6. **`cohrot` basis invariance & `ambient_shed` — tested:** Basis-invariant `M^T M` weak eigenbasis (`W_cur <- R_s^T W_cur`) expanded `edge k` (`34/37 -> 45/51`) and `ambient_shed` (`M Q^T Q_+`) improved `@1000` (`.0184 -> .0179`), but `G_t^T M_{t-1}` expanded `edge k` even further (`53.5/58.6`) with zero `Q_perp` probing and zero `eigh`.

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
