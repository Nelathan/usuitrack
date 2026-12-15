# Subspace evolution

Topic doc for PLAN group X, opened 2026-11-13. It holds this line's questions,
framing and candidate reads; measured numbers go to FACTS, closures to `docs/archive/`.

## Status (2026-12-14 — Persistence-aim anti-tracking audit & smooth `eigh`-free gate `soft_raw`, shipped `1174457`)

The open risk noted under `G_t^T M_{t-1}` (item 2 below: sign flips under negative `grad_moment_cosine`) was audited across four regimes (`belief_train`, `olmicro-275m`, `genome_train`, and `nanodit` 24L DiT), decomposed mathematically, and closed with the smooth `eigh`-free post-polar speed matrix `soft_raw` (`docs/archive/frame-and-subspace.md`, commit `1174457`):

### 1. The `{-1, 0, +1}` aim ladder is a quadrature rule on unit-polar limit cycles

Under unit-polar steps (`‖U_t‖ = 1` regardless of `‖M_t‖`), step length `η` does not shrink as `g → 0`. Even at infinite batch size (`σ = 0`), any mode whose weight reaches `~η` of a valley floor enters a deterministic limit cycle (curvature adapts to `h ~ 1/η` by progressive sharpening, so lowering `lr` across trainable values cannot flip `cos > 0`; only cooldown breaks it because `lr` drops faster than `h` re-sharpens). Expanding `E[w_{t+1}^2] = E[w_t^2]` for any stationary quadratic mode with noise-free gradient `ḡ` gives three exact quadrature identities:

| Statistic | Stationary wall | Behavior / Aim |
|---|---|---|
| Endpoint `E[ḡ_{t+1} u_t]` | `-(ηh/2) E[u²] < 0` | **Raw `G_t^T M_{t-1}` (`-1`)**: runs anti-PCA on every equilibrated mode, actively ejecting `Q` below random capture when `cos < 0`. |
| Trapezoid `½E[(ḡ_t + ḡ_{t+1}) u_t]` | **`0`** | **True neutral hold (`0`)**: vanishes identically on any stationary self-excited wall while staying positive on drift or externally driven modes. |
| Start `E[ḡ_t u_t]` | `+(ηh/2) E[u²] > 0` | **Same-batch `polar(M^T Z)` / lagged Oja `G_t^T Z_{t-1}` (`+1`)**: locks `Q` onto bouncing walls (lagged Oja stays positive whenever `ηh < (2β−1)/(2β)` of the stability edge, `44–49%` for `β ∈ [0.90, 0.98]`). |

### 2. Why `nanodit` splits from `olmicro-275m` / `belief_train` / `genome_train` (mode-local barrier)

- On **pretrained fine-tuning (`olmicro-275m`)** and well-conditioned **`belief_train` / `genome_train`**, stiff oscillating directions are genuinely "done" canyon walls; repelling (`-1`) or holding (`0`) lets `Q` spend its rank budget on softer unlearned directions, while `+1` alignment (`polar(M^T Z)` or lagged `polar(S_{t-1})`) regresses all three (`belief +14%`, `olmicro +0.018` target / `+0.046` source, `genome +0.0056` NLL).
- On **from-scratch `nanodit` (`d=768`, `r/p = 1/8`)**, a 300-step lag-autocorrelation and cross-batch trapezoid-work probe at step 5000 proves that the uncaptured layers (`qkv`, `10.out`, `conv_in`, `time_mlp`) have `DC = 0` (`C(40..160) ≈ 0`), ~10-step oscillation (`C(1) = +0.14..+0.41`, `C(5) = -0.09..-0.28`), and `W_trap ≈ 0` (`|t| <= 1.19`) — **statistically indistinguishable from self-excited walls**. Thus no mode-local sign law (including slow persistence or a trapezoid work gate) can capture `nanodit`'s walls while repelling `olmicro`'s.
- Yet raw `G_t^T M_{t-1}` hurts `nanodit` severely (`+0.012` HO, `cap = 0.188`, `0.10` on `qkv`, dumping load onto full-space `ada_proj.1` SV1 `74.7%`) because those ~10-step oscillations ride on the exact same narrow activation subspace `span(X)` that carries weak feature drift (~40× smaller per step than the bounce amplitude).

### 3. Why smooth post-polar `soft_raw` (`eigh`-free) beats binary `eigh`, pre-polar, whitened `S_cos`, and `ab2`

- **Post-polar wall shielding beats pre-polar (`polar(H) @ D` vs `polar(H @ D)`):** Inside `polar(H)`, braked wall columns still claim `v_wall` during orthogonalization, automatically projecting persistent columns orthogonal to quarantined walls before `D` brakes the wall columns. On `belief_train` (`0.00707 / 0.90`), post-polar exact `eigh` (`0.0098`) beat both pre-polar zero-`eigh` (`0.0105`) and pre-polar exact `eigh` (`0.0109`).
- **Why un-whitened `S_raw` beats whitened `S_cos` (`polar(M)^T polar(Z)`):** Real-spectrum sensor probes (`outputs/tools/aim_sensor_probe.py`) showed `S_cos` compresses high-energy bouncing walls down to noise modes (correlation with true capture velocity `0.007`, white-noise floor `0.97×`), stalling capture at `0.31`. Un-whitened `S_raw = EMA(sym((M/‖M‖)^T (Z/‖Z‖)))` preserves the energy contrast (`0.30` correlation, `1.46×` above noise floor).
- **Smooth `eigh`-free rational gate `soft_raw` (shipped `1174457`, SPEC step 6):** Normalize `s = S_{t-1} / max(‖S_{t-1}‖_F, 1e-30)`, set `tau = 0.5 / r`, and compute `D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})` via `gram_polynomial(..., FOLLOW_SCHEDULE)` in exact IEEE fp32 (`cond(s^2 + tau^2 I) <= 1 + 4 r^2`, `<= 5e-5` spectral error for `r <= 64` and `<= 4e-3` up to `r = 256`, zero `eigh`, exact scale invariance and `O(r)` gauge equivariance). Fold `tan(eta) * D` into `C_H` so `V = H (C_H tan(eta) D)` costs zero extra `[d, r]` GEMMs and retract `T = Q + (V - Q(Q^T V))` with 2-step Polar Express (`G_T` eigenvalues in `[1, sec^2(eta)]`).
- **Result across all 4 regimes (seed 1, `FACTS.md`):** `soft_raw` beats raw on `belief_train` (`0.0110` vs `0.0112`, `249s` vs `eigh` `271s`), sets an all-time record on `genome_train` (`3.7542` vs `3.7551` `eigh` / `3.7564` raw), beats `eigh` on `olmicro-275m` (`2.2645` vs `2.2656`, `+2.3%` faster), and beats `eigh` at all 6/6 checkpoints on `nanodit` (`1.22464` HO / `1.26808` LU vs `1.22558 / 1.26891`, `-0.00515 / -0.00467` vs raw, `ada_proj.1` SV1 `45.4%` vs `48.6%` `eigh` / `74.7%` raw, `+21.2 img/s` faster even before folding).
- **Dropped candidates:**
  - Binary `eigh` column deletion (`U_H @ P_+(S_{t-1})`): required `eigh` and hard-deleted near-zero modes; beaten by smooth `soft_raw` on 3 of 4 models (`genome`, `olmicro-275m`, `nanodit`).
  - AB2 Midpoint Aim (`P_t = (3 O_{t-1} - O_{t-2}) / 2`, preserved on branch `arm/ab2` `50cd86e`): cancels `1 - ρ_1` of endpoint bias with zero gate and shines on fine-tuning (`olmicro-275m 2.2620 / +0.2334`, `belief b12 0.875`), but trailed `soft_raw` on both pretrains (`genome 3.7557`, `belief 0.0113`) and on `nanodit` (`cap 0.718` vs `0.836`, `-21 img/s` from extra `unit_polar`).
  - Tikhonov-regularized `polar(H)` (`belief 0.0125`, damped weak drifting modes while leaving walls fast) and scalar brake (`belief 0.0126`, froze `spd = 0.001–0.002`).

## Status (2026-12-06 — X1, X2, X3 closed and shipped)

- **Shipped (`a80593d`, `390ac6f`; `docs/archive/frame-and-subspace.md`, "persistence aim `G_t^T M_{t-1}` and Grassmann geodesic replace the energy aim and twin"):**
  - Replaced `G^T G Q`, Molegrad's diagonal aim, and the `twin` `Y`/`S` buffers with the cross-step persistence aim `A_t = G_o^T M_{t-1}` (exact under Molegrad as `X^T (delta M_{t-1})` / `delta^T (X M_{t-1})`, linear in `G` for exact micro-batch accumulation) and a pure Grassmann geodesic step of `TRACKER_ETA = 0.07` rad (`H = A - Q(Q^T A)`, `U_H` re-projected into `Q_perp`, exact `r x r` `G_T` polar, `R_s = retract(Q^T Q_+)` retained for bf16 rounding).
  - Pre-ship ablations closed every remaining choice: dropping `mprot` (`alpha=0`) beat `alpha=1` at every eval on `olmicro-275m` (`2.2236` vs `2.2260`, `corr` cut in half `0.00034` vs `0.00081`); skipping `R_s` on bf16 cost `+0.0030` target / `+0.0048` source (`2.2290`), so `R_s` stays; `tan_pow05` hurt under `G_t^T M_{t-1}` (`.0185` vs `.0173`) because `tan_phi` rises on plateau as `Q` sweeps the bulk, so plain `TRACKER_ETA` needs no extra constants; `M_{t-1}` inside `G_t^T M_{t-1}` already denoises tiny `bs=16` batches without `Y`/`S`.
  - End-to-end validation directly on unmodified `usuitrack/` (`olmicro-275m-base`, 1k WSD, `lr=4e-4`, Molegrad ON): matrix state dropped **`59.9 -> 42.3 MiB`** (`-29.4%`), `0.536–0.537 s/step`, target `2.2311` (s1) / **`2.2235`** (s2) (mean **`2.2273`**, `-0.0134` vs `twin 2e-4` `2.2407`, `-0.0162` vs `twin 4e-4` `2.2435`), source `3.201–3.206` vs `twin 4e-4` `3.2414`; 205 tests passing.
- **Remaining open in Group X:** X4 (attention lock-in wall on tiny-dit pretraining) and X5 (per-module realized step on nanodit).
- **Earlier (2026-11-15):** Every matrix takes the input side by default (`docs/archive/frame-and-subspace.md`, "every matrix on the input side").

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
same directions each step. `docs/archive/legacy-plan-2026-10-28.md`'s parked E4 (an arrival sensor) is adjacent.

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

Closed 2026-11-15 by the user's choice (`docs/archive/frame-and-subspace.md`, "every matrix on the input side").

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
