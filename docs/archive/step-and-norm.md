# Archive: Step Rules, Weight Norm, Schedules & LR

Closed questions on step scaling, weight-norm control, MuonGS, moment ordering, `beta`/caution, LR schedules, and LR controllers. Newest closures at the bottom.

---

## CLOSED -- the Muon aspect factor is not double duty with the rank table

*Superseded 2026-10-01 on branch `trust-ratio`:* the aspect factor is gone; the
step is sized against `||W||` (`SPEC.md` step 8, `PLAN.md` D5). This closure
compared scale rules read from shape; it did not test one read from the weight.

Three scale rules at matched effective step (`update_to_param_ratio` ~`1.64e-4`),
LFM bs16, 300 steps: shipped `muon` `sqrt(max(1, rows/cols))` reads
`1.7062 / 3.0424`, `unit` `1.0` reads `1.7095 / 3.0509`, `fullrank`
`sqrt(min(m,n)/r)` reads `1.7118 / 3.0504`. `muon` wins **both** heads. A first
pass at one LR only measured the effective-step curve and had to be redone -- the
losses tracked P11's axis, not the scale shape.

**Orthogonal levers.** The table sets which subspace and how many directions; it
is the table, not the scale, that moves `live_fraction` and `participation` (the
geometry panel is flat across all five arms, so the scale rule is a pure
step-size *distribution* lever). The aspect factor sets how hard the fan-out roles
push. The `[m,n]`-shape formula transfers to the subspace intact -- the update is
still an `R^n -> R^m` map. *Caveat:* in LFM2's MLP role and shape are collinear,
so this cannot separate "boost fan-out shapes" from "boost up/gate roles".

The dispatch behind it is also gone: one `_orthogonalize_update(update, scale)`
that `torch.compile` wraps, so the compiled and eager paths cannot disagree --
they previously did, for any mode but `muon`, because the compiled kernel
hardcoded the muon scale and never read the constant.


---

## CLOSED -- the error distribution has to reach the gradient

2026-09-28, closes C1 (patch-equalized loss). The premise: the polar map discards
magnitude after the sum anyway, so giving every 2x2 latent patch the same error
norm before the sum should hand the optimizer a healthier spectrum at small
batch, where the loudest patches otherwise own the direction.

Run 16 (`patch_equalized_mse`, no timestep weight) against run 15 (MSE, weighted
timesteps), both `k=4`, 300 steps. The spectrum did not move after step 50. What
did move was early coherence: `micro_batch_agreement` 3.3e-3 against 1.9e-3 over
steps 0-49, with early peaks in `moment_persistence` and `grad_moment_cosine`,
all converged onto run 15 by ~225. The samples (user's read, matched steps)
decide it: run 16 moved *less* from base than run 15 on the warrior, bird and
ethereal prompts, and matched it where neither moved.

**Answer: where the error is must stay in the gradient.** The per-patch
magnitude is not noise the polar map would have discarded anyway -- it sets the
direction of the sum the polar map is then applied to. Equalizing gives a full
vote to low-error patches, which agree with each other and teach little, so
agreement rose while learning content fell. The two reads came apart, which is
also a caution for reading agreement as quality. (That mechanism is the agent's
reading of the result, not measured separately.) Loss stays MSE with weighted
timesteps; `patch_equalized_mse` is removed from ai-toolkit.


---

## CLOSED -- beta 0.98 with caution, unrescaled, is the default

*Superseded 2026-10-05 ("the moment averages gradients", below): the mask is
removed and the default beta is 0.95.*

2026-10-01, closes D4 on LFM. The release default is `beta 0.98` with a
cautious mask in frame coordinates and no `numel / kept` rescale (SPEC steps 5
and 8). Evidence (`FACTS.md`, "Beta buys target" and "Caution: where it
pays"):
- At a held step `beta 0.98` wins target over 0.9 and pays source; 0.995 lags.
  Source damage grows with `beta` at every step size: forgetting follows memory
  length.
- Caution's gain grows with `beta` at a matched step: none at 0.9, 0.006-0.007
  target at 0.98. Under caution the target optimum is 0.98; 0.95 and 0.99 lose.
- The rescale was a uniform lr multiplier on LFM (kept fraction equal across
  roles). Dropping it lets a matrix the batch disputes more step less, and at
  `7e-4` holds the best target at 0.013-0.017 better source.
- The moment does not substitute for batch: bs8 at equal tokens loses 0.012
  target, and raising `beta` to match bs16's sample memory loses more.

Withdrawn: `0.9` as "the measured optimum" of the variance-staleness trade
(it was measured at one lr, not at a held step); re-polaring the moment
(`REORTHOGONALIZE_MOMENT`, deleted: it trades target for source and fails at
twice the step); the rescale. Open on Anima, in PLAN D4.


---

## CLOSED -- the step is relative to the weight, with agreement inside

*Partly superseded 2026-10-05 ("the moment averages gradients", below): the
relative law stands; agreement no longer enters the step, which is `lr` itself.*

2026-10-03, closes D5. A matrix moves `lr x agreement x caution` of its
Frobenius norm per step (LAMB's trust ratio, SPEC step 8), replacing the Muon
aspect factor, the rank's `sqrt(r)` and the weight norm as accidental parts of
the step. Evidence (`FACTS.md`):
- LFM, matched fleet step: the law moves neither head beyond the replicate
  spread and flattens the per-role step from 2.1x to 1.02x. Outside and inside
  cannot separate there, since every role carries the same agreement.
- Anima run 21: the network's narrowest matrices, at 6.5x and 4.5x the bulk's
  relative step under the aspect rule, came to ~1x; non-AdaLN roles within 1.1x.
- Anima runs 24 and 25, matched fleet step, bs16: with agreement outside,
  fleet cosine crossed zero at ~60 against ~120 inside, in every role group,
  and AdaLN `linear_1` did not recover its cosine under the decay. Outside
  moved less in the samples; the user favours inside.

Agreement stays inside the step. The moment's norm already decides step size
in this design, and spending the step where the moment agrees keeps the
coherent modules coherent for longer at the same budget.

Left open, not reasons to reopen: a zero-norm matrix never moves; a relative
step compounds on a growing weight (moot in a finetune); the fallback's AdamW
step is not relative. Per-role `relative_step` was not logged, so why
outside's AdaLN cosine read lower early, while it gave AdaLN less step, is
unexplained.


---

## CLOSED -- the cautious mask reads the step's direction

*Superseded 2026-10-05 ("the moment averages gradients", below): the mask is
removed.*

2026-10-03, closes D8. The mask compares the moment's signs with `O_t`,
the polar direction the moment averages, not the raw projected gradient
(SPEC step 8). On LFM at 1k the two references tie on both losses
(`FACTS.md`); against `O_t`, `caution_kept` sits on its independence floor,
where against `Z_t` it read 0.009 under it, so the deficit was the
reference's and not a moment the batch fights. The user chose `O_t`: the
mask judges the moment in the space it is made of, and its kept fraction
gains a floor to read against. Withdrawn: the coordinate-wise descent
guarantee for `Z_t`; it now holds for `O_t`. The Anima reads 0.03-0.045
under the floor were taken against `Z_t`.


---

## CLOSED -- the cosine lr controller; progress wants a decaying lr

2026-10-04, closes the controller in D1. The user's controller scaled lr
below a ceiling by the fleet's vote, `sign(<O_t, M_{t-1}>)`, in four forms:
an integrator, a direct `exp` read, the EMA of the fraction of matrices the
batch confirms, and that EMA with an integral around one half. On LFM at 1k
(bs16, `beta 0.98`), against constant `6.2e-4` (1.659873 / 3.063877):

- Every form that decayed beat constant lr on target, by 4.1e-3 to 5.6e-3,
  2.5-3.5x the replicate's spread. Cosine falls through every run as the data
  is used up, so a constant lr is over-travel late. That is the lesson that
  stays: the schedule should decay (D1).
- None freed the ceiling. Source pays for travel at a hot lr while agreement
  is still positive, early and on the way down: ~0.02 at a `1.24e-3` ceiling
  (first two forms) and at `2e-3` (third and fourth), within noise only at
  `1e-3` (third form, 3.068637). The fourth form's integral brought a `2e-3`
  run's final lr to 6.1e-4, the hand-tuned value, and source did not move
  (3.0918 against the third form's 3.0924). Where the lr ends does not decide
  source; the path does.
- The confirmed fraction does fall when the run is hotter, but weakly: a
  doubled ceiling ran 1.56x hotter at the end.
- On Anima (run 26, second form, 5 epochs) the vote sat at -0.01 to -0.06
  from step ~100 to the end, and the `exp` read turned its noise into ±20% lr
  swings. Samples were very stable and barely changed (user).

Not merged. The code, the four forms and every arm's numbers are on branch
`cosine-controller` (`f9c50fd`, its `docs/FACTS.md`). Withdrawn: "a
controller holding cosine at zero would cut lr through a run" as a design;
the observation under it stands.


---

## CLOSED -- the moment averages gradients; one polar map, no mask, beta 0.95

2026-10-05, closes D7 and the ordering question under it. The moment averages
each projected gradient at unit Frobenius norm and the step is `polar(M_t)` at
unit size, `lr` of `||W||` (SPEC step 5, step 8, Decision 7). There is no
cautious mask and nothing scales the step by `||M||`. The defaults are `beta
0.95` and `lr 1e-4` under a linear decay to a fifth of the peak. Evidence
(`FACTS.md`, "Moment first"):
- On LFM at 1k the order does not decide target: under the same linear decay,
  two-seed means are 1.652809 (moment-first, 0.95) and 1.653093 (polar-first
  with the mask, 0.98); at a matched constant step they sit 2.1e-3 apart. The
  order is chosen for the estimate: the average of polar factors is not the
  polar factor of the average, and polar-first gave every noise plane of every
  batch full length where averaging first lets the batch's spectrum weight it.
- The decay is the gain: linear to 20% beat constant lr on target by 6.8e-3
  (polar-first) and 0.012 (moment-first).
- Beta 0.95 buys the source: under the decay it holds target against 0.98 and
  keeps 0.034 more source, where at a constant matched step it lost 6.8e-3
  target. Against the old default the new one keeps 0.028 more source; at
  0.98, one seed, moment-first forgot 7.8e-3 more than polar-first, so the gain
  is beta's.
- The mask went on principle, not on loss (user): before the polar map it
  bends the moment, against the unpolared `Z_t` it judges in the wrong space,
  and judging against `polar(Z_t)` costs a second Newton-Schulz per step.
  Scaling the step by `||M||` tied target and lost 0.015 source; the user cut
  it for a lean design and accepts a mild loss regression.
- On Anima, run 27 (polar-first, mean of this and the last polar where signs
  agree, beta 0.95) improved the samples (user). Moment-first at beta 0.95 is
  run 28.

Withdrawn: "magnitude as agreement" (the moment's norm setting the step);
agreement inside the step ("the step is relative to the weight", above, keeps
only the relative law); the cautious mask and `caution_kept` ("beta 0.98 with
caution", "the cautious mask reads the step's direction"); beta 0.98 as the
default; the "Already tried" entry on re-polaring the moment as a verdict on
this order (it was a second polar map over averaged polar factors).


---

## CLOSED -- moment-first at beta 0.95 holds on Anima, run 28

2026-10-28, closes D4. Run 28 (moment-first, beta 0.95, bs16, `rank_fraction
0.025`, peak relative step `1.3e-5`) read better than run 27 on the samples
(user): noticeable, not large, and converging steadily on one look. Loss did not
rank them and was not asked to.


---

## CLOSED -- `lr` does not transfer across sizes; LFM3 is the default at cosine `4e-5`

2026-10-28 to 30 (FACTS, both LFM lanes). `lr` is the relative step and
`relative_step` reads it on both models, but the dynamics it buys do not
transfer: at matched rank and lr, LFM3-1.7B's plateau `grad_moment_cosine`
turns negative a bin earlier than LFM2.5-350M's, so the larger model overshoots
at a lower lr. Capture and live fraction do not move with lr; on LFM3 rank 0.1
leaves the live fraction at 0.60, and 0.05 restores the 0.85 that 0.1 gives at
350M. Decay to 0.2 keeps the cosine positive where a constant lr turns it
negative; cosine against linear decay is unmeasured. The user's
defaults (2026-10-30), target first and retention welcome: LFM3 at cosine
`4e-5` to 0.2, rank 0.05 -- cosine `5e-5` measured best on target but ran hot
early; LFM2.5 keeps `1e-4` (7.5e-5 a candidate). The release `lr` default is
`4e-5`; the harness defaults to LFM3 and 500-step runs.
Later the same day the user moved the harness's standard arm to a constant
`4e-5` after warmup, evaluated every 100 steps: a run is then a prefix of any
longer one at its seed, which a decay spanning the run's own length breaks.
Constant `4e-5` at rank 0.05 was unmeasured when chosen.

Withdrawn: PLAN L1's prediction that one `lr` gives the same sign at both
sizes, and that capture and live fraction transfer at the same rank fraction.


---

## CLOSED -- the magnitude goes at `Z`

PLAN M1, 2026-10-30. The moment keeps blending `Z / ||Z||`; under S2 there is
no `G` to normalize. The user's reason: unit steps make the moment a rolling
average over geometry, resilient to loss spikes. Evidence: a 21x gradient
burst on LFM3 moved capture and liveness only in its window and steered by its
direction alone; the tracker is magnitude-free too (the tangent is divided by
its mean Rayleigh quotient). A supervised-token weight would move a step's
share by ~8%; not run.


---

## CLOSED -- a rank-deficient moment steps short, and that is left alone

Opened and closed 2026-10-31 (FACTS, "`relative_step` under `lr` on Anima").
A moment that fills `k` of `r` planes steps at `sqrt(k/r)` of `lr`; on Anima
that is the AdaLN pairs alone, a LoRA whose gradient is a batch of timestep
embeddings, and it sets the fleet `relative_step` at 0.83-0.89 `lr`. Noted and
ignored (user): every `Z` that matters is healthy. The only remedy would be to
freeze AdaLN or give it to the fallback, a trainer config, not the optimizer.
SPEC steps 7-8 and the `relative_step` read now say when the step is a unit.


---

## CLOSED -- MuonGS does not replace `norm_bounds`; keep `step_rule` (`trust`/`fixed`), `sqrt(r)`, and `norm_bounds`

PLAN Group N, 2026-12-11 (evaluated `arXiv:2610.37647`, *MuonGS: Pretraining LLMs with Relaxed Weight-Norm Control*, Glentis, Li & Hong 2026). Gram–Schmidt tangent projection `L_tilde = L - (<W, L> / ||W||^2) W` maps directly onto `write.py` (`alpha = 1 + s <W, L> / ||W||^2`, `sigma = s`, zero extra passes vs `norm_bounds`), matches MuonH (`norm_bounds=(R, R)`) to first order in `s`, and grows `||W_t||^2 = ||W_0||^2 + sum s_j^2 ||L_tilde_j||^2` monotonically (`O(sqrt(t))`, strictly non-shrinking). Four findings ruled out replacing `norm_bounds` (or adding GS to `trust`):

- **Zero-init and under-scale layers are actively sabotaged by pure GS:** On `elsa` 12L mixture pretraining (`d=256`, `rf=0.05 → r=32`, `beta=0.9`, `step_rule="fixed"`, modded-NanoGPT block with `0.50 * sqrt(fan_out)` readers and zero-init residual writers `attn_out`/`mlp_out`), `bounds` (`(None, sqrt(fan_out))`) finished `gap 0.0167 / b12 0.830 / pr12 19.4` at 1k (`lr=0.03`) and **`0.0108 / b12 0.875 / pr12 18.8 / sr (0.11, 0.12) / part (0.23, 0.24)`** at 3k, while `gs` lost across the entire `lr=0.02..0.06` 1k bracket (`0.0271–0.0294`, `pr12 28.9–31.5`, `b12 0.700–0.752`) and never recovered at 3k (`0.0148 / b12 0.855 / pr12 28.6 / sr (0.10, 0.10) / part (0.18, 0.20)`). Zero-init writers have strongly radial early gradients (`cos(W, L) = -0.78` @200, `-0.48` @400); projecting that radial component out discards ~60% of update energy, spins writers at 11× higher effective LR (`C_T 107` vs `9.8`), and forces norm growth via orthogonal bloat. Isolating readers alone (`gs_readers`, `0.0212`) showed under-scale `0.50x` init readers also overheat (`sr(qkv) 0.11 → 0.09`, `part 0.24 → 0.17`). With all matrices initialized at `1.0 * sqrt(fan_out)` (`fan_in`, exact MuonH vs MuonGS), `gs` tied `bounds` (`0.0177` vs `0.0171`, identical `sr (0.13, 0.11)` and `part (0.30, 0.27)`).
- **`sqrt(r)` in `fixed` is right, and makes GS quadratic growth asymmetric:** `fixed_scale = lr * sqrt(max(1, m/n) * r)` cancels `unit_polar`'s `1/sqrt(r)` so every active singular value takes Muon's exact spectral step. Because GS grows `||W||^2` quadratically in `s`, low-rank matrices grow `min(m, n) / r` slower than full-space ones (`4.8x–12x` slower on `nanodit` MLPs/`out` vs full-space `conv_weight`), implicitly annealing full-space effective LR much harder over 32k–320k steps.
- **Model gain contracts need hard ceilings:** `nanodit` omits post-norms on `out`, `conv_in`'s `c` gate, and `ada_blocks` so tokens/heads can abstain, relying on `norm_bounds=(None, sqrt(fan_out))` to cap gain; unbounded GS would drift those `2x–5.7x` over 32k–320k steps. Meanwhile, the paper's 7–15% overtraining win used 15% constant + 85% linear decay on full-rank Modded-NanoGPT (where `sqrt(t)` growth bends linear decay into a gentler effective-LR curve that WSD + cosine cooldown already controls directly).
- **`trust` and `fixed` stay separate, and `trust` skips GS:** Unifying `trust` and `fixed` via a norm floor breaks either small-RMS pretrained layers (`proj_out` on Anima's 7.4× RMS spread) or zero-init growth. Fine-tune drift under unbounded `trust` is already negligible (`+0.03%` on `olmicro-1.4b`, `+0.017%` over 14 epochs on Anima), not worth paying pass-1 `<W, L>` compute in `write.py` (`5.21 → 8.22 ms` on 27B MLP).


---

## CLOSED -- nGPT v4 per-vector ALR, horizon-bound schedules, and `k=1.0` mean-anchored bounded Aurora (`arXiv:2608.01284v4`)

2026-12-12 (measurements in `FACTS.md`, "nGPT v4 schedules and bounded Aurora"). Evaluated *Training nGPT* v4's per-vector Angular Learning Rates (ALR), convex schedules (`log15` and Tencent HY `1 - sqrt(r)` `msqrt`), and mean-anchored bounded Aurora (`D_ii = 1 / max(a_i, k * mean(a))`) on `elsa` 12L 5k pretraining and `olmicro-275m` packed 1k fine-tuning:

- **Per-vector ALR and pre-moment tangent projection do not port:** UsuiTrack `"trust"` already *is* a whole-matrix angular LR in radians (`||U||_F / ||W||_F ≈ lr rad`), handling fine-tuning's 8× matrix-to-matrix RMS spread without row-level hypersphere constraints (standard transformers carry learned gain in row norms; pre-moment tangent projection breaks Molegrad linearity and hits the same radial-suppression wall as MuonGS).
- **Convex schedules (`log15`, `msqrt`) win fixed-horizon runs but do not replace WSD:** On fixed-5k `elsa` 12L, `log15` cut final gap by `-35%` (`0.0069` vs `0.0107`) and tightened `pr12` (`25.8` vs `34.6`); on `olmicro-275m` packed 1k, `msqrt-8e4` strictly Pareto-dominated `log15-8e4` (`2.2610 / +0.2068`) and matched WSD target with `-0.0145` less source drift. Both schedules bake horizon `T` into the curve and cannot cleanly resume a stable plateau (`40k → 200k`), so WSD remains the pretraining default; `msqrt` is the preferred fixed-horizon fine-tune option if ever needed.
- **`k=1.0` mean-anchored bounded Aurora failed on real LLMs (superseded by the 2026-12-13 real-pretraining closure below):** Exact nGPT threshold `k=1.0` (`1 / max(a_i, mean(a))`) helped clean `elsa` (`0.0100`, `pr12 29.7`) but regressed `olmicro-275m` (`2.2628 / +0.2300` vs `2.2603 / +0.2213`) because `29–53×` pretrained moment row outliers pull `mean(a)` above ~65% of normal rows and disable Aurora on the active body.


---

## CLOSED -- Unified angular step and ceiling (`max_norm`) replaces `step_rule` (`trust`/`fixed`) and `norm_bounds`

PLAN Group N (N1/N2/N3), 2026-12-13 (shipped in `e4c0537`; measurements in `FACTS.md`, "Target-radius angular step (`target_rad`)"). Under the old `"fixed"` rule (`lr * sqrt(max(1, m/n) * r)`), step magnitude relative to target radius `R = sqrt(m)` scaled as `sqrt(r / min(m, n))` — creating a `4×` angular mismatch within models mixing full-space and tracked layers (`genome_train`: `kv` slammed `norm_ratio = 1.0` by step 250 while `q`/`o` lagged to step 1250–2500) and a `2.83×` mismatch when varying `rank_fraction` (`belief_train`: `full` overheated at `cos = -0.114` and finished worse than `r = 64`). Replacing both `step_rule` and `norm_bounds = (low, high)` with one scalar `max_norm: float | None = None`:

- **`max_norm = None` (default, fine-tuning):** steps by `lr · ||W||_F` unbounded (bit-identical to `"trust"`, zero extra state or clamp pass; fine-tune norm drift is negligible at `+0.017%..+0.29%`). Refuses zero-initialized matrices.
- **`max_norm = R` (pretraining, e.g. `sqrt(fan_out)`):** steps by `lr · R` and radially caps `||W||_F <= R` after each write (no real caller ever used a lower bound or pinning). Zero-init matrices move cleanly, every shape and rank grows to `R` in lockstep, and once `||W||_F = R` the update transitions continuously into `lr` rad on the sphere of radius `R`.
- **Measured on two architectures (`FACTS.md`):** On chunk-shuffled `genome_train` `v2` (`44.9M`, 3 rank tiers), `target_rad` formed a clean bowl at `θ = 0.006 rad` (`3.7564`, `-0.0036` vs `fixed 0.008`, best `ctx_gain = +0.0614`) with exact lockstep `norm_ratio` across `kv/q/mlp` (`@500: 0.763/0.731/0.760 → @1000: 0.994/0.964/0.978`). On `belief_train` (12L `d=256`), one fixed `θ = 0.00707 rad` held `norm_ratio` invariant across `r = 32 → 64 → 256` (`0.643/0.654/0.660` @500) and improved `gap` monotonically (`0.0112 → 0.0098 → 0.0071`, `-33%` vs `"fixed"` at `full`).


---

## CLOSED -- Bounded Aurora (`D_ii = 1 / max(a_i, k * mean(a))`); keep shipped hard Aurora (`k = 0.0`)

PLAN Group P, 2026-12-13 (measurements in `FACTS.md`, "Target-radius angular step (`target_rad`), real pretraining Aurora ablation & HarMax"). Measured at high SNR on real DNA pretraining (`genome_train` `v2`, `θ = 0.006 rad`, `max/mean = 2.1–8.0×`, `mlp_up/gate` `15–21% < 0.5·mean` carrying `1.8%` of `||M||_F^2`, `54–61% < 1.0·mean` carrying `21–40%` of energy):

- **Aurora clearly earns its keep on real pretraining:** dropping Aurora (`no_aurora`) lost `+0.0035` NLL (`3.7599` vs `3.7564`) and lowered `mpr` (`0.15 → 0.13`) and `sr/q`/`sr/mlp`.
- **`k = 1.0` loses on both real pretraining and LLM fine-tuning:** `+0.0017` NLL on `genome_train` `v2` (`3.7581`, halfway to `no_aurora`) and `+0.0025` target / `+0.0087` source on `olmicro-275m`, because rows in `[0.5, 1.0] * mean` are active features that benefit from row balancing (`elsa`'s `k = 1.0` win was an artifact of noiseless synthetic HMMs having dead bottom-half rows).
- **`k = 0.5` ties shipped `k = 0.0`:** zero regressions across all three lanes (`-0.0005` on `elsa`, `-0.0010/-0.0017` vs same-day `olmicro` within drift floor, plateau `-0.0013..-0.0023` on `genome_train` `v2`), but ties shipped `k = 0.0` to `0.0000` final (`3.7564` vs `3.7564`) with identical `sr/part/cos/mpr`. Keep shipped hard Aurora (`k = 0.0`) untouched in `usuitrack/polar.py`.
