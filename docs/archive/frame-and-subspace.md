# Archive: Frame Tracking, Subspace, Rank & Side

Closed questions on rank sizing/`FULL_SHARE`, tracked side, persistence vs energy aim, Oja/Grassmann tracker and `eta`, Molegrad aims, polar tangent, and Adafactor. Newest closures at the bottom.

---

## P1. CLOSED -- Adafactor is gone

**Answer: it was not needed, by either consumer.** Deleted from the release --
state, FLOPs, both `adafactor_*` constructor arguments, the two fused kernels
that carried it, and the `row_mute_fraction` diagnostic that existed to watch it.

Measured on LFM2.5-350M, rank 128, bs16 x seq1024, 1k steps, LR `2e-4`, one
variable apart across three arms: conditioning bought `0.0035` of target loss for
2.5% of walltime and 1.5% of matrix state. Removing it from the moment as well
was *better* than keeping it there once the aim read raw -- there was no
configuration in which conditioning the moment alone paid. (Numbers in wandb;
this file carries the reasoning.)

**The reason it is a good deletion is not the walltime.** The Oja action is
`(G^T G) B^T`, and a frame fitted on `G` **is** the leading eigenspace of
`G^T G`, so the action lands entirely inside the frame and the horizontal
residual is exactly zero (measured `3e-7`, numerical noise). Conditioning is a
congruence, not a similarity: it does not preserve eigenvectors, the frame stops
being the eigenspace of what the tangent sees, and a tangent survives on a
perfectly fitted frame (`1.08e-5`, 35x larger). **With Adafactor the tracker
could not converge at any step size** -- P2's plateau had a floor under it that
no schedule could reach. Without it, the tracker stops turning when the
gradient's principal subspace stops moving. That property is now locked in by
`test_a_fitted_frame_is_a_fixed_point_of_its_own_gradient`.

**Two readings that did not survive contact.** First, `tangent_concentration`
cannot be compared across these arms -- one measures the spectrum of the
conditioned gradient's tangent and the other of the raw gradient's, so the
observation "the flatter aim trains better" was comparing different quantities
and has been withdrawn. It remains a health metric *within* a configuration.
Second, Adafactor's contribution was real -- SNR weighting and a fuller spectrum,
which is why moment effective rank was historically its health proxy. The finding
is not that it did nothing. It is that the loss barely noticed.

**Confirmed on the image side.** A 2304-step Anima full finetune (2B DiT, rank
64, lr `1e-5`, wandb `7puon3ub`) ran clean on the deleted path: no failures, no
non-finite gradients, final checkpoint and 65 samples across 13 rounds. Judged on
the samples by the user, training is **subjectively better and more directional**
-- with Adafactor the model wandered more between sample rounds; without it, the
run pulls in one direction. That is the aim's fixed point showing up as image
quality rather than as a number, and it is the second model and second dtype to
agree.

**What this hands to P2.** The aim now converges, which is the property the step
rule needs and never had. The open question is no longer "does the aim need
conditioning" but **can an aim be designed that aims better on the raw gradient
than the conditioned one did** -- see P2's candidate and its trap.

*If a second moment turns out to be needed*, the shape is a projected one at
`[m,r]`, preconditioning where the update actually lives. Not a rescale of the
full matrix. That is a separate memory-versus-quality decision, not a
resurrection of this one.


---

## Rank, closed in four pieces

**A per-role rank table beats one global rank on both heads at equal budget.**
LFM bs16, 1k, seed 1: target `1.669330 -> 1.667302`, source `3.084276 ->
3.079098`, both clear of the floor, at +2.2% planes. Both heads improving is what
makes it a Pareto gain rather than a walk down P11's effective-LR axis, and
`tangent_participation` up 21% says what changed -- the tracker resolves a
better-conditioned subspace, which no learning rate buys. A global rank gives
attention roughly twice the rank its gradients can fill while starving the MLP by
a third.

**Role is the right grouping.** Per-matrix mean `live_fraction` is explained
73.6% by role, 58.4% by shape, 19.1% by depth. Role beats shape rather than
proxying for it: `k_proj` and `v_proj` are both (512,1024) and read `0.711`
against `0.429`.

**The live set saturates, and rank is a target/source dial.** At bs1 the live
count goes `31.2 -> 51.2 -> 60.2` across ranks 32/64/128 -- near-proportional to
64, saturating past it. **Effective planes are invariant to tracked rank**
(`1.50 / 1.55 / 1.57` across a 4x range): the aim carries about one and a half
planes whatever the frame's size. Rank does not change what the gradient offers,
only how many planes are positioned to see it. Filling the interior puts the
target optimum at `live_fraction` ~0.90 and the balanced setting at 0.95, which a
200-300 step diagnostic reads directly.

**The liveness floor is not load-bearing and cannot substitute for rank.** Swept
`LIVE_FLOOR_SIGMAS` over a 16x range in `eps` at two ranks: target spans `3.5e-4`
against a `3e-4` floor, and `participation` / `concentration` are invariant to
five decimals -- the control that says the knob changes the response to the aim
and not the aim. It stays at the derived `1.0`. r128 with the floor raised to
match r32's live count still loses to r32 by `4.3e-3`, and the two knobs move
churn in opposite directions, because muting a plane stops it rotating but leaves
its ballast in the update subspace.


---

## CLOSED -- tracking the residual-facing side, on loss, against its own geometry

The `side=right` arm captured 15% more gradient, spread the spectrum best of any
arm measured all session, and lost on **both** heads -- target by `8.2e-3`, 27x
the noise floor.

**Why, and it vindicates the original design.** The residual side is the axis
connected to the whole model, so it is harder to track: it moves, because
everything upstream and downstream moves it. The other side is more
self-contained and therefore more stable, which is exactly why it tracks better.
**Trackability and usefulness are anti-correlated here.** The optimizer should
track the side that is harder to track, because that is where the model's
coupling lives.

*A correction recorded because it was stated and is wrong.* It was argued that
tracking the larger side is structurally wasteful -- that a `[1024, r]` frame on
a (512,1024) matrix spans dimensions the gradient can never populate. False: the
frame is fitted, so Oja and the initial `eigh` place it inside the gradient's own
row space. What the side genuinely changes is frame memory and semantics.


---

## CLOSED -- the controller is as derived as it gets, and `eta` is calibratable

The programme was to remove fitted constants from the step rule, and it ran to
completion. The fitted `2.87` became a running peak, the running peak became a
fleet reading, and the floor became a derivation from `k`, `d` and `r`. The
ceiling is now computed every step as the fleet's effective aim rank over the
meter width -- `median participation * r / k = 0.1413` against a median observed
peak of `0.1495`, 6% apart -- so the gain is not a constant to fit. It also
*moves*, rising ~47% across a 1k run as participation grows, which is exactly
what a frozen acquisition-time peak cannot follow. The `[0,1]` clamp is
structural.

**What is left is one bare number, `eta = 0.01`, and it did not yield.** A
derived form would tie it to the signal the frame can resolve above batch
noise -- which the meter already measures as `excess` above `floor`, so the
derivation would be circular in the one place it needs not to be. Calibratable,
not derivable.

*The cliff that used to justify it is gone.* `eta = 0.02` once diverged one run
in two on a fixed seed, and "find the cliff, take half" was the honest reading of
that. The cause was the liveness bug -- the frame was turning dead planes on
rounding error. With the derived floor in place, `0.05` at bs1 runs 300 steps
clean. `eta` is now an ordinary tuning parameter with no stability wall under it;
see `PLAN.md` P2 lead 3.

**`k = 16` is a second gain on the same quantity and stays anyway.**
`agreement_ceiling x k` is flat within 7% across an eightfold sweep, and `k`
moves the turn scale 4.3x while moving target loss by less than the same-config
spread -- a redundancy of the same kind the fitted `2.87` was. The honest count
is one-and-a-half constants, not one. It is recorded as accepted rather than
resolved: nothing tried beat the shipped meter, and collapsing the pair would
buy tidiness rather than behaviour.


---

## CLOSED -- horizon does not break the tracker

The prediction was that a 300-step comparison favours fast trackers, so a
slower-net-travelling frame should pull ahead by 1k. It did not: the gap moved
the other way by `2.6e-4`, under the harness noise bar, and frozen `sigma`
saturates by step 200, so the geometric gap is bounded.

Longer runs answered the safety half rather than the value half. A 3600-step bs4
run and a 2304-step Anima finetune both hold: no degradation, no drift in the
suggested rank table across windows 2-12, frame motion settling normally. **The
aim is bad at small batch and stable there** -- at bs1/bs4 effective rank is ~1.5
planes and flat across three epochs, which is a property of the gradients at that
batch size rather than something training fixes or something that decays. Bad
aim, not deteriorating aim.


---

## CLOSED -- masking the update to the live planes is unnecessary

The arm was: rank is the subspace the update is orthogonalized in while the live
floor is only the subspace the turn acts on, so a muted plane still carries its
ballast in the update. If rank's whole advantage were "do not orthogonalize in
directions you cannot resolve", a fixed rank with a live-masked update should
recover low-rank behaviour without a rank decision.

The per-role rank table does that job directly and statically. Module liveness
barely moves over a run -- suggested ranks are identical across windows 2-12 of a
3600-step run -- so a dynamic mask would track a constant the table already
encodes, at the cost of a per-step branch on the update path. Not built.


---

## CLOSED -- Oja tracking beats a fresh eigendecomposition, and the arc was wrong

The redesign arc's centerpiece argued Oja is open-loop velocity control that
random-walks on noise, and that EIGH-aimed position control is strictly better.
The refit control measures the opposite on the current mechanism: a fresh
eigendecomposition mid-training is *worse* than the tracked frame, and the margin
is clearest with the orthogonalized tangent, where every plane turns by the same
angle rather than the leading plane's magnitude dominating the turn. Tracking
carries information a per-step refit throws away. Superseded, not pending.


---

## CLOSED -- dynamic rank, given up

The hoped-for shape was expand and reduce in one motion at a refit interval,
adding no new state or windows. It does not close on its own terms: new rows
initialized to zero or noise cannot be read for liveness, because the reading
needs a frame difference. And the static table removed the motive -- it is
identical across windows 2-12 of a 3600-step run, so a controller would be
tracking a constant while adding state, a window, and a failure mode.

*Recorded because it is cheap and someone will ask.* Pruning alone needs no
refit and does not reset the moment: rotate `Q -> QV` into the tangent eigenbasis
(orthogonal, so the subspace does not move), apply the same `V` to the moment,
truncate both. That rotation is what `transport_spin` measures and transport is
the identity in those coordinates. The decomposition is already computed every
basis update, so prune is free at any step; only *growing* needs new orthogonal
directions. `grad_to_moment_ratio` is invariant to the rotation and not to the
truncation, so it steps at each prune event.


---

## CLOSED -- the `min(m,n)/2` rank cap

Withdrawn 2026-11-16: see "DECIDED -- the full space at a quarter".

Two hard ceilings exist and neither is the halving. The frame is `[d, r]` with
orthonormal columns, so `r <= d` is linear algebra, not policy -- `r` can never
exceed the tracked side's dimension, whichever side that is. And the gradient has
rank at most `min(m, n)`, so directions past that can never be populated.

The `/2` is a third thing: **the residual must keep energy, or there is no
tangent to build.** Measured, the frame tolerates up to full rank minus one on
LFM. On Anima, `min(m, n)` failed -- the residual came out empty and `eigh` had
nothing to decompose. Half is the design point a subspace optimizer should sit
at anyway, with margin rather than at the edge of a failure it has already hit
once.

*It is much more forgiving now than when that failure happened,* because the
dead-plane masking fix removed the case where the tail was being decomposed on
rounding error. That does not argue for raising the cap; it argues that the cap
is no longer the only thing holding the run up.

*The remaining consequence is a measurement one,* not a design one: `r_cal` for a
calibration run is capped too, so a role whose calibrated rank approaches the cap
is reporting a lower bound. `PLAN.md` P13 item 3.


---

## CLOSED -- the aim does not ignore persistence; there is no persistence to ignore

**Answer: the projected gradient stream is white, and the moment is a variance
reducer rather than a persistence extractor.** P2 ran for two weeks on the
premise that the aim weights single-batch bursts over structure that repeats.
The premise is false at bs16 on LFM, and the measurement that killed it is
`moment_persistence`: the mean's share of the direction's energy, with the
incomplete-cancellation floor `w = sqrt((1-beta)/(1+beta))` of an independent
stream subtracted. It reads within `1e-3` of zero at `beta` `0.5`, `0.9` and
`0.99` -- windows of 2, 10 and 100 steps. There is no autocorrelation anywhere
in reach for a better integrator to extract.

**What the moment does instead.** Averaging `k` independent directions lifts the
signal fraction by `sqrt((1+beta)/(1-beta))` -- 4.4x at `0.9` -- while leaving
the *norm* indistinguishable from white, because a mean far too small to move
`||M||` is still the only component a thousand accumulated steps do not cancel.
That is why the norm read and the loss read disagreed, and why the early
conclusion drawn from the norm ("the memory holds nothing, delete it") was
wrong: removing the moment costs `1.8e-2` on target, 61x the floor.

| beta | target | source | note |
|---:|---:|---:|---|
| 0 | 1.685989 | 3.020878 | no averaging |
| 0.9 | 1.667731 | 3.080167 | optimum |
| 0.95 | 1.680874 | 3.115532 | |
| 0.99 | 1.761981 | 3.280230 | |

An interior optimum, and a bias-variance one: averaging buys signal fraction and
pays in staleness as the mean drifts under the moving parameters. **`beta` and
`lr` are one parameter with two names** -- halving the aggregate step cut
`0.99`'s penalty against `0.9` from `9.4e-2` to `1.6e-2`, sixfold, from nothing
but travelling less far per step. The optimum should therefore rise with noise
and fall with step size, which predicts a higher `beta` for Anima at bs4.

**Forgetting is displacement.** Source degrades monotonically in `beta` at
matched aggregate step, in every sweep run. Same path length, different net
distance: coherent motion goes somewhere, incoherent motion mills around.
Adaptation and forgetting are the same quantity read from two directions, so the
question is the exchange rate, and `0.9` buys target improvement at 6x the
efficiency of `0.95` while `0.99` pays source and gets nothing.

**Lead 1, the cross-covariance aim `G^T M`, is dead on this evidence.** It was
motivated by `E[G]^T E[G]` surviving while `Cov(G)` cancels. With the stream
white and `E[G]` at or below the noise level in frame coordinates, that target is
close to empty and the construction buys nothing for its matmul.

**Lead 2, the moment's frame rotation, is built and measured neutral.** It
corrects exactly what identity transport gets wrong -- the frame's in-span
rotation, dominated by bf16 rounding on the basis write at `5.6e-4` per update
against `9e-6` of genuine holonomy. It fires correctly and changes no loss:
`transport_spin` is `~9e-4` per step, and a beta sweep with the correction in
place still degrades monotonically above `0.9`. Kept because it is the coherent
thing to do with a moment in moving-frame coordinates, not for a loss delta.

**Lead 3, stochastic rounding on the moment, shipped with it and is likewise not
separable from it by loss.** It is load-bearing for a different reason: once the
polar map runs before the average, the moment's information lives in near
cancellations, which is exactly where round-to-nearest eats it.

**The ordering fix that came out of this, and why it is not a win.** The aim's
own fix -- orthogonalize, then integrate -- was applied to the update path:
`EMA(ortho(Z))` instead of `ortho(EMA(Z))`. It does what it claims. The raw
stream is mildly *anti*-correlated (4-6% above the white line, `grad_moment_cosine`
`-0.0166`); after the reorder it sits exactly on the white line (`-0.0026` at
matched step). But the loss cannot see it, at either step size:

| arm | target | source |
|---|---:|---:|
| `ortho(EMA(Z))`, the old order | 1.667731 | 3.080167 |
| `ortho(EMA(ortho(Z)))` | 1.668745 | 3.086352 |
| `EMA(ortho(Z))` | 1.669194 | 3.086723 |

**The analogy broke at one place: the update path already had a terminal polar
map and the aim never did.** A burst still dominates the old order's sum, but the
exit polar map flattens that sum's spectrum before it reaches the weights, so
the two orders nearly commute and only plane selection and signs survive the
difference. The reorder is kept for the scale invariance it creates (which
retired `grad_clip_norm`) and for making `moment_persistence` measurable at all
-- not for loss.

**And per-matrix step allocation is loss-invisible.** `EMA(ortho(Z))` scales each
matrix's step by its own agreement; the control re-orthogonalizes and discards
that. Their contested-step sizes differ 20x (5% versus 99.98% of an agreed step,
`test_a_contested_direction_takes_a_smaller_step_than_an_agreed_one`) and their
losses differ by `4.5e-4` at the hot step and `9.0e-4` at the calm one -- both at
or below floor, both mildly favouring *not* damping. Modules with noisy
directions should keep walking.


---

## CLOSED -- the agreement gain is removed; the turn is constant

The frame turned by `eta * s_t`, with `s_t` the top-`k` aim agreement less its
chance floor, divided by the fleet median attainable ceiling
`(sum lambda)^2 / (sum lambda^2 k)`. It is gone. Every live plane now turns by
`eta`, and nothing scales it.

**The correlation test that was going to condemn it was invalid.** The charge was
that the divisor's premise -- raw agreement scales with the aim's spread -- is
false, on `corr(excess, ceiling)` of `-0.164` and `-0.008` over runs 9 and 10
where the premise wanted `+1`. That expectation only holds if the true
persistence is constant. It is not: `excess` falls monotonically over a run while
the ceiling rises monotonically, so a *correct* normalizer with an
anti-correlated numerator lands near zero too. Run 11, in 400-step buckets:
ceiling `0.0783 -> 0.0819` (+4.6%) while excess `0.0447 -> 0.0387` (-13%). The
test cannot separate "the divisor is wrong" from "the divisor is right and
persistence is falling", and it was quoted as though it could.

**What removes it is the principle, which never needed the test.** The ceiling is
`effective_rank / k`, a magnitude functional, gating a step whose entire purpose
is that magnitude decides nothing -- the polar map exists to discard the tangent's
singular values, and the gate handed them back one step later. That objection is
independent of any correlation. `tangent_effective_planes` reading `1.46` is the
same trap from the other side: it is the aim's magnitude concentration, not the
count of planes that turn, which is the *live* count near `0.85 r`.

**And it did not deliver.** On Anima the gain annealed the turn 1.21x over 2100
steps (`turn_fraction` `0.571 -> 0.472`) against 3.2x on LFM at `k = 16`. Close
to inert on the lane that matters, convincing on the lane with a batch size 4x
larger. The honest reading is that it may work at a batch that gives contrast,
and that we cannot buy one here.

**The escape hatch was already closed.** Deriving the anchor instead of
remembering it collapses to the aim's two-lag autocorrelation, and that is
falsified above: the persistence *shape* is stationary (`excess2/excess1` ~ 0.81
throughout) while its level falls ~4x, so the ratio anneals nothing and lands
beside bare ortho. An anchor is structural. With no defensible anchor and no
sensor, a constant turn is the honest state.

**What went with it.** `AGREEMENT_PLANES`, the `[d,16]` bf16 buffer per matrix,
the fleet ceiling commit, and the `turn_fraction` / `agreement_ceiling`
diagnostics. Also the cold start: the first update's zero turn existed because
the meter had no history, and its stability justification -- `eigh` failing on a
full-magnitude first turn -- was separately fixed by masking dead planes, whose
real cause was `1/sigma` promoting rounding artifacts to unit-norm directions.
`test_every_live_plane_turns_by_exactly_eta` now asserts the chordal residual
equals `sin(eta)` rather than bounding it, which is the sharpest available
statement that no magnitude survives into the frame's motion.

**What stays open** is P19: the shape of the idea is still right -- a converged
frame orbits on batch noise and should stop turning -- and there is no sensor for
it.

**Kept on evidence, not only on principle** (2026-09-14). Run 13, on the
constant turn, read the lowest `tangent_concentration` (0.573), the highest
`tangent_live_fraction` (0.906) and the best `grad_capture` (0.748) of any Anima
run. Confounded with `k=4` and a larger table (`PLAN.md` B1), but the constant
turn is at least not in the way. The arrival question is parked (`PLAN.md` E4).


---

## CLOSED -- the energy aim is the right target

2026-09-28, closes E6 ("is there a better target than magnitude capture?").

The aim's expectation is `(G_bar^T G_bar + Cov) Q`, nearly all Cov once a model
trains, and the worry was that it tracks batch noise instead of signal. It does
not, in the sense that matters: the mean gradient lives inside the directions
where per-sample energy lives, and after 300 LFM steps its own subspace cannot
be estimated from 512 samples at all (signal 0.1-0.4% of a sample's energy,
split-half overlap ~0.2-0.3). Scored on held-out mean-gradient energy, the
energy frame beats the estimated signal frame in eight of nine roles, and its
lead widens with rank. The cross-covariance aim, which targets `G_bar^T G_bar`
alone, would chase exactly the unestimable part; it stays closed (lead 1 below).

What the read showed instead is a rank problem: roles that write the residual
stream need far more rank than liveness gave them (PLAN E2). Numbers in FACTS,
"The energy aim is the right target; the write roles lack rank". Not settled:
the read scores ideal eigenspaces, not the tracked `Q`.


---

## CLOSED -- the turn matters only while the aim moves

2026-09-28, closes E3 (`eta`, and whether it should be scheduled).

The frame's turn trades lag against noise, and at the old `0.01` lag dominated:
the energy aim is a low-variance target, so a larger turn follows the moving
aim without admitting much batch noise. `0.04` wins early on both lanes and is
flat to `0.08` on LFM. Once the aim settles, dropping the turn does nothing: a
settled frame orbits its aim at either `eta`, and the energy aim is steady
enough that the wider orbit costs no measurable capture. So the step depends
only on how far the aim can be trusted and how fast the model moves it; a
schedule would buy nothing a constant does not. `eta = 0.04`, constant (SPEC).
Not measured: whether fast early turns leave noise the later steps cannot fully
undo -- run 17's rougher early samples would fit it, and no loss read shows it.
Numbers in FACTS, "The turn matters while the aim moves".


---

## CLOSED -- rank is a fraction of the matrix's size

2026-09-28, closes E1 (the `live_fraction` target) and E2 (the sizing
estimator).

`rank_fraction` (default `0.1`) sizes every matrix at `c sqrt(mn)`, capped at
half its smaller side (SPEC). The calibrated table turned out to be that rule
for every role that reads the residual stream; the rule ties it at equal planes
and beats it on both heads at `0.095`, with no calibration run, so the rank
cannot go stale as the spectrum flattens and same-shape matrices still batch.
The table's advantage over a uniform rank was never mostly the subspace: rank
sets each matrix's share of the step through the polar factor's `sqrt(r)` norm,
and a uniform rank strips the MLP of it. Numbers in FACTS, "Rank is a fraction
of the matrix's size".

Withdrawn with it: the live-plane calibration (`RankCalibrator`, per-role rank
tables, `calibrate_rank`, the `rankcal/*` stream) and liveness as a sizing
target -- it ranks the arms backwards, and the batch size that moves it does not
move the table's edge. `tangent_live_fraction` stays as a read of how much of
the turn lands on signal. Also withdrawn: E2's proposal to size a table from a
fixed-weight capture read, which maximized capture and ignored the dead planes a
larger rank turns, and which no one could hand over. Not settled: the write
roles get two to five times the table's rank under the rule, and whether that
helps or merely costs is inside the `0.095` win, not separated from it. Anima's
own `c` is open (PLAN E7).


---

## CLOSED -- eta is 0.02

2026-10-03, closes E8. The geodesic step is `0.02` (SPEC). On LFM at 1k it
ties `0.04` on both losses, moves the frame half as far per update, and lags
only early: capture 0.750 against 0.760 after warmup, equal from step 600
(`FACTS.md`). The user read the curves as just as good and more stable.
Withdrawn: `0.04` as the shipped turn, chosen on the pre-liveness tracker
("the turn matters only while the aim moves", above). Not measured: whether
a smaller turn reduces noise in the weights, which loss cannot see (A2).


---

## CLOSED -- frames track from the streams: `X` weighted by `delta`'s token norms, and `delta`

PLAN S3 and S4, 2026-10-30 (FACTS, LFM3 lane). On the input side
`G^T G = X^T (delta delta^T) X`. `X` alone (`X^T X Q`) shares 81% of the
gradient frame's span, gives up 1.2-1.4 points of capture, and an arm aimed
from it reads the same eval as the standard arm. Keeping the diagonal of
`delta delta^T` -- each token's row of `X` weighted by `||delta_t||^2` -- lifts
the overlap to 0.93 and the capture to the gradient frame's own (0.775 against
0.776): the activations' frame differs from the gradient's because the loss
weighs tokens unevenly, and the weighting is that selection. The off-diagonal
(an agreement core through a second, output-side frame) adds nothing over the
diagonal; adding the norm-input gradient's Gram moves the frame away. On the
output side `delta^T delta Q` captures as much as `G` (0.547 against 0.541).

The user's choice: the weighted `X` frame is the input-side tracker, and it
carries S2. Capture, not overlap, decides between frames: the span a frame
lacks against the gradient frame is mostly the tracker following past noise.
Rows past the last supervised token have `delta_t = 0`, so the weighting also
does the mask S3 needed.

Withdrawn: S3's per-norm-site frame. Its case was that q/k/v and gate/up
share one `X`; their weights are their own `delta`'s, so the frame is per
matrix again.


---

## CLOSED -- the residual writers keep their output side, under either aim

PLAN S2, 2026-10-30 (FACTS, "Training without `dW`"). Tracking every matrix
from its input -- the 48 residual writers `w2`, `out_proj`, `o_proj` moved off
`delta` at the residual onto their own inputs, `w2`'s the 7680-wide gated
activations -- raises capture 0.703 -> 0.770, ties target at 500 steps and
forgets 9e-3 more source, behind at every eval and the same under the `G` aim
and the stream aim. It is the side, not the aim. This is the earlier closure
("tracking the residual-facing side") again on LFM3: more capture on the
writers buys no target and costs retention, there on target, here on source.

The user's choice: the residual-facing side stays, by the harness's
`resolve_tracked_side`. The input-only design was argued as purer, using `X`
and `delta` on principle; conceptually the two are a draw, since S2 serves
the output side with the same three leaves (exact `Z`, `delta^T delta Q`), so
the measured cost decides.


---

## CLOSED -- a live aim does not make a larger rank pay

PLAN S2, 2026-10-30 (FACTS, "Rank 0.1 against 0.05"). The stream aim pulls on
every plane, so it keeps 91% of the planes live at rank 0.1 where the `G` aim
keeps 59%. Doubling rank raises capture 0.70 -> 0.77 under both aims and
moves neither loss at 500 steps (6e-4 target, 1.6e-3 source across the four
arms). Liveness is not the binding constraint on this lane; rank 0.05 stays.
It is the third read of one pattern this day: capture bought by the side,
the residual writers or the rank does not reach the loss.


---

## CLOSED -- Molegrad's left aim stays `delta` alone

PLAN S3, 2026-11-13 (FACTS, "The left aim's row weighting changes nothing").
The left aim `delta^T delta Q` is not the mirror of the right aim: the token
diagonal of `G G^T` is `delta^T diag(||x_t||^2) delta Q`. Read as a shadow
beside it on LFM3, the weighted form holds 0.5500 of `G` against 0.5485 and
overlaps `G`'s frame 0.741 against 0.738, with every plane live under both.
The user's choice: the current shape stays, and SPEC says what it is and that
the weighting tracks the same frame.


---

## CLOSED -- the turn keeps `eigh`, one padded call

PLAN R2 and R3, 2026-11-13 (FACTS, "The turn's `eigh` is 20 ms"). The stacked
`eigh` with its Grams is 20 ms of a 3.9 s LFM3 step, and padding to the largest
rank costs nothing against per-rank stacks (20.1 against 21.2 ms). A
Newton-Schulz polar map of the tangent has no hard liveness floor, turns 0.98
of the planes against 0.845 and ends a third of a step from the `eigh` turn:
a different liveness rule for at most 0.5% of the step. Accepted by the user:
`eigh` stays, padded.


---

## CLOSED for finetuning -- the input side's writer step costs source by its direction

PLAN X5, 2026-11-15 (FACTS, "Residual writers on the input side"). Closed on
the finetune trade only: in pretraining there is no source to forget, and on
target alone the input side everywhere at full `lr` is ahead at every eval; X5
stays open there (PLAN). A second
read of "the residual writers keep their output side, under either aim"
(2026-10-30), now at a matched step. The input side holds more of a writer's
gradient (capture 0.770 against 0.704) and cuts the dimension consistently, but
its step is the archetype that source and target share: at fixed weights (two
steps, three writers) it works against source on every writer read, where the
output side's step is near orthogonal to it. Scaling the writers' `lr` by 0.6
and 0.35 for the input side's larger curvature never brings an arm under the
standard side's own `lr` line (2.9-8.7e-3 more source at matched target; at
0.35 behind on both losses), and `o_proj` alone at full `lr` forgets 2.2e-3
more for target within the floor. One seed, a two-point line, source at 500
only. The cost is the step's direction, as far as an `lr` scalar can match its
size. The user's lean of 2026-11-14, that the frame belongs on the input side
for writers too if the step can be matched, does not survive `lr` matching.
More capture is not better for the model here. **Reversed as a default,
2026-11-15** (below): the measurement stands, and the release takes the input
side anyway.


---

## DECIDED -- every matrix on the input side, by default

PLAN X5 and Group V, 2026-11-15 (user). The release's `side` defaults to
`right`, and the harness drops its residual-facing side table. On nanodit's 6k
pretrain the input side is level with the native sides at `lr` 2e-3 (1.1e-3
ahead at 6k, within noise; behind until 3k) and 8.9e-3 ahead at 4e-3, which
reads as tolerating a too-hot `lr` (tiny-dit, `docs/topics/subspace-evolution.md`,
X5). The user reads that as a wash. The finetune cost above stands: on LFM3 the
input side pays 3-9e-3 of source. The user takes that cost for one rule on every
matrix, the side where Molegrad's diagonal aim lives, which the fast step
builds on (`docs/topics/fast-step.md`). Withdraws: "for finetuning the residual
writers keep their output side" as guidance (PLAN X state, the
subspace-evolution topic's status); the measurement it rests on stands.


---

## DECIDED -- the full space at a quarter, and the half cap goes

PLAN X5, 2026-11-16 (user). A matrix whose rank rule reaches a quarter of its
short side steps in its full space, with no frame (SPEC "Coordinates"). The
rule is cost, not geometry: a frame at 1/8 of `d` already matches full rank in
pretraining (SubTrack's 128 of 1024, the user's account of the paper), so no shape needs the full space for quality; tracking
costs more wall time than the full space's polar at every short side up to 256
and against `r = s/4` at 768, though at 3.4x its GPU time, and loses both at
1024, the rule's edge (FACTS, "Full space wins wall time"). No bound on
`s` beyond the rank ceiling, which keeps sides past 1024 tracked; a bound at
256 was tried in the build and dropped as arbitrary (user): it left a 257-side
matrix tracking 256 planes. Withdraws "the `min(m,n)/2` rank cap" above and
parked E5: the cap's trigger was `eigh` on an empty residual, and nothing in the
tracker runs `eigh` now; its reason, a complement with energy for the frame to
move into, is the quarter's: a tracked rank is under `s/4`.


---

## DECIDED -- the full space at half (`FULL_SHARE = 2`) and `KERNEL_RANK = 96`

PLAN V2, 2026-12-05 (user, commit `49338e4`). Full space moves from `r >= s/4` to `r >= s/2` (`FULL_SHARE = 2`) and the single-CTA Triton Gram polar kernel is capped at `KERNEL_RANK = 96` (cuBLAS batched GEMM from `r = 128` up). End-to-end `UsuiTrack.step()` benchmarks across `olmicro-275m`, `olmicro-1.4b`, and `nanodit-d768x24` showed `FULL_SHARE = 4` flipping wide MLPs onto full-weight moments and `O(s^3)` full-Gram polars (2.2x slower and 1.76x more state on `olmicro-275m c=0.10`, 7.3x slower on `olmicro-1.4b` MLPs; FACTS, "V2 end-to-end `UsuiTrack.step()` benchmark"). Withdraws "the full space at a quarter" above.


---

## CLOSED -- persistence aim `G_t^T M_{t-1}` and Grassmann geodesic replace the energy aim and twin

PLAN X1, X2, X3, 2026-12-06 (shipped in `a80593d`, SPEC step 4 & "Molegrad"). Same-batch energy tracking (`G_t^T G_t Q`) has expectation `(E[G]^T E[G] + Cov(G)) Q`: batch variance squares into a permanent bias, and sharp valley walls where updates bounce back and forth carry huge gradient energy despite little net progress. On `elsa` 12L pretraining (`r=32`), `twin` locked onto `W`'s Marchenko-Pastur upper edge (`k = 32–37`, `in_Q = 0.85–0.89`, `drift -> 0.04`) while 82–96% of persistent `G_perp` (`cos(G_perp) = 0.52 -> 0.17`, top-8 overlap `0.58–0.62`) sat in `W`'s bulk (FACTS, "X2: Residual persistence, MP edge lock, NS geodesic & moment counter-pull").

Replacing `G^T G Q` with the cross-step persistence aim `A_t = G_o^T M_{t-1}` and stepping `Q` by a fixed Grassmann geodesic angle `TRACKER_ETA = 0.07` rad along `polar(H)` (`H = A_t - Q(Q^T A_t)`, `U_H` re-projected into `Q_perp`, exact `r x r` Gram `G_T` polar, `R_s = retract(Q^T Q_+)` retained for bf16 rounding):
- **Cancels `Cov(G)` variance bias** (`E[G_t^T M_{t-1}] = E[G]^T E[M_{t-1}]`) and **repels bouncing walls** (signed `<Z_t, M_{t-1}> < 0` steers `Q` off sharp walls into calm persistent bulk directions).
- **Eliminates `frame_moment` (`Y`) and `frame_moment_span` (`S`)**: `-29.4%` less matrix state VRAM (`42.3` vs `59.9 MiB` on `olmicro-275m`), zero `eigh`, zero power-law or `mprot` knobs (`alpha=0` beat `alpha=1` at every eval on `olmicro-275m` once `M_{t-1}` sat inside `A`).
- **Makes Molegrad exact and micro-batch accumulation exact**: `X^T (delta M_{t-1})` (right) and `delta^T (X M_{t-1})` (left) compute the exact `G^T M_{t-1}` without forming `G` or taking a token-diagonal approximation, and are linear in `G`.
- **Measured wins:** On `elsa` 12L (`r=32`), expanded `W`'s MP upper edge from `34/37` to `54/59`, beat `r=96` across steps 200–800, and finished at `.0173–.0175` vs `twin` `.0205`. On `olmicro-275m-base` (1k WSD, Molegrad ON), beat `twin` at `lr=2e-4` on both target (`2.2354` vs `2.2407`) and source (`3.1511` vs `3.1676`) at lower `grad_capture_probe` (`0.624` vs `0.770`), and unlocked 2x LR headroom: at `lr=4e-4` (where `twin` regressed to `2.2435` target / `3.2414` source), the shipped code hit `2.2311` (s1) / `2.2235` (s2) target (`2.2273` mean, `-0.0134` vs `twin 2e-4`) and `3.201–3.206` source.

Withdraws: "the energy aim is the right target", "the aim does not ignore persistence; there is no persistence to ignore", "frames track from the streams: `X` weighted by `delta`'s token norms, and `delta`", "Molegrad's left aim stays `delta` alone", and "the twin" as active tracker design.


---

## CLOSED -- random frame init retires `range_finder`, Molegrad probes removed, `Z / ||Z||_F` kept, and `release_matrix_grads` accumulates

PLAN R1, S1, V1, 2026-12-06 (`a3ca4ec`, `18a4a34`, and the S1 commit). Four follow-ups settled on top of the persistence-geodesic tracker:
- **R1 (`range_finder` retired):** Under `G_t^T M_{t-1}`, random orthonormal frames beat `range_finder` on `elsa` pretraining (`.0173` vs `.0175`) and tied within noise on `olmicro-275m` finetuning (`9gd2z9v7`: `2.2239` target, best p50 `2.1884`, source `3.1967` vs `retract1` `2.2235 / 2.1963 / 3.1920`, ahead at steps 200–300). Every tracked matrix now draws a random orthonormal frame at `add_param_group`; `fit`/`range_find`/`sketch`, `frame_init`, and ~60 lines of Molegrad fit hooks are deleted, so Molegrad never forms `G` on any step.
- **Molegrad probes (`PROBES = 16` / `grad_capture_probe`) removed:** High energy capture is not the tracking target under persistence + Muon, and the noisy 16-probe sketch cost `+9–13%` linear backward time on diagnostic runs. Non-finite detection stays intact via pre-sanitized `||Z||`.
- **V1 (`Z / ||Z||_F` kept):** Unnormalized `Z` (`z_raw`) slightly trailed `Z / ||Z||_F` on `elsa` after step 200 (`.0180` vs `.0177`) and on `olmicro-275m` (`z6sfiqq5`) tied target (`2.2231` vs `2.2235`) at `+0.010` worse source (`3.2020` vs `3.1920`) without burst protection; `z_softclip` also trailed (`.0182`) and added state.
- **S1 (`release_matrix_grads` accumulation):** With `Z = G_o Q` and `A = G_o^T M_{t-1}` both linear in `G`, multiple micro-batch backwards under `release_matrix_grads=True` accumulate directly into pending buffers identically to summing `G`.


---

## CLOSED -- smooth `eigh`-free post-polar alignment gate (`soft_raw`) prevents anti-tracking ejection

PLAN Group X follow-up, 2026-12-14 (shipped in `1174457`, SPEC steps 3, 6, 7). Under unit-polar steps, equilibrated curvature walls enter deterministic limit cycles whose endpoint correlation `E[ḡ_{t+1} u_t] = -(ηh/2) E[u^2] < 0` flips raw `G_t^T M_{t-1}` negative, causing anti-PCA ejection below random capture on noisy pretraining streams (`nanodit` plateau capture `0.188`, `ada_proj.1` SV1 `74.7%`). Conversely, `+1` sign alignment (`polar(M^T Z)` or lagged `polar(S_{t-1})`) locks onto bouncing walls and regresses `belief_train` (`+14%`), `olmicro-275m` (`+0.018` target / `+0.046` source), and `genome_train` (`+0.0056` NLL).

Adding a strictly lagged fp32 symmetric alignment EMA `S = EMA(sym((M_{t-1}/‖M‖)^T (Z_t/‖Z‖)))` rotated with the frame (`R_s^T S R_s`) and modulating `polar(H)` **post-polar** with the smooth, `eigh`-free, `O(r)`-equivariant speed matrix `D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})` (`s = S / max(‖S‖_F, 1e-30)`, `tau = 0.5 / r`, via `gram_polynomial(..., FOLLOW_SCHEDULE)`) in `T = Q + (V - Q(Q^T V))`, `V = H (C_H tan(eta) D)`:
- **Preserves post-polar wall shielding** (braked wall columns still claim `v_wall` inside `polar(H)`, pushing active columns orthogonal to quarantined walls — pre-polar `polar(H @ P)` lost `0.0098 -> 0.0109` on `belief_train`) and **un-whitened energy contrast** (whitened `S_cos` collapsed to `0.007` velocity correlation vs `0.30` for `S_raw`).
- **Needs zero `eigh`, zero binary column deletion, and zero extra `[d, r]` GEMMs** (`tan(eta) D` folds into `C_H`; CUDA `bmm(m^T, z, out_dtype=fp32)` computes `M^T Z` and free `tr(K)` `grad_moment_cosine` with zero extra `[b, p, r]` fp32 allocations).
- **Measured wins across all 4 regimes:** beats raw on `belief_train` (`0.0110` vs `0.0112`), sets an all-time record on `genome_train` (`3.7542` vs `3.7551` `eigh` / `3.7564` raw), beats binary `eigh` on `olmicro-275m` (`2.2645` vs `2.2656`, `+2.3%` faster), and beats binary `eigh` at all 6/6 checkpoints on `nanodit` (`1.22464 / 1.26808` vs `1.22558 / 1.26891`, `-0.00515 / -0.00467` vs raw, `ada_proj.1` SV1 `45.4%` vs `48.6%` / `74.7%`). AB2 Midpoint Aim (`P_t = (3 O_{t-1} - O_{t-2}) / 2`) is archived on local branch `arm/ab2` (`50cd86e`).


