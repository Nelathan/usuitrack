# Archive: Diagnostics, Telemetry & Burst Exposure

Closed questions on cheap diagnostics, the sigma hump, the agreement meter, and directional burst exposure. Newest closures at the bottom.

---

## P3. CLOSED -- the sigma hump was an Adafactor artifact, and Adafactor is gone

The hypothesis was that `sigma` rises to ~11 by step 100 and then anneals, with
the hump ending exactly at `1/(1 - adafactor_beta2) = 100`, which would make the
early inflation an artifact of the factored variance warming up. There is no
factored variance any more, so there is nothing left to verify and nothing that
would act on the answer. If a hump appears in the current tracker it is a new
observation about the current tracker, not this one.


---

## P4. CLOSED -- cheap diagnostics that plug into someone else's stack

`diagnostics_enabled` plus `pop_diagnostics()`: a plain dict of floats, no
trainer assumed, opt-in, one attribute read per accumulation site, measurements
on-device with the single host read at drain, so a drained point is the
interval's mean. Verified with CUDA sync debug mode -- five steps cost 25
synchronizing operations with telemetry off and 25 with it on. Both consumers are
wired. Metric table lives in `SPEC.md`.

What was deliberately not ported from the lab's set: `capture` (a weak proxy, and
measuring it on the raw gradient would cost an extra projection per matrix per
step), `aurora_erank` / `aurora_alignment` / the leverage statistics (cost, and
P1's reasons), and raw `update_norm`, demoted to `update_to_param_ratio` -- the
only form of it that ever said anything.


---

## CLOSED -- the agreement meter is shipped, not pending

An open lead read "agreement `cos(Z, M)` as a step-size input: instrumented and
understood but not used." That was stale about its own codebase. The top-`k`
agreement meter with the fleet gain is the shipped controller -- `scale =
clamp(excess / G, 0, 1)`, one yardstick for the fleet, so matrices that hold
their aim longer keep turning rather than having their differences normalized
away. Per-matrix ceilings were tried and are worse (see "Already tried").


---

## CLOSED -- the frame's exposure to a directional burst

The concern was real when it was written: the clip is a uniform rescale and the
Oja tangent is exactly invariant to it, so `grad_clip_norm` protects the
projected moment and nothing else. A gradient of perfectly ordinary size pointing
at a subspace one bad batch invented moved the frame as far as a good one,
because the turn's magnitude came from the tangent's spectrum and one loud
direction dominated it.

**The mechanism that fixed it is the shipped one.** The turn is a full-spectrum
rotation on the polar factor with the dead planes masked out: every live plane
turns by the same angle, so a burst enters as one plane among the live set rather
than as the thing setting the turn scale, and it averages out across steps. The
magnitude that used to let a single batch steer the frame is no longer in the
turn at all. Dead planes, which used to be turned on rounding error, do not turn.

*What is deliberately not defended against.* A directional error that
**persists** across batches is tracked, because that is the tracker working. The
guard is against a burst, not against the model's own gradients.

