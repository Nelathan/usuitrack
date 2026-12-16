# Usui Pass, 2:13 AM

Mountain pine. Hot brakes. Unburned fuel hanging blue in the cold air.

At the foot of the pass, a shopkeeper sets a tray of tofu into the passenger
well. Water touches the lip of every cup. At the summit, before dawn, every cup
must still be full.

The car is small. Naturally aspirated. No heroic power figure, no room for
ballast. Its advantage begins where the road bends.

The driver closes the door. On the dash, someone has written one word in pencil:

**UsuiTrack.**

---

## I. No ballast

Every kilogram stays for every corner.

A heavy Adam machine hauls two full-size notebooks for every matrix in the
engine: where the road has been and how violently it shook. Great instruments.
Terrible weight. On a single consumer card, the notebooks weigh more than the
car and crowd the road right out of memory.

UsuiTrack packs only the line and the speed along it:

```text
Q : [d, r]    the line through the pass
M : [p, r]    momentum carried on that line     (r << min(m, n))
```

And with **Molegrad**, the car doesn't even stop to weigh the whole road (`G`).
It reads the steering angle and the throttle straight off the tires and drives
on.

---

## II. Don't chase the gravel

Novices stare at whichever tire is screaming loudest (`G^T G`).

On a rough mountain road, the loudest wheel is usually hitting gravel or
bouncing off a sharp curb. Chase today's noise squared and the chassis locks
onto the chatter while the real apex slips past outside the frame.

UsuiTrack asks a quieter question: *where does the road right now agree with the
line I was already carrying?*

```text
A_t = G_t^T M_{t-1}
```

Random gravel has no memory from the corner before, so it cancels out. And
when a tire starts chattering against a sharp guardrail, the sign flips — a
smooth post-polar damper holds that wheel calm instead of bouncing it across
into the ditch, while every clean persistent line still turns at full speed.

No clippers, no bump stops, no second moment bolted to the roof. Every batch
gets normalized to one unit of voice before it touches the wheel, so one pothole
cannot hijack a hundred clean corners.

---

## III. Drift without braking

The expensive habit is braking between hairpins.

Turn the frame, lift your momentum back into ambient space, and re-project it
onto the new heading. Every rotating plane charges a cosine toll. You bled
your speed just to point the nose, and now you're asking a small engine to
rebuild it from scratch.

The Grassmann geodesic turns the frame smoothly along the damped polar tangent —
snapping quickly when the road lines up and easing into a quiet cruise once the
chassis settles — closed by a clean two-step `r x r` retraction. And momentum
never leaves the chassis:

```text
Q_+ = follow(Q, A)          # turn the frame off bouncing walls
M_+ = M R_s                 # carry speed through the slide, no cosine toll
```

One tiny rotation `R_s` takes out the bf16 twist. The frame turns; the velocity
survives.

Four wet cups. Not a ripple over the rim.

---

## IV. Dawn on the ridge

Inside the thin frame, the moment has direction, not balance. Tall matrices
load one axle harder than the other by shape alone.

First comes **Aurora**, the limited-slip differential, balancing the rows so no
single axle hogs the torque. Then **Newton-Schulz**, a five-gear close-ratio
box on the short-side Gram, turning raw torque into pure orthogonal geometry
with no heavy SVD in the trunk.

Finally, the write matches the chassis: by default (`max_norm=None`), every
module steps by the same fraction of its own weight (`lr = ||dW|| / ||W||`), or
against a fixed ceiling radius `max_norm` when growing from scratch. In bf16, a
clean step is often a fraction of a single ulp. Round-to-nearest would throw the
whole run in the ditch, so the write rolls stochastic dice and lands the exact
expectation without stalling.

Biases, norms, and embeddings ride behind in an ordinary support van called
**StochasticAdamW**. They don't need mountain folklore; they need boring
semantics that arrive on time.

```text
random frame          starts clean; Molegrad never builds G
unit projection       one pothole never owns the memory
persistence aim       G_t^T M_{t-1}: cancels chatter; smooth gate holds bouncing walls calm
Grassmann slide       turns smoothly with a damped, coherence-scaled `r x r` retraction
rotation transport    keeps speed through the corner
Aurora + NS           splits the torque and squares the geometry
angular write         matches the step to ||W|| or max_norm, rounded stochastically
```

---

## V. Usui

The pass is not a drag strip. It is a delivery route.

Target loss is the stopwatch. Source retention is the water in the cups. Reach
the summit fast after spilling everything you carried and you failed the job.
Keep every drop by crawling in first gear and you failed it more quietly.

The sign at the summit reads **碓氷**.

Say it aloud and another word answers: **薄い**. *Usui. Thin.*

The useful gradient lives in a sliver of the space it is written in. Finding
that sliver once is compression. Following it as the road bends is tracking.
Turning the frame without spilling momentum is the slide.

Far below, headlights enter the last hairpin. The engine stays on song. For an
instant the nose points toward the valley while every force still carries the
car up the mountain.

The basis turns.

The moment holds.

The tofu arrives fresh.
