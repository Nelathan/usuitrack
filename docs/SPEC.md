# UsuiTrack specification

Algorithmic and runtime contract for UsuiTrack. See [README.md](../README.md) for
results and usage.

## Read these traps first

- **Basis != subspace.** `Q` and `QH` span the same subspace, but coordinates in
  those frames differ.
- **Left is right on the transpose, not with renamed shapes.** Every frame
  operation orients the matrix so the frame sits on its columns (`G` for `right`,
  `G^T` for `left`) and derives once.
- **Overlap reprojection != parallel transport.** Reprojection preserves the
  least-squares part of a fixed ambient vector and shrinks energy by `cos(theta)`.
  UsuiTrack carries momentum with its moving frame via the orthogonal rotation of
  the stored overlap, preserving its singular spectrum.
- **A healthy polar output can hide a sick input.** Newton-Schulz restores
  semi-orthogonal scale even after weak directions have become noise-dominated.
- **A tracked side is a rule, not architecture.** `right` puts every frame on
  its matrix's input and `auto` on its shorter side; neither knows a
  transformer's residual-facing axis. A param group's `side` declares it where it
  matters.
- **`ndim in (2, 3)` is a shape gate, not the precondition.** Lookup tables pass
  the shape check and break the method, for reasons no numerical guard can see.
  See "Parameter eligibility".
- **Energy is not persistence.** Same-batch gradient energy `G^T G` squares batch
  noise (`E[G^T G] = E[G]^T E[G] + Cov(G)`) and pins the frame onto high-variance
  chatter and sharp curvature walls. Crossing today's gradient with yesterday's
  moment `G_t^T M_{t-1}` cancels batch variance, while the lagged smooth
  alignment gate `D = soft_gate(S_{t-1})` brakes oscillating walls toward hold
  rather than ejecting the frame into the gradient nullspace.

## Coordinates

Let a matrix parameter and gradient be

$$W,G\in\mathbb R^{m\times n},\qquad 1\le r\le\min(m,n).$$

A contiguous 3D parameter $W\in\mathbb R^{k\times m\times n}$ ($1 \le k \le 65535$)
is treated as $k$ independent $m\times n$ matrices stepped together in one block:
rank, side, polar map, step size, and `max_norm` apply per $m\times n$ slice,
and its state tensors carry the leading dimension $k$.

Rank is not configured per matrix. One model-wide `rank_fraction` `c`
(default `0.05`) sizes every matrix by its shape, with `s = min(m, n)` its
shorter side:

$$r_c=32\max\!\left(1,\ \operatorname{round}(c\sqrt{mn}/32)\right),\qquad
r=\begin{cases}s & 2r_c\ge s\\ r_c & \text{otherwise,}\end{cases}$$

halves rounding up. The step of 32 matches the CUDA polar and weight-write
kernels' tiles, so a rank between steps would pay for planes it does not track,
with no hard rank ceiling.

Rank sets the subspace rather than the step magnitude: every matrix steps by
`lr` radians of its radius (step 5), so `rank_fraction` chooses which directions
a matrix moves in and — wherever the moment fills its rank — never how far,
allowing `rank_fraction` to vary without retuning `lr`. Matrices of one shape
share one rank.

**The full space.** A matrix whose `r_c` reaches half its shorter side steps in
all of it, `r = s`, oriented to the shorter side regardless of `side`. It has no
frame: steps 6 and 7's frame rotation do not run, `Z = G_o` is the oriented
gradient itself, the moment is `[max(m, n), s]`, and step 5 writes `O` oriented
back with no lift. Half the shorter side sits near the memory crossover where
tracked state (`(m + n) r`) approaches full-space state (`m n`), catches narrow
projections (`s <= 64` at `r = 32`), and avoids flipping wide MLPs onto
full-weight moments and `O(s^3)` full-Gram polars. Every tracked rank is
strictly under half of `s` so the frame always has room to turn.

`Q:[d, r]`, `Q^T Q = I`, is an orthonormal frame on one side of the matrix, with
`d = n` for `right` and `d = m` for `left`. Orient the gradient so that side is
its columns, `G_o = G` (`right`) or `G^T` (`left`), `[p, d]`; then for both sides

$$\Pi_Q(G)=G_oQ:[p,r],\qquad \Lambda_Q(Z)=\text{orient}^{-1}(ZQ^\top):[m,n].$$

The moment lives in `[p, r]` and the frame in `[d, r]`. Every formula below is
written in the oriented coordinates (matching `right`); `left` is the transpose.

`side="right"` (default) tracks every matrix's input side. `side="auto"` tracks
the shorter side (`right` for `m >= n`), a shape heuristic rather than an
architectural choice. Any param group can set `"right"`, `"left"`, or `"auto"`
independently.

Every Gram, aim, and frame computation upcasts fp16/bf16 inputs to fp32 first.
Because the basis carries every future projection, half-precision rounding in
frame geometry would accumulate error across steps.

### Frame initialization

A matrix in its full space has no frame. Every subspace-tracked matrix draws its
initial frame `Q` when its param group is added, on the parameter's device (so
move the model to its target device before constructing the optimizer), as the QR
of a `[d, r]` Gaussian from a private per-device generator seeded at `0`. Draws
follow parameter order and never shift PyTorch's global RNG stream.

On the first nonzero step, `M_0 = 0` yields `A_1 = 0`, holding `Q` still while
step 3 populates `M_1`; the frame begins tracking from the next nonzero step on.
Because no first-step full-gradient fit runs, Molegrad never materializes `G` on
any step, and zero or non-finite early gradients require no special case.

## One matrix step

Every step executes in exact order below (phase one: steps 1–2; phase two: steps
3–7):

```text
raw gradient G
  1. sanitize G
  2. project Z = G_o Q and form persistence aim A = G_o^T M_{t-1}; release G
  3. accumulate projected EMA M_t of unit-norm Z / ||Z||_F and update symmetric alignment EMA S_t
  4. compute balanced polar direction O_t = unit_polar(M_t) (Aurora + 5-step NS)
  5. scale by ||W||_F (max_norm=None) or max_norm, lift through Q, write & cap W
  6. move frame Q -> Q_+ by coherence-scaled angle eta_t along polar(H) gated post-polar by D = soft_gate(S_{t-1})
  7. rotate M_t by R_s = retract(Q^T Q_+) and S_t by R_s^T S_t R_s; commit M_+ and S_+
```

The entire weight update reads one held frame `Q_t`. The frame moves only after
`W` is written, so no step lifts an update through a frame it did not measure in.

### 1. Sanitize

Replace each non-finite entry of `G` with zero. The incoming gradient's Frobenius
norm is measured before replacement for diagnostics and applied to nothing.

**There is no gradient clipping, because no consumer sees gradient magnitude.**
The frame's horizontal tangent is normalized by its Frobenius norm before
Newton-Schulz (step 6), so scaling `G` by any positive scalar leaves frame motion
unchanged. Step 3 normalizes each step's projected gradient to unit Frobenius
norm *before* blending into the EMA, so a per-step rescale cannot reach the
moment either. An outlier batch contributes one unit of weight like any other
step. Pinned by `test_the_update_is_invariant_to_gradient_scale`.

### 2. Project and aim

Using the held frame `Q_t` and the previous step's held moment `M_{t-1}: [p, r]`:

$$Z_t = \Pi_{Q_t}(G_t) = G_o Q_t \in \mathbb R^{p\times r},\qquad
A_t = G_o^\top M_{t-1} \in \mathbb R^{d\times r}.$$

A full-space matrix sets `Z_t = G_o` and `A_t = None`. Once `Z_t` and `A_t` are
formed, `G` is no longer needed and may be freed immediately.

**Why `G_t^T M_{t-1}` works (causal mechanism).** A tracker aimed at same-batch
gradient energy `G_t^T G_t Q` asks *"where is the gradient largest right now?"*
Because the same batch appears twice, its expectation is
`E[G_t^T G_t] Q = (E[G]^T E[G] + Cov(G)) Q`: batch noise squares into a permanent
positive bias, and sharp valley walls where updates bounce carry large gradient
energy despite making little net progress. The frame locks onto those high-variance
walls while quieter persistent directions in `Q_perp` are starved.

Crossing today's gradient with yesterday's moment asks *"where does today's
gradient agree with the recent persistent trend?"* Two causal consequences follow:

1. **Zero variance bias.** Because `M_{t-1}` depends only on previous batches, it
   is independent of batch `t`'s noise, so
   `E[G_t^T M_{t-1}] = E[G]^T E[M_{t-1}]`. Zero-mean batch chatter cancels in
   expectation instead of occupying slots in `Q`.
2. **Smooth braking on bouncing walls.** Under unit-polar steps, sharp valley
   walls that reach the stability edge oscillate across steps (`<Z_t, M_{t-1}> < 0`).
   Unmodulated `G_t^T M_{t-1}` runs anti-PCA on those modes and can eject `Q`
   below random capture on noisy pretraining streams. Step 6's lagged smooth
   alignment gate `D = soft_gate(S_{t-1})` brakes negative-alignment modes
   toward zero motion while keeping positive persistent modes moving at full
   speed — preventing both wall lock-in and anti-tracking ejection.

Because both `Z_t` and `A_t` are strictly linear in `G_o`, micro-batches
accumulate into the exact full-batch `Z` and `A` without holding `G`, and
Molegrad computes both identically from activations and output gradients
("Molegrad"). Moreover, `M_{t-1}` is already an EMA over `~1 / (1 - beta)` steps,
so the aim is denoised without keeping any ambient-sized frame-moment buffer; a
tracked matrix holds `frame`, `moment`, a scalar fp32 `ema_weight`, and an
`r x r` fp32 symmetric alignment matrix `alignment` (`S`).

### 3. Accumulate momentum

The moment integrates the projected gradient at unit Frobenius norm in fp32:

$$M_t = \beta M_{t-1} + (1 - \beta)\frac{Z_t}{\|Z_t\|_F},\qquad \beta = 0.95.$$

There is no EMA bias correction on the step direction: step 4's polar map
discards `M_t`'s overall scale, so an early moment steps as far as a warmed-up
one. Tracked matrices also maintain two small fp32 statistics:
- a scalar running EMA weight
  $w_t = \beta w_{t-1} + (1 - \beta)\,\mathbf{1}[\|Z_t\|_F > 0]$ ($w_0 = 0$) so
  step 6 can read bias-corrected moment coherence $\|M_t\|_F / w_t$; and
- an `r x r` symmetric mode-alignment EMA $S_t$ ($S_0 = 0$) tracking the
  normalized cross-step agreement between the held moment and incoming projected
  gradient:

$$K_t = \tfrac{1}{2}\!\left(\hat M_{t-1}^\top \hat Z_t + \hat Z_t^\top \hat M_{t-1}\right),\qquad
\hat M_{t-1} = \frac{M_{t-1}}{\|M_{t-1}\|_F},\quad \hat Z_t = \frac{Z_t}{\|Z_t\|_F},$$

$$S_t = \begin{cases}\beta S_{t-1} + (1 - \beta)\,K_t & \|M_{t-1}\|_F > 10^{-12}\text{ and }\|Z_t\|_F > 10^{-12},\\ S_{t-1} & \text{otherwise.}\end{cases}$$

Step 6 reads the strictly lagged $S_{t-1}$ before $K_t$ enters $S_t$, preserving
zero same-batch variance bias. Because $\operatorname{tr}(M_{t-1}^\top Z_t) = \langle Z_t, M_{t-1}\rangle$,
diagnostics also read `grad_moment_cosine` directly from $M_{t-1}^\top Z_t$
without a second pass over `[p, r]`.

**Average first, orthogonalize once.** A batch's singular spectrum carries signal:
strong planes align with the expected gradient while noise planes stay small.
Averaging before orthogonalizing keeps that weighting so `M_t` estimates the
expected gradient; orthogonalizing each batch before averaging would give every
batch's noise planes full length. Normalizing `Z_t` removes only the batch's
scalar magnitude so no single batch dominates the EMA.

**What the moment does.** On a noisy gradient stream the EMA reduces variance by
`sqrt((1 + beta) / (1 - beta))` (`6.2x` at `beta = 0.95`) at the cost of
staleness as weights travel. It does not replace batch size: a batch averages
samples at one parameter point, while the moment averages gradients from points
the run has already left. Higher `beta` increases staleness when travel is large,
so `beta` and the `lr` schedule interact directly.

### 4. Balanced polar direction

Two operations, applied in order and kept distinct by name. **Aurora leverage
balancing** is a diagonal row rescale that redistributes force across rows
without orthogonalizing. **Newton-Schulz orthogonalization** equalizes singular
values so step magnitude belongs to `lr` alone. UsuiTrack takes only the
rectangular direction map from Aurora, owning momentum, basis motion, scaling,
and `lr` itself.

For a rectangular moment `M_t`, orient it tall (`A:[p, q]`, `p >= q`), scale each
row to unit norm with `D_ii = 1 / max(||A_{i,:}||_2, 1e-7)`, and apply
Newton-Schulz:

$$P = \operatorname{NS}(DA),$$

transposed back (one balancing pass; the diagonal is not retained). Square
matrices skip balancing and run `NS(M_t)` directly.

`NS` divides by Frobenius norm, orients its input wide (`rows <= cols`), and
applies five per-step-tuned quintic Newton-Schulz iterations (see `README.md`,
"Credits"):

$$H_k = X_k X_k^\top,\qquad X_{k+1} = (a_k I + b_k H_k + c_k H_k^2) X_k$$

with

```text
k    a         b         c
0    4.0848   -6.8946    2.9270
1    3.9505   -6.3029    2.6377
2    3.7418   -5.5913    2.3037
3    2.8769   -3.1427    1.2046
4    2.8366   -3.0525    1.2012
```

Every iterate has the form `X_0 C_k` where `C_k` is a polynomial in the
short-side Gram `G = X_0^T X_0` (tall orientation). Tracking `M = C^T G C`, each
iteration updates `P = a I + b M + c M^2`, `C <- P C`, `M <- P^2 M`, because all
factors commute. Forming `G` and the closing product `X_0 C` are the only `O(p r^2)`
passes, and both run in exact IEEE fp32 (bypassing 10-bit TF32, whose rounding
can push tiny Gram eigenvalues negative and blow up the quintic polynomial). On
CUDA, the `r x r` loop (and step 6's 2-step Polar Express retraction) runs in
Triton (`usuitrack/gram.py`, `tf32x3` dots with exact diagonal symmetrization):
for `r <= 64`, one program per matrix holds `M`, `P`, and `C` in registers with
zero global scratch; for `r > 64`, multi-CTA upper-triangle symmetric tiles
fuse `P = a I + b M + c M^2` into the `M^2` epilogue and mirror across the
diagonal. Off CUDA, batched fp32 GEMMs run the same loop, verified equivalent
by tests.

The output is scaled by `1 / sqrt(r)` (`r = min(M_t.shape)`):

$$O_t = \frac{1}{\sqrt{r}}\,\operatorname{balanced\_polar}(M_t).$$

At five iterations the orthogonality residual is `~1e-2`. A moment that fills all
`r` planes produces `||O_t||_F = 1`; one that fills only `k < r` planes produces
`||O_t||_F ≈ sqrt(k / r)`, because five iterations leave near-zero singular
values near zero.

### 5. Scale, lift, and write

Every matrix steps by `lr` (`alpha`) radians of a Frobenius radius $R$ before
lifting back to parameter space (for full-space matrices, the lift is just
un-orienting `O_t`). A param group's `max_norm` (`float | None`, default `None`)
sets both the radius $R$ and the optional post-write ceiling per `[m, n]` matrix
(per slice for a 3D stack):

- **`max_norm = None` (default, fine-tuning / unbounded):** $R = \|W_{t-1}\|_F$
  (LAMB trust ratio taken on a unit direction):

  $$U_t = \|W_{t-1}\|_F\,\Lambda_{Q_t}(O_t),\qquad \frac{\|U_t\|_F}{\|W_{t-1}\|_F} = \|O_t\|_F,$$

  with no post-write clamp. Pretrained models often span a wide weight-RMS range
  across roles (e.g. `5–8×` between output projections and modulation layers),
  so scaling by `||W||_F` holds every module at the same angular step `lr` rad
  without extra state or norm-clamp passes. Because a zero weight (`||W||_F = 0`)
  would never move, `add_param_group` refuses any zero matrix when `max_norm` is
  `None`.
- **`max_norm = R` (`R > 0`, pretraining / bounded):** $R = \text{max\_norm}$:

  $$U_t = R\,\Lambda_{Q_t}(O_t),\qquad \|U_t\|_F = R\,\|O_t\|_F,$$

  followed by radial upper-capping onto the ball of radius $R$:

  $$\tilde W_t = W_{t-1} - \alpha U_t,\qquad
  W_t = \tilde W_t\,\frac{\min(\|\tilde W_t\|_F,\ R)}{\|\tilde W_t\|_F}.$$

  Zero-initialized layers move from their first nonzero gradient, every matrix
  shape and rank grows toward its ceiling `R` in lockstep (independent of
  `rank_fraction` and full-space vs. tracked placement), and once a matrix
  reaches `||W||_F = R` the update transitions continuously into `lr` rad on the
  sphere of radius `R`. There is no weight decay on matrices; `max_norm`
  controls weight norm directly. A write inside `[0, R]` is unchanged, and a
  zero write stays zero. `max_norm` is configuration, not checkpoint state
  (`load_state_dict` keeps the configured ceiling). Diagnostics read the update
  before capping.

**Rounding and CUDA write.** `W`, the lift, and the update accumulate in fp32 and
write back once: stochastically for bf16, round-to-nearest for fp16, exact for
fp32 (`usuitrack/stochastic.py`). Small relative updates sit well below a bf16
ulp, where round-to-nearest discards steps outright.

On CUDA, `usuitrack/write.py` executes the write as one two-pass Triton kernel
per block through a table of weight pointers (no stacking copy): the measure pass
computes `||W||^2` (and `<W, L>`, `||L||^2` when `max_norm` is set, giving the
cap factor from `||W - sL||^2 = ||W||^2 - 2s<W, L> + s^2||L||^2` without a third
pass); the write pass reads and writes `W` once, forming the lift `L` in
registers using native bf16/fp16 Tensor Core dots (fp32 accumulate) on
low-precision weights and TF32 on fp32 weights, and drawing
Philox rounding bits from a seed taken from torch's CUDA generator per block. Off
CUDA, eager PyTorch runs the same math and tests enforce equivalence.

Stochastic rounding preserves expectation at the cost of variance: a sub-ulp
update `u` moves by one ulp with probability `|u| / ulp`, producing a `sqrt(N)`
random walk of variance `N |u| ulp` per coordinate. At small `relative_step` on a
bf16 model, `||W_t - W_0||` therefore measures the rounding walk rather than
coherent learning until updates approach an ulp.

### 6. Move the frame

Full-space matrices have no frame and skip steps 6 and 7's rotation. For a
tracked matrix, extract the exact Grassmann horizontal component of the
persistence aim `A_t` (strictly orthogonal to `Q_t`) and normalize it to avoid
fp32 underflow on tiny gradients:

$$H_t = A_t - Q_t(Q_t^\top A_t),\qquad \hat H_t = \frac{H_t}{\max(\|H_t\|_F, 10^{-30})}.$$

Frame motion is zeroed whenever `||H_t||_F <= 1e-5 ||A_t||_F` (guarding both
`A_1 = 0` on step 1 and fp32 roundoff when `A_t` lies wholly inside `Q_t`).
The tangent polar $U_H = \hat H_t C_H$ uses `FOLLOW_SCHEDULE`: step 4's five
Newton-Schulz iterations plus one converged Polar Express retraction step
`(1.875, -1.25, 0.375)` on the exact IEEE fp32 `r x r` Gram $\hat H_t^\top \hat H_t$.

**Smooth post-polar alignment gate (`soft_gate`).** From the strictly lagged
symmetric alignment EMA $S_{t-1}$, form a smooth, `eigh`-free, $O(r)$-equivariant
speed matrix $D_{t-1} \in \mathbb R^{r\times r}$ with eigenvalues in $(0, 1)$
(or $0.5 I$ when $S_{t-1} = 0$):

$$s = \frac{S_{t-1}}{\max(\|S_{t-1}\|_F,\; 10^{-30})},\qquad \tau = \frac{0.5}{r},\qquad
D_{t-1} = \frac{1}{2}\!\left(I + s\,(s^2 + \tau^2 I)^{-1/2}\right),$$

computing $(s^2 + \tau^2 I)^{-1/2}$ via `gram_polynomial(..., FOLLOW_SCHEDULE)`
in exact IEEE fp32 (symmetrizing $s (s^2 + \tau^2 I)^{-1/2}$ before shifting).
Normalizing $S_{t-1}$ first makes $D_{t-1}$ scale-invariant at every rank and
bounds $\operatorname{cond}(s^2 + \tau^2 I) \le 1 + 4 r^2$, so `FOLLOW_SCHEDULE`
converges without eigendecomposition (`<= 5e-5` spectral error for `r <= 64`,
`<= 4e-3` up to `r = 256`, with benign shrinkage toward `0.5` at larger ranks).
Persistent modes ($\lambda(S_{t-1}) > 0$) approach speed `1`, oscillating walls
($\lambda(S_{t-1}) < 0$) brake smoothly toward `0`, and un-whitened $S_{t-1}$
keeps the energy contrast that separates real bouncing walls from noise modes.
Applying $D_{t-1}$ *after* `polar(H)` preserves **wall shielding**: inside
`polar(H)`, braked wall columns still claim their ambient direction during
orthogonalization, forcing active persistent columns orthogonal to quarantined
walls before $D_{t-1}$ damps the wall columns.

Size the Grassmann geodesic angle per matrix from the bias-corrected moment
coherence relative to the exact asymptotic white-noise floor of a unit-norm EMA,
$p_{\text{noise}} = (1 - \beta)/(1 + \beta)$:

$$m_{\text{coh}} = \operatorname{clamp}\!\left(\frac{\|M_t\|_F}{w_t},\; 0,\; 1\right),\qquad
\eta_t = \operatorname{clamp}\!\left(\eta_{\text{base}}\,\frac{m_{\text{coh}}}{\sqrt{p_{\text{noise}}}},\; \max=\eta_{\max}\right),$$

with $\eta_{\text{base}} = 0.07$ and $\eta_{\max} = 0.30$ radians. Because
`M_t` averages unit-norm projections `Z_t / ||Z_t||_F`, `m_coh` sits near `1`
whenever consecutive gradients align (random init or a regime shift) and settles
to `sqrt(p_noise)` once the optimizer reaches a noise-dominated plateau. Scaling
by `1 / sqrt(p_noise)` makes the cruise speed independent of `beta`: coherent
signal snaps `Q_t` onto the task subspace in ~10 steps instead of spending
50–100 steps lifting updates through random directions, while the plateau
automatically cruises calmly so the frame keeps rotating into shifting residual
gradients rather than stalling in a stale slice.

Fold $\tan(\eta_t)\,D_{t-1}$ into the `r x r` polar factor $C_H$ so the
modulated horizontal step costs one `[d, r] @ [r, r]` multiply, then re-project
into $Q_\perp$ (removing any in-span residual amplified on spiky or
rank-deficient `H_t`) and add $Q_t$:

$$V_t = \hat H_t\,\bigl(C_H\,(\tan(\eta_t)\,D_{t-1})\bigr),\qquad
T = Q_t + \bigl(V_t - Q_t(Q_t^\top V_t)\bigr) = V_t + Q_t\,(I - Q_t^\top V_t).$$

Because $D_{t-1}$ has eigenvalues in $[0, 1]$, every eigenvalue of the exact
IEEE fp32 Gram $G_T = T^\top T = I + \tan^2(\eta_t)\,D_{t-1}(U_\perp^\top U_\perp)D_{t-1}$
lies in $[1, \sec^2(\eta_t)]$ (`<= 1.096` at $\eta_{\max} = 0.30$) for both
full-rank and rank-deficient tangents. Two Polar Express retraction steps on
$G_T$ restore orthonormality to fp32 precision (for $\eta \le 0.45$) and correct
bf16 `Q_t` drift with no eigendecomposition and no host sync:

$$C_1 = P(G_T),\qquad C_T = C_1\,P(C_1^\top G_T C_1),\qquad P(G) = 1.875 I - 1.25 G + 0.375 G^2,$$
$$Q_+ = T C_T.$$

`Q_+` is stored round-to-nearest in the parameter dtype (stochastic rounding adds
in-span rotation drift). A matrix that receives no gradient on a step is skipped:
its frame, moment, `ema_weight`, `alignment`, and weight hold.

### 7. Transport and commit momentum

The moment and alignment matrix ride with the moving frame. In the shared
subspace, coordinates are transported onto `Q_+` by the orthogonal rotation of
the overlap between the held and newly stored frames:

$$M_+ = M_t R_s,\qquad S_+ = \tfrac{1}{2}\!\left(R_s^\top S_t R_s + (R_s^\top S_t R_s)^\top\right),\qquad R_s = \operatorname{retract}(Q_t^\top Q_+).$$

Only the orthogonal polar factor `R_s` is applied — never the raw overlap `Q_t^T Q_+`,
whose symmetric part would apply a principal-angle cosine contraction and bleed
momentum energy. Stored coordinates and singular values therefore pass through
the frame move unchanged.

For an exact fp32 horizontal step (`Q_t^T T = I`), `Q_t^T Q_+ = C_T` is symmetric
positive definite so `R_s = I` for any speed matrix `D`. Rounding `Q_+` into
bf16 breaks that symmetry and twists coordinates inside the span; `R_s` removes
that bf16 twist.

Because `M_t` must be blended in `Q_t`, used to write `W` through `Q_t`, and
rotated only once `Q_+` is stored, `M_t` stays fp32 from step 3 through step 7
and rounds into storage exactly once — stochastically in bf16 (so rotation
rounding does not accumulate a directional bias), round-to-nearest in other
dtypes. `S_+` is stored directly in fp32.

## Two-phase execution

Phase one (steps 1–2) consumes `G` and retains only rank-sized `Z_t`, `A_t`, and
the raw norm sentinel (`Prepared`). Phase two (steps 3–7) runs inside `step()`,
one block at a time, so no fp32 moment outlives its block. Neither the frame nor
the moment mutates before `step()`.

- **Default (`release_matrix_grads=False`):** Both phases run in `step()` on
  whatever gradient accumulated in `param.grad`.
- **Layerwise release (`release_matrix_grads=True`):** Each matrix registers a
  `register_post_accumulate_grad_hook` that runs phase one as soon as each
  micro-batch gradient finishes and sets `param.grad = None`. Because `Z_t` and
  `A_t` are linear in `G`, multiple micro-batch backwards sum into the pending
  `Prepared` buffers identically to summing `G` (`grad_capture` is omitted when
  multiple micro-batches accumulate, since `||sum G_i||` is unknown after each
  `G_i` is freed). Gradient clipping and gradient-norm logging in an external
  trainer see only fallback parameters. Full-space matrices retain `Z = G_o`,
  which is the same size as `G`.

If a training loop bails out before `step()` (e.g., an OOM retry), calling
`zero_grad()` clears pending prepared work and emits a warning with the dropped
count. Nothing needs rolling back.

## Blocks

Matrices in a param group with identical `(device, dtype, side, shape)` are
grouped in parameter order into blocks (`Block`), closing a block whenever adding
the next parameter would exceed `BLOCK_BYTES` (256 MiB estimated transient work)
or `BLOCK_MEMBERS` (65535 slices, matching CUDA's third grid axis). Each block
allocates one contiguous `[b, ...]` buffer per state tensor (`moment`, plus
`frame`, scalar fp32 `ema_weight`, and `[r, r]` fp32 `alignment` for tracked
blocks), and each parameter's `optimizer.state[param]` entry is a view into
that buffer.

Phase two runs as batched kernels over block buffers, so kernel launch count
scales with distinct matrix shapes rather than matrix count. Partial steps (where
only a subset of a block received gradients) gather active members and scatter
state back; untouched members hold their weights and state. Because batched
kernels sum in a different order than solo calls, fp32 results agree to `~1e-5`
relative rather than bitwise.

## Molegrad

`Molegrad(model, optimizer, *, custom=())` eliminates weight-gradient GEMMs for
all **subspace-tracked** matrices by freezing their weights for autograd and
producing `Z` and `A` directly from layer activations and output gradients. Every
tracked (`not full`) parameter in `optimizer` must be one of:

- `nn.Linear.weight` (optional 1D bias supported),
- `StackedLinear(k, in, out, bias=True).weight` — `k` independent linear maps
  sharing one input (`[..., in] -> [..., k, out]`, e.g., fused QKV or SwiGLU
  gate/up; its 2D `[k, out]` bias belongs in the fallback optimizer),
- `GroupedLinear(E, in, out).weight` — `E` independent linear maps over ragged
  token groups via `F.grouped_mm` (`[T, in], offs:[E] -> [T, out]`, e.g., MoE
  experts; bias-free), or
- a raw 3D `[k, out, in]` `nn.Parameter` passed via `custom=[...]` and called
  through `mole.stacked_linear(x, weight, bias=None)` or
  `mole.grouped_linear(x, weight, offs)` (preserving existing `state_dict` keys).

Full-space matrices (narrow linears and full-space 3D stacks such as grouped
convs) remain unwrapped on standard PyTorch autograd; calling
`mole.stacked_linear` or `mole.grouped_linear` on a full-space parameter
dispatches to standard autograd automatically.

With input `X:[T, n]` and output gradient `delta:[T, m]`, `G = delta^T X`. Each
wrapped backward emits exact `Z` and `A` as gradients on storage-free leaves
(batched `bmm` for `StackedLinear`, `F.grouped_mm` for `GroupedLinear`):

| | `right` | `left` |
|---|---|---|
| `Z` (step 2), exact | `delta^T (X Q)` | `X^T (delta Q)` |
| `A` (step 2), exact | `X^T (delta M)` | `delta^T (X M)` |

Both leaves are linear in `G` and include all cross-token terms with no
approximation, so micro-batch accumulation and multi-step trajectories match the
`G` path. Because `G` is never formed, `grad_capture` is omitted under Molegrad;
non-finite streams are detected from `Z`'s pre-sanitized norm and recorded in
`nonfinite_grads`.

**Runtime contract:**
- Held `Q` and `M` are read at backward time (not saved at forward), so
  activation checkpointing and in-place state updates stay exact.
- `step()` collects leaves directly; passing a `closure` to `step()` raises.
- `zero_grad()` clears unconsumed leaves with a warning; `load_state_dict()` clears them silently.
- Tracked weights never receive `weight.grad`; external gradient clippers,
  `GradScaler`, and grad-norm loggers see only unwrapped full-space and fallback
  parameters.
- Place the model on its target device and dtype before calling `Molegrad(...)`.
- Refused loudly rather than trained silently wrong: `nn.Embedding` weights (even
  if full-space), `StackedLinear.bias` in `UsuiTrack`, subclasses of
  `nn.Linear`/`StackedLinear`/`GroupedLinear`, tied/shared tracked weights,
  unbound tracked parameters, and multi-process distributed groups (leaves are
  not all-reduced). A tracked weight used outside its wrapped module or bound
  functional helper receives no gradient and is not detected.

## Parameter eligibility

`add_param_group` enforces the structural gate:
- `param.ndim in (2, 3)` with no zero-length dimension,
- for 3D stacks, `param.shape[0] <= 65535`,
- no `float64` tensors (unsupported),
- valid `side` and `max_norm` (positive finite float or `None`), and no zero matrix when `max_norm` is `None`.
- Sparse gradients raise `RuntimeError` in `_prepare`.

The mathematical precondition is stricter: **UsuiTrack assumes a shared linear
map** whose rows (or columns) share one coordinate space. **Lookup tables**
(`nn.Embedding` and any per-token row table) pass the 2D shape gate but violate
this assumption — their gradients are row-sparse, most rows stay untouched for
thousands of steps while the basis chases only active batch rows, causing
mid-run instability and sub-ulp corruption. Route all lookup tables (and 2D
`StackedLinear.bias`) to the fallback optimizer. AdaLN/FiLM modulation linears
are shared linear maps and are eligible (note that per-sample conditioning caps
their gradient rank at the batch size).

## Fallback path

Everything excluded from `UsuiTrack` (1D/4D tensors, biases, norms, embeddings,
`StackedLinear.bias`) belongs in a separate optimizer. For bf16 models,
`StochasticAdamW` is provided as a drop-in companion: fallback parameters (norm
gains, biases) take the smallest per-element steps in a model and stall under
bf16 round-to-nearest.

`StochasticAdamW` stores parameters and both moments in the parameter's dtype
(matching `torch.optim.AdamW`'s memory footprint), but runs the moment
recurrences and parameter update in fp32 accumulators rounded once via
`copy_stochastic_` for bf16. Sparse gradients raise. On CUDA, contiguous
bf16/fp16/fp32 tensors execute in a single Triton launch per `(device, dtype)`
(`usuitrack/adamw.py`), drawing Philox rounding bits per block; off CUDA and for
non-contiguous or fp64 tensors, eager PyTorch runs the same math.

## Persistent state and checkpointing

| matrix state | `right` shape | `left` shape | dtype |
|---|---|---|---|
| `frame` | `[n, r]` | `[m, r]` | parameter dtype |
| `moment` | `[m, r]` | `[n, r]` | parameter dtype |
| `ema_weight` | `()` (scalar) | `()` (scalar) | `float32` |
| `alignment` | `[r, r]` | `[r, r]` | `float32` |

Full-space matrices store `moment` alone (`[max(m, n), s]`). 3D `[k, m, n]`
parameters prepend `k` to each shape. State tensors are views into their block's
buffers; `Z` and `A` are transient pending work. Fallback parameters hold
AdamW's first moment, second moment (in parameter dtype under `StochasticAdamW`
and `torch.optim.AdamW`), and step tensor in the fallback optimizer.

**`load_state_dict` contract:**
- Configured `max_norm` values are preserved across loads (configuration, not state).
- fp32 `ema_weight` and `alignment` state tensors are preserved at full fp32
  precision across loads even on bf16/fp16 models.
- Checkpoints saved before `alignment` (or `ema_weight`) was added load cleanly
  with zeroed `alignment` (`D = 0.5 * I` until the EMA warms up) and
  `ema_weight = 1` on nonzero moments.
- Pending prepared work and unconsumed Molegrad leaves are cleared.
- State is repacked into fresh blocks and Molegrad modules rebind to the new
  state views automatically.
- Loading a checkpoint that contains a tracked `frame` for a matrix now stepping
  in its full space raises `ValueError`.
- Any tracked parameter absent from a loaded checkpoint receives a fresh random
  orthonormal frame.

## Diagnostics

### Per-step diagnostics (`diagnostics=True`)

Off by default with zero overhead when off. Enabling `diagnostics=True`
accumulates reads on-device as 0-dim tensors; `pop_diagnostics()` performs one
device-to-host transfer per device and returns a `dict[str, float]`. Every key
is the mean over matrices and steps since the last pop, except `nonfinite_grads`
which is a total count. No read makes an extra pass over a full matrix.

| key | what it measures |
|---|---|
| `relative_step` | mean per-step `sqrt(sum ||alpha U||^2)` (read before `max_norm` capping and rounding) divided by `sqrt(sum ||W||^2)` at `pop_diagnostics()` time. Equals `lr` when `max_norm` is `None` (or at the ceiling `||W|| = max_norm`) and the moment fills its rank; drops by `sqrt(k / r)` for rank-deficient moments, and reads `lr * max_norm / ||W||` while growing toward `max_norm`. |
| `grad_capture` | `||G_o Q|| / ||G||` on tracked matrices when full `G` is available (single-backward `G` path; omitted under Molegrad, full-space matrices, and multi-micro-batch `release_matrix_grads`). |
| `grad_moment_cosine` | cosine of this step's unit projected gradient against `M_{t-1}` *before* the blend. Measures the balance of `lr * sharpness` against momentum's edge-of-stability ceiling `2(1 + beta) / (1 - beta)`: positive when flat-direction descent dominates, mildly negative when sharp channels oscillate at the edge of stability while flat directions continue descending (normal at plateau `lr`; decay clears the floor). Higher `lr` or lower `beta` shifts it more negative. |
| `projected_grad_norm` | `||G_o Q||` per matrix. Invisible to UsuiTrack's step, but marks outlier batches that affect the fallback optimizer. |
| `nonfinite_grads` | total count of matrix gradients with non-finite raw norm sanitized since the last pop. |
| `moment_participation` | mean normalized participation ratio `(tr(M^T M))^2 / (r ||M^T M||_F^2)` in `(0, 1]` of the blended moment `M_t`: reads rank utilization inside the frame (near `1/r` when collapsed onto one mode, toward `1` when coherent momentum fills all `r` planes). |
| `aim_orthogonal_share` | `||H||_F / ||A||_F = sin(phi)` in `[0, 1]` on tracked matrices: fraction of the persistence aim `A_t = G_o^T M_{t-1}` lying outside `Q` (`0` when `A_t = 0`). |
| `transport_speed` | per-plane Grassmann turn `||Q_+ - Q(Q^T Q_+)||_F / sqrt(r)` per step on tracked matrices: bounded by `sin(eta)` on persistent full-rank aims, lower when smooth alignment gating brakes bouncing modes or `H` is rank-deficient. |

`usuitrack.diagnostics.READS` carries a one-line guide for every key. Custom
diagnostics can subclass `usuitrack.diagnostics.Diagnostics` and override its
per-block event hooks (`gradient`, `moment`, `frame_move`, `update`, `step_end`),
assigning the instance to `optimizer.diagnostics`.

### On-demand weight geometry (`weight_reads`)

`optimizer.weight_reads(roles=None, reference_norms=None)` (or
`usuitrack.diagnostics.weight_reads(param_groups, ...)`) inspects the shape of
the tracked weights at eval time with zero cost during `step()`. For every 2D
matrix and 3D slice, it forms the shorter-side fp32 Gram `G = W W^T` (or `W^T W`,
side `s = min(m, n)`), computes `sigma_max^2` via exact `eigvalsh` for `s <= 64`
and 30-step seeded Lanczos above `s = 64`, and performs one host transfer per
device:

| key | definition |
|---|---|
| `weights/norm` | global Frobenius norm `sqrt(sum ||W||_F^2)` across all tracked matrices/slices. |
| `weights/norm_ratio` | global Frobenius norm divided by `reference_norms` (`{param: ||W_0||}`) when provided, else by each group's `max_norm` ceiling when all groups define one; omitted otherwise. |
| `weights/stable_rank` | mean normalized stable rank `(||W||_F^2 / sigma_max^2) / s` across slices; sensitive to top-singular-value spikes. |
| `weights/participation` | mean exact normalized participation ratio `(trace(G)^2 / ||G||_F^2) / s = (sum sigma_i^2)^2 / (s sum sigma_i^4)`; reads bulk spectral spread without SVD even when `sigma_max` spikes. |

Passing `roles={param: role_name}` adds per-role `stable_rank/<role>`,
`participation/<role>`, and (when anchored) `norm_ratio/<role>`.
`usuitrack.diagnostics.WEIGHT_READS` documents the global keys.

## Decisions and reasons

1. **One-sided projection:** retains a rank-limited update without a square core
   or second basis.
2. **Input side by default, overridable per group:** one uniform rule across
   models, overridable where architecture motivates tracking the output side.
3. **Random orthonormal initialization at group build:** eliminates first-step
   full-gradient fits so Molegrad never materializes `G` on any step and avoids
   step-0 batch-variance lock-in.
4. **Persistence aim with smooth post-polar alignment gating:** turning `Q` by a
   coherence-scaled angle `eta_t` (`0.07` rad cruise up to `0.30` rad on
   coherent signal) along `polar(H)` of `A_t = G_o^T M_{t-1}` modulated
   post-polar by `D = soft_gate(S_{t-1})` cancels `Cov(G)` variance bias, brakes
   oscillating walls toward neutral hold instead of locking onto them or
   ejecting `Q` below random capture, preserves post-polar wall shielding and
   exact `O(r)` gauge equivariance, needs no `eigh`, no host sync, and no
   ambient frame-moment buffers, and is exact under Molegrad and micro-batch
   accumulation.
5. **Moving-frame momentum transport:** rotating `M_t` by the stored overlap's
   orthogonal factor `R_s` preserves coordinates and singular values through
   frame motion and removes bf16 rounding twist.
6. **No full-size second moment:** reading sanitized `G` directly preserves
   linearity in `G` (exact Molegrad and micro-batch accumulation) and gauge
   equivariance (`Q -> Q H`) without ambient-sized buffers.
7. **Average first, orthogonalize once, no gradient clipping:** unit-norm
   projected gradients let each batch's spectrum weight the EMA while keeping
   both frame motion and update size invariant to gradient scale.
8. **Balanced polar direction, unified angular step (`max_norm`):** direction
   comes from projected geometry (Aurora + Newton-Schulz); magnitude is `lr`
   radians of `||W||_F` when `max_norm` is `None` (fine-tuning) or of `max_norm`
   with radial upper-capping when set (pretraining / zero-init), replacing weight
   decay with a single rank- and shape-invariant radius.
9. **Separate fallback optimizer:** non-matrix and lookup-table parameters stay
   explicit in their own optimizer (`StochasticAdamW` for bf16) rather than
   hidden behind the matrix state budget.

## Identities and edge behavior

| condition | required consequence |
|---|---|
| gauge change `Q -> Q H` with matching coordinate change | identical ambient update |
| transpose problem and swap `left`/`right` | transposed projected and ambient update |
| persistence aim lies inside the current subspace | zero frame motion |
| persistence aim leaves `k` directions outside the span | at most `k` planes move |
| full space (`2 r_c >= min(m, n)`) | projection/lift loses no component; balancing can still alter direction |
| any shape, rank, or weight scale, full-rank moment, `max_norm=None` | `||U||_F / ||W||_F = 1`, so relative step equals `lr` |
| positive scalar gradient rescaling away from epsilon floors | aim, moment, and update unchanged |
| frame move | stored moment carried by `R_s`; singular values unchanged |
