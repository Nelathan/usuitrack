# ELSA: E-means Local Spherical Alignment

Topic doc for exploring **ELSA** (`../elsa`) as an activation-structuring
regularizer alongside UsuiTrack + Molegrad. Written so the `nanodit` agent (and
future LFM / Anima runs) can read the settled shape, wiring contract, and open
arms directly. Evidence from the initial exploration lives in
`docs/notes/2026-11-28-anna-emeans-subspace.md`.

## Status (2026-11-29)

- Standalone package built and tested at `../elsa` (`SPEC.md` there is
  authoritative for the math). Zero dependency on `usuitrack`; zero changes to
  `usuitrack/`'s release surface.
- Verified on CPU and CUDA bf16: analytic-vs-autograd gradient match,
  `torch.utils.checkpoint` (`use_reentrant=True` and `False`), multi-micro-batch
  gradient accumulation, `torch.compile(fullgraph=True)` with zero graph breaks
  and zero recompiles when $\lambda(t)$ changes, and `Molegrad` wiring.
- Proven on discrete `mod 97` grokking under subspace-tracked `UsuiTrack + Molegrad`
  (`d=256, r=32`, seed 1: `+46.9pp` val acc at step 1600, `-200` steps to 95%,
  beating exact $O(N^2)$ ANNA; seed 2: baseline already grokked at step 1400
  with no plateau to break).
- **Measured on LFM3-1.7B finetuning (300 steps, 24 mixer writers, `lam=0.1`
  and `lam=0.01`, `cost_axis_split`):** engineering overhead negligible
  (`3.28–3.43 s/step`, `+140 MB` peak VRAM, zero Dynamo recompile warnings).
  `lam=0.1` clearly over-regularized (`+0.052` target, `moment_persistence +1.84`);
  `lam=0.01` kept `moment_persistence` near zero (`+0.0099`) and `source`
  in line (`2.6964`), with a small `+0.0086` target lag against an unpaired
  2026-11-15 baseline while `mean_cos` rose `0.54 -> 0.914` and `elsa_loss`
  was still falling at step 300 (see E6 below).
- **Unmeasured on continuous pretraining (`nanodit`).**

## Settled shape (why one path)

One core path in `../elsa`, derived from the ablations in
`docs/notes/2026-11-28-anna-emeans-subspace.md`:

1. **Act on full `X` (not `X Q`).** On `nanodit` `d768x12` (`N=4096`, 12 sites),
   e-means on full `X` costs `0.08–0.16%` of Linear fwd+bwd FLOPs (`K=32..64`,
   `2.3 MB` fp32 centroids) — *cheaper* than projecting `X @ Q` in forward
   whenever `K <= r`, needs zero coupling to UsuiTrack's frame state, works on
   full-space matrices too, and leaves no $Q_\perp$ escape hatch for subspace
   cheating.
2. **Normalization: `center_l2`** (zero-mean across tokens, then smooth
   L2-normalize onto $S^{d-1}$ with $\epsilon = 10^{-5}$). Blocks constant-shift
   collapse (unlike `L2Norm(RMSNorm)`) without `1/sigma_j` amplification of weak
   directions (unlike ANNA's `BatchNorm + L2Norm`).
3. **Pull-integration engine: `polar_sum`** (rank-1 twin of `lab`'s
   `polar(Q + Y)`):
   $$y_j \leftarrow (1 - \alpha)\,y_j + \alpha\,\frac{s_j}{\bar{n}}, \qquad
   c_{j,+} = \frac{\rho\,c_j + y_j}{\|\rho\,c_j + y_j\|_2}, \qquad
   \alpha = 0.05,\ \rho = 1.$$
   **$\alpha$ never decays to zero** because model representations evolve
   continuously (cosine decay of $\alpha$ failed under drift). The anchor $\rho$
   gives per-cluster SNR damping (`1/(rho + R_j)` instead of `1/R_j`), cutting
   centroid jitter `2.6x` on noisy drifting streams and `42%` in live training
   without slowing tight clusters. `emeans_fixed` is kept as the one control
   switch.
4. **Site rule: residual writers' inputs only.** Attach to branch outputs right
   *before* the residual add — never the accumulated residual stream (`qkv`,
   `gdn_proj`, `w_up`, `w_gate`, `fc1`). On `mod 97`, hooking `fc1` (residual
   stream) jammed training (`va@3000 = 0.163`) and drove `varQ` down
   (`0.638 -> 0.515`); hooking `out` (attention output) worked cleanly.

## Wiring contract for `nanodit` (checkpointing + accumulation + `torch.compile`)

Do **not** compute an auxiliary scalar loss inside a checkpointed block and
return/append it for `.backward()`: that pins block activations in VRAM, breaks
`use_reentrant=True`, double-updates centroids during recompute, and causes
Dynamo graph breaks.

`elsa` solves this with a backward-only tap (`_ElsaTap`):
- **Forward:** returns `x` unchanged (identity, zero extra activation memory).
- **Backward:** runs **once** per micro-batch on recomputed `x`, adds the exact
  analytic gradient `g_x` (scaled by `lam / accum_steps`) directly to `grad_y`,
  and returns functional micro-batch cluster stats into storage-free anchor
  leaves (same pattern as `Molegrad`).
- **`elsa.step()`:** called once per optimizer step, outside the compiled graph,
  consuming the summed micro-batch leaves to run one centroid update + optional
  revival.

```python
from elsa import Elsa

# Attach BEFORE or AFTER Molegrad (forward pre-hook preserves `type(m) is nn.Linear`).
# For nanodit d768x12 / d768x24: start with mixer writers (`blocks.*.out`).
elsa = Elsa.attach(
    model,
    site_filter=lambda name, _m: name.endswith(".out") and name.startswith("blocks."),
    k_early=16,
    k_late=64,
    lam=0.0,
    accum_steps=grad_accum,
    engine="polar_sum",
    alpha=0.05,
    rho=1.0,
    revival="none",  # open arm: compare against "cost_axis_split"
    diagnostics=True,
)
# Or place `ElsaLayer(bank)` explicitly inside each block right before `self.out(x)`
# if your loop captures a whole-iteration CUDA graph without module hooks.

for step in range(total_steps):
    elsa.set_strength(lam_schedule(step), accum_steps=grad_accum)  # in-place device scalar, zero recompile
    for micro in micro_batches:
        (loss_fn(model(micro)) / grad_accum).backward()
    optimizer.step()
    elsa.step()
    optimizer.zero_grad()
    if step % log_every == 0:
        metrics.update({f"elsa/{k}": v for k, v in elsa.pop_diagnostics().items()})
```

If a step bails out (OOM retry), call `elsa.zero_grad()`. For checkpoint resume,
save/load `elsa.state_dict()`.

## Open questions (the `nanodit` lattice)

Hold these open until measured on `nanodit` (do not pre-commit from `mod 97`):

### E1. Does ELSA help or hurt continuous flow-matching pretraining?
ANNA accelerated discrete grokking 6× but raised CPPN pixel MSE without a polish
phase. Unknown whether structuring mixer outputs helps `nanodit`'s 6k caption
eval loss / sample quality / `grad_capture_probe`, or blurs fine continuous
detail.
- **First step (mandatory before a 6k run) — moment-aware $\lambda$ calibration:**
  a 5–10 step probe reading `elsa/grad_ratio = ||g_elsa|| / ||grad_task||`.
  **CRITICAL (learned from LFM3 E6 below):** under `UsuiTrack`, noisy task
  gradients cancel in the EMA moment `M` by `1/sqrt((1+beta)/(1-beta))`, while
  ELSA's persistent centroid pull adds coherently — amplifying ELSA's share
  inside `M` by **`6.2x` at `beta=0.95` and `14x` at `beta=0.99`**! On
  `nanodit` (`beta=0.99`, 12–24 layers), target a much smaller raw per-layer
  `grad_ratio ~ 0.001–0.003` (NOT `0.015`), and verify `moment_persistence`
  does not explode.

### E2. $\lambda(t)$ schedule: constant vs floor vs cooldown
Centroid $\alpha$ stays fixed (`0.05`). For the loss weight $\lambda(t)$ after
warmup (e.g. `0 -> lam` over the first 5–10% of steps):
- **Constant $\lambda$** (cleanest first arm; avoids decaying away structure
  while the model is still evolving).
- **Decay to a floor $\lambda_{\min}$** (e.g. `0.1–0.2 * lam`) or **cooldown to
  0** in the final 20% only if constant $\lambda$ taxes late val loss.

### E3. Revival on Zipf-heavy image patches (`none` vs `cost_axis_split`)
On `mod 97` (`K=8..32`, uniform classes), `dead_frac` stayed `0.00` and
`revival="none"` beat `cost_axis_split` by avoiding unneeded splits. Image
patches (and Anima finetuning, which is heavily Zipf / top-singular-value
dominated) are far less uniform and likely use larger `K` (`16->64` or
`32->128`). Compare `revival="none"` vs `"cost_axis_split"`, watching
`elsa/dead_frac`, `elsa/effective_k`, and `elsa/revivals`.

### E4. Writer sites: `blocks.*.out` alone vs `out` + `w_down`
`nanodit` has 9 GDN + 3 attention blocks (d768x12), all ending in `blocks.*.out`
(`d=768`), plus SwiGLU writers `blocks.*.w_down` (`d=3072`). Start with
`blocks.*.out` alone (ANNA's strongest site), then test adding `w_down` if `out`
shows signal.

### E5. Interaction with PLAN Group X (`grad_capture` and detail)
Log `usuitrack/grad_capture_probe` alongside `elsa/effective_k`, `elsa/mean_cos`,
and `elsa/grad_ratio`. Does fusing writer inputs raise `grad_capture_probe`
(making UsuiTrack's low-rank frames more faithful) or starve fine detail
(PLAN X1–X3)?

### E6. Finetuning check (LFM3-1.7B — measured 2026-11-29)
Standard arm (`seed=1`, `lr=4e-5`, `beta=0.95`, `rank_fraction=0.05`, Molegrad,
compiled decoder layers, activation checkpointing, 300 steps), ELSA on all 24
mixer writers (`o_proj` + `conv.out_proj`, `k=16->64` snapped to powers of 2,
`polar_sum`, `revival="cost_axis_split"`, warmup `50->100`). Note: baseline
`defaults-xside-mole-s1` is an **unpaired** 2026-11-15 run (prior to `df79f02` /
`04bc6b5`) whose `source` retention was logged at step 500, not 300.

| metric | `defaults-xside-mole-s1` (unpaired) | `elsa lam=0.1` (300 steps) | `elsa lam=0.01` (300 steps) |
|---|---:|---:|---:|
| target @100 / @200 / @300 | `1.4232` / `1.3726` / `1.3557` | `1.4536` / `1.4352` / `1.4078` | `1.4245` / `1.3776` / `1.3644` |
| source delta (from `2.6494`) | `+0.0475` (@500) | `+0.0956` (@300) | `+0.0471` (@300) |
| `grad_capture_probe` | `0.7858` | `0.8315` | `0.7939` |
| `grad_moment_cosine` | `-0.0072` | `+0.0615` | `+0.0465` |
| `moment_persistence` | `-0.0010` | `+1.8404` | `+0.0099` |
| `grad_norm` | `2.678` | `3.759` | `2.363` |
| `elsa/mean_cos` (step 25 -> 300) | — | — | `0.543 -> 0.914` (`eff_k ~ 15.2`) |
| `elsa/grad_ratio` (step 100 -> 300) | — | `0.014` (probe) | `0.0009 -> 0.0002` |
| `s/step` / peak VRAM | `3.56 s` / `7.49 GB` | `3.28 s` / `7.63 GB` | `3.43 s` / `7.63 GB` |

**Mechanism & takeaway:**
1. **Zero engineering overhead at 1.7B scale:** `3.28–3.43 s/step`, `+140 MB`
   peak VRAM, zero Dynamo recompile warnings after power-of-2 `K` snapping and
   a shared `_elsa_pre_hook` function.
2. **Revival is essential on real transformers:** without revival, `eff_k`
   collapsed `22.5 -> 3.88` (`dead=26.7%`); with `cost_axis_split`, `eff_k`
   lifted `8.3 -> 17.0` during warmup and held `~15` through step 300.
3. **Watch `elsa/mean_cos` and `grad_moment_cosine`, not just `grad_ratio`:**
   at trained `lr`, persistent task directions are drained out of the spectrum
   (leaving task `grad_moment_cosine` near zero or negative), so even at
   `lam=0.01` (`grad_ratio = 0.0002–0.0009`) ELSA kept `grad_moment_cosine` at
   `+0.0465` and drove `mean_cos` from `0.54` to `0.914` while `elsa_loss` was
   still falling (`0.58 -> 0.17`).
4. **Evaluate for representation quality / long horizon, not short-run speed:**
   low-rate ELSA (`lam=0.01` or lower) is a gentle structure regularizer — it
   fuses diffuse clouds and `cost_axis_split` bisects high-variance ones along
   PC1 (with no inter-centroid repulsion). Its payoff, if any, is on long runs
   (5k+ steps) or pretraining (`nanodit` samples, generalization, subspace
   capture), not faster 300-step loss descent.
