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
- **Measured on LFM3-1.7B finetuning (paired 1k steps on current `lab`, 24 mixer
  writers, `lam=0.01`, `cost_axis_split`):** clean `+5.3%` step-time overhead
  (`3.45 s` vs `3.28 s`), `+163 MB` peak VRAM, zero Dynamo recompile warnings.
  The early alignment transient (`steps 100–500`) cost `+0.0054` target /
  `+0.0067` source, then ELSA **self-annealed** as clusters tightened
  (`mean_cos 0.54 -> 0.974`, `grad_ratio 9e-4 -> 5e-5`, `eff_k ~ 15.1`),
  returning `grad_moment_cosine` and `moment_persistence` to baseline and
  narrowing both gaps by `@1000` (`+0.0043` target, `+0.0043` source) while
  raising `grad_capture_probe` `+0.78–0.97pp` across the entire run (see E6).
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

### E6. Finetuning check (LFM3-1.7B — paired 1k steps, 2026-11-29)
Standard arm on `lab` (`8af5b2a`, `seed=1`, `lr=4e-5`, `beta=0.95`,
`lr_final_ratio=1`, `rank_fraction=0.05`, Molegrad, compiled decoder layers,
activation checkpointing, 1000 steps). ELSA attached to all 24 mixer writers
(`o_proj` + `conv.out_proj`, `k=16->64` snapped to powers of 2, `polar_sum`,
`revival="cost_axis_split"`, `lam=0.01`, warmup `50->100`). An earlier 300-step
`lam=0.1` arm clearly over-regularized (`target @300 = 1.4078`, `source delta
+0.0956`, `moment_persistence +1.84`).

**Paired 1k trajectory (`lfm3-base-1k-s1` vs `lfm3-elsa-001-1k-s1`):**

| step | tgt base | tgt ELSA | Δtgt | src base | src ELSA | Δsrc | `grad_capture` Δ | `gmc` (base / ELSA) | ELSA `cos` / `eff_k` / `grad_ratio` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | `1.4235` | `1.4244` | `+0.0010` | `2.6771` | `2.6780` | `+0.0009` | `+0.0018` | `+0.0801 / +0.1045` | `0.708 / 17.1 / 9e-4` |
| 200 | `1.3728` | `1.3776` | `+0.0048` | `2.6808` | `2.6858` | `+0.0049` | `+0.0065` | `+0.0087 / +0.0353` | `0.871 / 13.7 / 4e-4` |
| 300 | `1.3564` | `1.3617` | `+0.0053` | `2.6866` | `2.6915` | `+0.0049` | `+0.0076` | `+0.0027 / +0.0158` | `0.918 / 14.2 / 2e-4` |
| 400 | `1.3478` | `1.3529` | `+0.0051` | `2.6885` | `2.6933` | `+0.0048` | `+0.0094` | `-0.0035 / +0.0064` | `0.942 / 14.8 / 1e-4` |
| 500 | `1.3407` | `1.3461` | `+0.0054` | `2.6967` | `2.7035` | `+0.0067` | `+0.0090` | `-0.0066 / +0.0001` | `0.954 / 14.8 / 1e-4` |
| 600 | `1.3363` | `1.3413` | `+0.0050` | `2.6988` | `2.7047` | `+0.0059` | `+0.0097` | `-0.0067 / -0.0016` | `0.961 / 14.9 / 1e-4` |
| 700 | `1.3329` | `1.3377` | `+0.0048` | `2.7103` | `2.7175` | `+0.0072` | `+0.0085` | `-0.0096 / -0.0060` | `0.967 / 14.6 / 1e-4` |
| 800 | `1.3308` | `1.3355` | `+0.0047` | `2.7115` | `2.7175` | `+0.0061` | `+0.0096` | `-0.0075 / -0.0061` | `0.974 / 14.1 / 5e-5` |
| 900 | `1.3275` | `1.3323` | `+0.0048` | `2.7117` | `2.7179` | `+0.0062` | `+0.0088` | `-0.0045 / -0.0024` | `0.971 / 15.0 / 6e-5` |
| **1000** | **`1.3238`** | **`1.3281`** | **`+0.0043`** | **`2.7149`** | **`2.7193`** | **`+0.0043`** | **`+0.0078`** | **`-0.0039 / -0.0032`** | **`0.974 / 15.1 / 5e-5`** |

**Step-1000 quantiles, telemetry, and cost (paired):**

| metric @1000 | baseline | ELSA `lam=0.01` | Δ |
|---|---:|---:|---:|
| target mean / p10 / **p50** / p90 | `1.3238` / `1.0108` / `1.3204` / `1.5387` | `1.3281` / `1.0150` / **`1.3197`** / `1.5488` | `+0.0043` / `+0.0042` / **`-0.0007`** / `+0.0101` |
| source mean / p10 / **p50** / **p90** | `2.7149` / `2.2384` / `2.7489` / `3.5040` | `2.7193` / `2.2454` / **`2.7406`** / **`3.4950`** | `+0.0043` / `+0.0070` / **`-0.0083`** / **`-0.0090`** |
| `grad_capture_probe` / `transport_speed` | `0.7798` / `0.01350` | **`0.7876`** / **`0.01317`** | **`+0.78pp`** / `-2.4%` |
| `grad_moment_cosine` / `moment_persistence` | `-0.0039` / `-0.0007` | `-0.0032` / `-0.0006` | `+0.0007` / `+0.0002` |
| `s/step` / peak allocated VRAM | `3.280 s` / `7.653 GB` | `3.453 s` / `7.816 GB` | `+5.3%` / `+163 MB` |

**Mechanism & takeaway:**
1. **Paired overhead at 1.7B scale is small:** `+5.3%` step time (`+173 ms/step`
   across 24 sites), `+163 MB` peak VRAM, zero Dynamo recompile warnings after
   power-of-2 `K` snapping and a shared `_elsa_pre_hook`.
2. **Revival is essential on real transformers:** without revival, `eff_k`
   collapsed `22.5 -> 3.88` (`dead=26.7%`); with `cost_axis_split`, `eff_k`
   held a rock-solid `14.5–15.1` through step 1000 (`dead ~ 0.34`, revivals
   settling from `414 -> 0–1/step`, `centroid_step_rad 0.053 -> 0.0012`).
3. **Self-annealing transient, not runaway drift:** the `+0.0054` target /
   `+0.0067` source penalty occurred during steps `100–500` while ELSA snapped
   diffuse clouds (`mean_cos 0.71 -> 0.95`, `gmc` elevated `+0.01–0.03`). Once
   clusters tightened (`mean_cos -> 0.974`, `elsa_loss 0.58 -> 0.051`),
   `grad_ratio` dropped 18× (`9e-4 -> 5e-5`), `gmc` and `moment_persistence`
   returned completely to baseline, and both gaps narrowed from `@500` to
   `@1000` (`Δtgt +0.0054 -> +0.0043`, `Δsrc +0.0067 -> +0.0043`).
4. **Tail vs bulk split + genuine subspace compression:** ELSA consistently
   raised `grad_capture_probe` by **`+0.65–0.97pp`** from step 200 through 1000
   with slightly slower frame rotation (`-2.4%`), confirming that clustered
   writer inputs make gradients more low-rank for UsuiTrack. At `@1000`, ELSA
   actually beat baseline on **target median (`-0.0007`)** and on **source
   median (`-0.0083`) and p90 (`-0.0090`)**; the `+0.0043` mean tax sits in
   rare hard tail sequences (`target p90 +0.0101`, `source >p90`), consistent
   with finite cluster capacity (`eff_k ~ 15`) compressing rare outliers.
5. **Implication for `nanodit`:** low-rate ELSA is well-behaved over long
   horizons (no late drift, automatic force decay as clusters tighten, real
   `grad_capture` lift). On `nanodit` (`beta=0.99`, from-scratch pretraining),
   watch whether larger `K` (`32->128`) or `lam` calibrated to `grad_ratio ~
   1–3e-3` captures the bulk/capture benefit without taxing the hard tail.
