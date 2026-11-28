# ANNA + Spherical E-Means on UsuiTrack (`lab` / `04bc6b5`)

Exploratory note on branch `explore/anna-emeans` (isolated worktree; `lab` and
`usuitrack/` untouched; all experiments CPU-only while the GPU was busy).

Evaluates combining:
- **ANNA** (Activation Nearest-Neighbour Alignment, *Beautiful on the Inside*):
  normalize activations onto the unit sphere and pull each token toward its
  $k$ nearest neighbors.
- **e-means** (Bessa et al., arXiv:2611.09501 + Faiss `contrib/e_means`):
  mini-batch EMA centroids with dead-cluster revival (mass-split or
  removal-cost + Oja principal-axis split).
- **UsuiTrack on `lab`** (`04bc6b5`): `side="right"` everywhere, `Molegrad`,
  and the twin/polar frame tracker `Q_+ = polar(Q + Y)` (`SPEC` step 4) with
  orthogonal transport `R_s = retract(Q^T Q_+)` (`SPEC` step 6).

---

## 1. Reality check against `lab` (where the Gemini chat was outdated)

The Gemini discussion assumed the retired `SubTrack` prototype (activation
eviction, round-robin active blocks, Grassmannian geodesic `Q` with `eigh`,
`X Q` cached in forward, MLP up/down only). Against actual `lab`:

1. **`X Q` is NOT already computed or evicted in forward.** `MoleLinear.forward`
   is plain `F.linear(x, weight, bias)`; `X @ [Q | P]` runs in backward
   (`usuitrack/molegrad.py`), and `lab` already measured folding `Q` into the
   forward GEMM as slower on `nanodit` shapes (`outputs/fold_forward_bench.log`:
   `16.53` vs `15.14 ms` at `c=0.05`, `23.18` vs `16.18 ms` at `c=0.10`).
2. **Projecting through `Q` is NOT a FLOP/VRAM win on `nanodit` (`d=768`).**
   E-means alone already removes ANNA's $O(N^2)$ bottleneck. Exact budget on
   `nanodit` `d768x12` (`outputs/tools/nanodit_named.json`, `N = 4096` tokens,
   12 sites, total Linear fwd+bwd $\approx 3095$ GFLOPs):

   | method (12 sites, `N=4096`) | `c=0.05` (`r=64`) GFLOPs (% fwd+bwd) | `c=0.10` (`r=160`) GFLOPs (% fwd+bwd) |
   |---|---:|---:|
   | Exact ANNA ($O(N^2 d)$) | 309.2 (10.0%) | 309.2 (10.0%) |
   | Full-space e-means, `K=32 / 64 / 128 / 256` | 2.4 / 4.8 / 9.7 / 19.3 (0.08–0.62%) | same |
   | Subspace e-means (+ fwd `X@Q`), `K=32..256` | 5.0 / 5.2 / 5.6 / 6.4 (0.16–0.21%) | 12.6 / 13.1 / 14.1 / 16.1 (0.41–0.52%) |

   Full-space centroids at `K=64` cost `2.3 MB` fp32 total across 12 layers.
   Subspace `X Q` only saves FLOPs when `K > r`, so the real case for `X Q`
   is **geometric** (clustering only along gradient-active directions, and
   steering activations inside `span(Q)`), not compute or VRAM.
3. **Gemini's normalization `L2Norm(RMSNorm(Q_X))` is redundant, and ANNA's
   `BatchNorm + L2Norm` breaks rotational equivariance inside `Q`.**
   - `RMSNorm` (unweighted) and `L2Norm` both divide each row by its L2 norm, so
     `L2Norm(RMSNorm(v)) == L2Norm(v)` — it does not center tokens and allows
     constant-shift collapse (`cos -> 1.0` under a shared offset).
   - ANNA's actual normalization (`bn_l2`: per-channel zero-mean, unit-variance
     across tokens, then L2) blocks constant-shift collapse, **but inside a
     moving rotated UsuiTrack frame `Q` it is coordinate-dependent** and divides
     weak subspace coordinates by `1/sigma_j`. On `mod 97`, `bn_l2` on `X Q`
     slowed grokking below baseline (`s95 = 2200` vs `2000`).
   - **Fix found:** **`center_l2`** (zero-mean across tokens, then per-token L2
     norm — no per-coordinate `1/sigma_j` division). Strictly rotationally
     equivariant under `Q -> Q R` AND strictly invariant to constant-shift
     collapse.
4. **In-span basis spin is nearly zero on `lab`'s polar tracker.**
   Measured on 149 real LFM3 steps (`outputs/stream/packed/Kr.{w1,q12,o12}` in
   bf16 under `frame.follow`):

   | real LFM3 matrix (`r`) | mean max princ. angle | `\|R_s - I\| / sqrt(r)` | 148-step `cos(true)`: `none` / `ovlp` / `R_s` |
   |---|---:|---:|---|
   | `Kr.w1` (`r=192`, fit init) | 0.0719 rad | 0.0005 | 0.8895 / 0.8903 / 0.8896 |
   | `Kr.q12` (`r=96`, fit init) | 0.0694 rad | 0.0006 | 0.8259 / 0.8266 / 0.8260 |
   | `Kr.o12` (`r=96`, fit init) | 0.0509 rad | 0.0004 | 0.8289 / 0.8300 / 0.8290 |
   | `Kr.w1` (`r=192`, **random init**, t=1..10) | 1.106 -> 0.100 rad | 0.0193 -> 0.0005 | t=10: 0.8346 / **0.8314** / 0.8346 |

   Because `polar(Q + Y)` has symmetric in-span aims (`Q^T a` PSD), it already
   tracks near parallel transport (`~5e-4` spin/step). Notice also that Gemini's
   raw overlap `C (Q^T Q_+)` is *worse* than `R_s` (and `none`) during large
   early swings (`t=1..10` from random init) because `Q^T Q_+` contracts moving
   planes by `cos(theta)`. Use `R_s = retract(Q^T Q_+)` (free from `frame.follow`),
   never raw overlap.
5. **Gradient-force factor of 2:** exact ANNA differentiates both endpoints of
   `||z_a - z_b||^2` (~`4 (z_a - mean_b z_b)`), while stop-grad centroids give
   `2 (z_a - c)`. Stop-grad e-means needs ~`2x` the `lam` of exact ANNA for
   matched pull strength.

---

## 2. Pull-integration engine: e-means vs UsuiTrack polar twin

On the unit sphere $S^{d-1}$ (the rank-1 Stiefel manifold $V_1(\mathbb{R}^d)$),
$\operatorname{polar}(v) = v / \|v\|_2$. Matrix `polar(C + Y)` on the whole
`[K, r]` table is wrong (it would force centroids to be mutually orthogonal at
$90^\circ$, fighting the narrow cone of transformer activations and failing when
$K > r$). Per-centroid rank-1 anchored polar integration is the direct twin:

- **`emeans_fixed`** (Faiss spherical e-means, fixed $\alpha$):
  $N_j \leftarrow (1-\alpha)N_j + \alpha n_j$,
  $m_j \leftarrow m_j + \frac{\alpha n_j}{N_j}(\bar{x}_j - m_j)$,
  $c_j = m_j / \|m_j\|_2$.
- **`polar_twin`** (anchored spherical pull on e-means's mass-weighted $m_j$):
  $c_{j,+} = \operatorname{polar}(\rho\, c_j + m_j) = \frac{\rho\, c_j + m_j}{\|\rho\, c_j + m_j\|_2}$.
- **`polar_sum`** (pure rank-1 UsuiTrack twin — occupancy-scaled pull, no $1/n_j$):
  $y_j \leftarrow (1-\alpha) y_j + \alpha (s_j / \bar{n})$ with $\bar{n} = N_{\text{batch}}/K$,
  $c_{j,+} = \operatorname{polar}(\rho\, c_j + y_j)$. Empty clusters decay $y_j \to 0$
  and hold rock steady at $c_j$.

**Mechanism (adaptive concentration damping):** linearized at fixed lag, a
2-pole anchor buys only 2–5% lower noise gain than 1-pole EMA. What `polar(rho c + y)`
actually buys is **per-cluster SNR damping**: a cluster's angular step divides by
$\rho + R_j$ instead of $R_j = \|\mathbb{E}[\bar{x}_j]\|$. Tight clusters ($R \approx 1$)
track fast (lag $+1$ step at $\rho=1$), while noisy/dispersed clusters ($R \approx 0.2$)
damp automatically instead of whipping around by $1/R$.

### Experiment 1: Non-stationary drifting spherical mixtures (`d=64, K=16, B=256, 400 steps, alpha=0.08`)

| engine / revival | `tight_drift` MSE / jitter / `cov_min` | `noisy_drift` MSE / jitter / `cov_min` | `zipf_outlier` MSE / jitter / `cov_min` |
|---|---|---|---|
| `emeans_fixed` / `none` | 0.3686 / 0.0146 / 0.769 | 1.3254 / 0.0567 / 0.627 | 0.6148 / 0.0243 / 0.670 |
| `emeans_fixed` / `mass_split` | 0.3683 / 0.0176 / 0.769 | 1.3254 / 0.0567 / 0.627 | 0.6148 / 0.0243 / 0.670 |
| `emeans_fixed` / `cost_axis_split` | 0.3233 / 0.0154 / 0.994 | 1.3134 / 0.0542 / 0.973 | 0.5640 / 0.0274 / 0.232 |
| `emeans_cosine` / `cost_axis_split` | 0.4477 / 0.0061 / 0.798 | 1.3656 / 0.0120 / 0.671 | 0.6017 / 0.0062 / 0.245 |
| `polar_twin (rho=1)` / `cost_axis_split` | 0.3250 / **0.0107** / 0.993 | 1.3147 / **0.0205** / 0.972 | 0.5645 / **0.0153** / 0.237 |
| `polar_sum (rho=1)` / `cost_axis_split` | 0.3250 / **0.0107** / 0.992 | 1.3147 / **0.0205** / 0.972 | 0.5639 / **0.0146** / 0.248 |
| `tangent_momentum (eta=0.3)` / `cost_axis_split` | 0.3170 / 0.0118 / 0.997 | 1.3133 / 0.0166 / 0.973 | 0.5653 / 0.0178 / 0.238 |

Reads:
- **Cosine decay fails under drift** (late coverage drops `0.994 -> 0.832` on tight, `0.979 -> 0.727` on noisy). Fixed integration rate is required.
- **`polar_twin` and `polar_sum` match `emeans_fixed` on MSE/coverage while cutting centroid jitter by 2.6× on noisy streams (`0.0205` vs `0.0542 rad/step`) and 1.8× on Zipf streams.**
- **`cost_axis_split` (Faiss's removal-cost + 1D Oja axis split) decisively beats `mass_split`** when a centroid straddles two clusters (`cov_min` `0.769 -> 0.994` on tight, `0.627 -> 0.973` on noisy), though on `zipf_outlier` it sacrifices the 2% rare cluster to split a huge head cluster (MSE-optimal, lowers `cov_min` to `0.23`).

---

## 3. Experiment 2: Real pretraining (`x / y mod 97` grokking under `UsuiTrack + Molegrad`)

2-layer causal Transformer, 50/50 split of `x / y mod 97`, `B=512`, regularizing
the `"="` token (ANNA's exact Transformer benchmark). Under `UsuiTrack`, `d=256`
with `rank_fraction=0.05`, `side="right"`, `frame_init="random"`, `Molegrad` on:
every one of the 8 block Linears (`qkv`, `out`, `fc1`, `fc2`) is **genuinely
subspace-tracked (`r=32 < 256/4`)**. `lr=3e-3, wd=0.33, beta=0.9`, fallback
`AdamW(lr=1e-3, wd=1.0)`. `K=[8, 32]` (depth-increasing), warmup steps `200->500`.

### AdamW control (`d=128`, seed 1, `site=out`)
Confirms the task reproduces ANNA and tests e-means replacement:
- `adamw_base`: `s50=2000, s95=2200, va@1600=0.220`
- `adamw_exact_anna (lam=0.3)`: `s50=1800, s95=2000, va@1600=0.487`
- `adamw_emeans_full (polar_twin, lam=0.3)`: `s50=1800, s95=2200, va@1600=0.266` (half gradient force from stop-grad)
- `adamw_emeans_full (polar_twin, lam=1.0)`: **`s50=1600, s95=1800, va@1600=0.875`** (5.7% CPU overhead over baseline)

### UsuiTrack + Molegrad (`d=256, r=32`, seed 1 unless noted)

| arm | sd | norm | site | engine / rev / trans | `s50` | `s95` | `va@1400` | `va@1600` | `va@1800` | `varQ` | `erQ` | `c_step` |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `usui_base` | 1 | — | — | baseline | 1800 | 2000 | 0.130 | 0.405 | 0.846 | 0.898 | 20.4 | — |
| `usui_exact_full` (`lam=0.5`) | 1 | `bn_l2` | `out` | exact k-NN (full `d`) | 1600 | 1800 | 0.256 | 0.767 | 0.995 | 0.991 | 2.2 | — |
| `usui_emeans_full` (`lam=1.0`) | 1 | `bn_l2` | `out` | `polar_twin` (full `d`) | 1800 | 2000 | 0.088 | 0.423 | 0.925 | 0.996 | 2.9 | 0.0021 |
| `usui_sub_polar_twin` | 1 | `bn_l2` | `out` | `polar_twin` / cost / polar | 1800 | 2200 | 0.069 | 0.305 | 0.741 | 0.989 | 2.8 | 0.0019 |
| `usui_sub_no_trans` | 1 | `bn_l2` | `out` | `polar_twin` / cost / **none** | 1800 | 2200 | 0.070 | 0.316 | 0.746 | 0.993 | 2.6 | 0.0019 |
| `usui_sub_emeans_fixed` | 1 | `bn_l2` | `out` | `emeans_fixed` / cost / polar | 1600 | 1800 | 0.159 | 0.673 | 0.967 | 0.987 | 3.0 | 0.0029 |
| `usui_sub_l2_only` | 1 | **`l2`** | `out` | `polar_twin` / cost / polar | 1600 | 1800 | 0.318 | 0.686 | 0.973 | 0.823 | 17.4 | 0.0005 |
| `usui_sub_center_l2` | 1 | **`center_l2`** | `out` | `polar_twin` / cost / polar | 1600 | 1800 | 0.285 | 0.758 | 0.982 | 0.990 | 2.2 | 0.0015 |
| `usui_sub_cl2_fixed` | 1 | `center_l2` | `out` | `emeans_fixed` / cost / polar | 1600 | 1800 | 0.260 | 0.643 | 0.968 | 0.989 | 2.2 | 0.0026 |
| `usui_sub_cl2_cos` | 1 | `center_l2` | `out` | `emeans_cosine` / cost / polar | 1600 | 1800 | 0.248 | 0.671 | 0.960 | 0.989 | 2.4 | 0.0016 |
| `usui_sub_cl2_norev` | 1 | `center_l2` | `out` | `polar_twin` / **none** / polar | 1600 | 1800 | 0.308 | 0.853 | 0.990 | 0.990 | 2.0 | 0.0014 |
| **`usui_sub_cl2_psum`** | 1 | `center_l2` | `out` | **`polar_sum`** / cost / polar | 1600 | 1800 | **0.323** | **0.874** | **0.991** | 0.986 | 2.2 | 0.0015 |
| `usui_sub_mlp_fc1` | 1 | `l2` | **`fc1`** | `polar_twin` / cost / polar | — | — | 0.028 | 0.040 | 0.069 | 0.793 | 14.8 | 0.0004 |
| `usui_base_s2` | 2 | — | — | baseline | 1200 | 1400 | 0.999 | — | — | 0.821 | 22.5 | — |
| `usui_exact_full_s2` (`lam=0.5`) | 2 | `bn_l2` | `out` | exact k-NN (full `d`) | 1200 | 1400 | 0.985 | 0.997 | — | 0.994 | 1.9 | — |
| `usui_sub_cl2_s2` (`lam=1.0`) | 2 | `center_l2` | `out` | `polar_twin` / cost / polar | 1200 | 1400 | 0.995 | — | — | 0.987 | 1.8 | 0.0016 |
| `usui_sub_cl2_psum_s2` (`lam=1.0`) | 2 | `center_l2` | `out` | `polar_sum` / cost / polar | 1400 | 1400 | 0.967 | 0.999 | — | 0.992 | 1.7 | 0.0013 |
| `usui_sub_cl2_l03_s2` (`lam=0.3`) | 2 | `center_l2` | `out` | `polar_sum` / cost / polar | 1200 | 1400 | 0.970 | 0.997 | — | 0.978 | 3.1 | — |

### Key findings (honest reads, no overclaiming)

1. **Normalization inside `Q` is the dominant axis.**
   - `bn_l2` in rotated `Q`-coordinates breaks rotational equivariance and slowed
     `polar_twin` below baseline (`s95=2200` vs `2000`).
   - Switching to rotationally equivariant **`center_l2`** swung `polar_twin`
     by **+45.3pp at step 1600** (`0.305 -> 0.758`, tying exact full-space ANNA
     at `0.767`), and **`polar_sum`** hit **`0.874`** (+46.9pp over baseline).
2. **Attachment site is a hard cliff (confirms ANNA & Gemini's warning).**
   - Regularizing **attention output** (`out` input) helped on seed 1 and stayed
     clean on seed 2; `varQ` rose (`0.71 -> 0.99`) with **no subspace cheating**.
   - Regularizing **MLP input** (`fc1` input = residual stream!) stalled training
     completely (`va@3000 = 0.163`, `tr = 0.857`) and initially drove `varQ`
     down (`0.638 -> 0.515`, genuine subspace cheating).
3. **`polar_twin` / `polar_sum` cut live centroid jitter ~42% (`0.0015` vs `0.0026 rad/step`)**
   and beat `emeans_fixed` on seed 1 under `center_l2` (`0.758` / `0.874` vs `0.643`),
   while `transport=none` matched `transport=polar` to `<0.01` because `lab`'s
   `polar(Q+Y)` tracker has negligible in-span spin.
4. **Revival nuance:** on small `K = 8..32`, zero clusters died (`dead = 0.00`)
   so `revival=none` actually beat `cost_axis_split` on seed 1 (`0.853` vs `0.758`)
   by avoiding unnecessary centroid jumps. `cost_axis_split` only pays when
   clusters actually starve or straddle modes (larger `K` / Zipf distributions,
   Experiment 1).
5. **Seed-to-seed caveat (critical):** on seed 2, baseline `UsuiTrack` ALREADY
   grokked rapidly (`s50=1200, s95=1400, va@1200=0.773`), leaving no memorization
   plateau for *any* regularizer (even exact ANNA scored `0.759` at step 1200;
   `lam=1.0` slightly slowed memorization to `0.715`/`0.473`, recovered to `0.634`
   at `lam=0.3`). ANNA helps when a model is stuck memorizing; when training is
   already generalizing, too large a `lam` only adds drag.

---

## 4. Open exploration lattice for `nanodit` pretraining (for user decision)

What remains open — and cannot be settled on `mod 97` — before deciding whether
this earns a place in `nanodit` (where the task is continuous flow-matching
density estimation, not discrete grokking):

1. **Does activation clustering help or hurt flow-matching pretraining loss /
   FID?** Remember ANNA *raised* CPPN pixel MSE (`0.0139` vs `0.0077`) in
   exchange for cleaner internal structure, and in `nanodit` continuous image
   details matter. Test with ANNA's cooldown schedule ($\lambda \to 0$ in the
   second half of training) so final loss isn't taxed.
2. **Where to attach in `nanodit` (`d768 x 12` / `d768 x 24`)?**
   - **Never on the residual stream (`w_up` / `w_gate` / `qkv` / `gdn_proj` inputs)**
     — our `fc1` arm showed residual-stream clustering jams training.
   - Candidate sites: **`blocks.*.out` input** (attention / GDN mixer output
     before residual add, `d=768`, `r=32` at `c=0.05` or `r=64` at `c=0.10`) or
     **`blocks.*.w_down` input** (SwiGLU hidden units, `d=3072`, `r=64`/`160`).
3. **Full-space `center_l2` vs Subspace `X Q` `center_l2`:**
   At `K <= 64`, full-space e-means is actually *cheaper* than computing `X @ Q`
   in forward (`4.8` vs `5.2` GFLOPs = `0.16%` of fwd+bwd), so a paired
   full-vs-subspace arm on `nanodit` isolates whether `Q` filtering itself helps.
4. **Pull engine & revival:**
   Compare `polar_sum` ($\rho=1$, zero extra divisions, rank-1 UsuiTrack twin)
   against `emeans_fixed`, with `revival=none` vs `mass_split` vs `cost_axis_split`
   (image patches are Zipf-heavy — sky vs foreground — so revival behavior will
   differ from `mod 97`).
5. **Interaction with PLAN Group X (`grad_capture` and subspace evolution):**
   On `mod 97`, `out`-site `center_l2` pushed `varQ` from `0.898` to `0.990`
   without hurting `grad_capture_probe`. Whether clustering activations in
   `nanodit` raises `grad_capture` (helping UsuiTrack's low-rank approximation)
   or starves fine detail (PLAN X1–X3) is the real pretraining read.

### Code on this branch (`explore/anna-emeans`)
- `experiments/anna_emeans.py`: `SphericalEmeansBank` (5 engines, 3 revivals,
  3 normalizations, 3 transports), algebraic $O(N^2)$ `exact_anna_loss`,
  `SubspaceAnnaRegularizer` (zero changes to `usuitrack/`).
- `experiments/grok_anna_bench.py`: reproducible `mod 97` + `UsuiTrack + Molegrad`
  benchmark with subspace-cheating & effective-rank instrumentation.
- `tests/test_anna_emeans.py`: 24 unit tests covering collapse blocking,
  rotational equivariance, exact-ANNA gradient identity, all 5×3 engine×revival
  combinations, dead-cluster revival, polar transport, and `Molegrad` wiring.
