# ELSA: E-means Local Spherical Alignment

Topic doc for **ELSA** (`../elsa`), an activation-structuring regularizer run
alongside UsuiTrack + Molegrad. Math: `../elsa/SPEC.md`. Early exploration:
`docs/notes/2026-11-28-anna-emeans-subspace.md`.

## Status (2026-11-30)

- Standalone package at `../elsa`, zero dependency on `usuitrack`, release
  surface untouched. Verified: analytic-vs-autograd gradient, checkpointing
  (reentrant and not), accumulation, `torch.compile(fullgraph=True)` with no
  recompiles, Molegrad wiring; 23 tests.
- `mod 97` grokking: `+46.9pp` val acc at step 1600, `-200` steps to 95% (seed 1).
- **LFM3-1.7B, working setup** (Record below): 48 writer sites, constant `K=64`, `P=10`
  from step 1, `lam=0.01`, loss-masked, bf16 stochastic rounding. At 1k steps:
  target `+0.0021`, source `+0.0022` vs paired baseline, target **p50 `-0.0053`**,
  `grad_capture` `+0.9pp`, **faster** than baseline (`3.175` vs `3.280 s/step`),
  `+1.55 GB` peak VRAM. The mean tax sits in the hard tail.
- **Unmeasured on continuous pretraining (`nanodit`).**
- Gotcha: LFM3 runs before 2026-11-29 night (unmasked, `P=1`, inverse-depth K)
  were broken -- pad tokens polluted centroids and the bf16 dead zone ate the
  pull. Their numbers carry no information; `all` modules breaks training.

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
   \alpha = 0.25\ (\text{LFM3, }P{=}10),\ \rho = 1.$$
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
5. **Constant `K` (64) at every site.** Per-layer occupancy probe on LFM3
   (40 real batches, real tokens only): `eff_k` early/mid/late
   `40.2/33.0/39.6`, dead `0.08/0.28/0.17`, `mean_cos ~0.39` everywhere; no
   depth trend worth a schedule (L0/L1 highest, `51.8/49.9`; attn `45.0` vs conv
   `31.3`).
6. **Loss mask.** `Elsa.set_token_mask(mask)` excludes masked tokens from
   centering, `N_eff`, centroid sums/counts/revival and `grad_ratio`, and zeroes
   `g_x` exactly. On LFM3, hidden `t` is masked by `labels[:, t+1] == -100`.
   Unmasked, padding wrecks the stats (L0 `eff_k 51.8 -> 8.3`, `cos 0.60 -> 0.955`
   at 27% pad).
7. **bf16 stochastic rounding on `grad_y + g_x`.** Round-to-nearest zeroes the
   pull below the ULP: effective scale `0.476/0.115/0.058/0.029` at `grad_ratio`
   `9e-4/2e-4/1e-4/5e-5`; SR restores `~1.00`. Compiled overhead `~0 ms/site`.
8. **No `lam` warmup; `P=10`** (`set_active(False)` skips the tap between ELSA
   steps). Centroids are good enough from step 1; `alpha=0.25` seats them.

## Wiring contract for `nanodit`

Do not compute an auxiliary scalar loss inside a checkpointed block (pins
activations, breaks `use_reentrant=True`, double-updates on recompute, graph
breaks). `elsa` uses a backward-only tap (`_ElsaTap`): forward is identity;
backward runs once per micro-batch on recomputed `x`, adds `g_x * lam/accum` to
`grad_y`, and returns micro-batch stats through storage-free anchor leaves
(Molegrad pattern). `elsa.step()` runs once per optimizer step outside the
compiled graph.

```python
from elsa import Elsa

elsa = Elsa.attach(
    model,
    site_filter=lambda name, _m: name.endswith(".out") and name.startswith("blocks."),
    k=64, lam=0.01, accum_steps=grad_accum,
    engine="polar_sum", alpha=0.25, rho=1.0,
    revival="cost_axis_split", diagnostics=True,
)
for step in range(total_steps):
    elsa.set_active(step % P == 0)          # P=10 on LFM3
    elsa.set_token_mask(mask)               # skip if no padding (fixed patch grids)
    for micro in micro_batches:
        (loss_fn(model(micro)) / grad_accum).backward()
    optimizer.step()
    elsa.step()
    optimizer.zero_grad()
    if step % log_every == 0:
        metrics.update({f"elsa/{k}": v for k, v in elsa.pop_diagnostics().items()})
```

OOM retry: `elsa.zero_grad()`. Resume: `elsa.state_dict()`. LFM3 runner:
`experiments/elsa_lfm3.py` (defaults are the working setup).

## Open questions

### E1. Does ELSA help or hurt continuous flow-matching pretraining (`nanodit`)?
Unknown whether structuring writer inputs helps caption eval loss / samples /
`grad_capture_probe` or blurs fine detail. **First step:** a 5-10 step
`elsa/grad_ratio` probe. Under UsuiTrack, task noise cancels in the moment `M`
by `1/sqrt((1+beta)/(1-beta))` while the persistent pull adds coherently: ELSA's
share inside `M` is amplified `6.2x` at `beta=0.95`, `14x` at `beta=0.99`.
Calibrate `lam` on `nanodit` (`beta=0.99`) from `grad_ratio` and watch
`moment_persistence`; LFM3's steady `grad_ratio ~2e-3` at `lam=0.01` is the
only reference.

### E2. `lam(t)`: constant vs floor vs cooldown
LFM3 uses constant. Floor/cooldown only if constant taxes late loss on `nanodit`.

### E3. Revival on Zipf-heavy image patches
`cost_axis_split` held `eff_k ~54` of 64 on LFM3; on `mod 97` `none` won (no
dead clusters). Compare on `nanodit`/Anima via `dead_frac`, `effective_k`,
`revivals`.

### E4. Writer sites: `blocks.*.out` alone vs `out` + `w_down`
LFM3 uses `o_proj` + `conv.out_proj` + `w2`. Start `nanodit` with `out`.

### E5. Interaction with PLAN Group X
Log `grad_capture_probe` with `eff_k`, `mean_cos`, `grad_ratio`. LFM3 says `+0.9pp`.

### E6. LFM3 headroom (untried arms)
Untried, each its own arm: larger `K`; `P`/`alpha` sweep; `lam` sweep at
P=10; averaged (not summed) pulls for shared-input residual readers (idea,
unmeasured; `all` modules broke training with stacked pulls); zero-padding /
packed batches (needs a new baseline; the LFM3 conv kernel takes `seq_idx`).

## Record: LFM3-1.7B paired 1k (2026-11-29/30)

Standard arm (`seed=1`, `lr=4e-5`, `beta=0.95`, `lr_final_ratio=1`,
`rank_fraction=0.05`, Molegrad, 1000 steps). Baseline `lfm3-base-1k-s1`; ELSA
`lfm3-elsa-writers-k64-p10-1k-s1` (setup above). Noise floor 6e-4 target / 1e-3
source.

| step | tgt base | tgt ELSA | Δtgt |
|---:|---:|---:|---:|
| 100 | `1.4235` | `1.4238` | `+0.0003` |
| 200 | `1.3728` | `1.3738` | `+0.0010` |
| 300 | `1.3564` | `1.3571` | `+0.0008` |
| 400 | `1.3478` | `1.3484` | `+0.0006` |
| 500 | `1.3407` | `1.3417` | `+0.0010` |
| 600 | `1.3363` | `1.3376` | `+0.0014` |
| 700 | `1.3329` | `1.3344` | `+0.0015` |
| 800 | `1.3308` | `1.3325` | `+0.0017` |
| 900 | `1.3275` | `1.3297` | `+0.0022` |
| **1000** | **`1.3238`** | **`1.3259`** | **`+0.0021`** |

| @1000 | baseline | ELSA | Δ |
|---|---:|---:|---:|
| target mean / p10 / **p50** / p90 | `1.3238` / `1.0108` / `1.3204` / `1.5387` | `1.3259` / `1.0045` / **`1.3151`** / `1.5403` | `+0.0021` / `-0.0064` / **`-0.0053`** / `+0.0017` |
| source mean / p10 / p50 / p90 | `2.7149` / `2.2384` / `2.7489` / `3.5040` | `2.7171` / `2.2344` / `2.7492` / `3.5076` | `+0.0022` / `-0.0040` / `+0.0003` / `+0.0036` |
| `grad_capture_probe` | `0.7798` | `0.7888` | `+0.9pp` |
| `gmc` / `moment_persistence` | `-0.0039` / `-0.0007` | `-0.0056` / `-0.0009` | |
| `s/step` / peak VRAM | `3.280` / `7.653 GB` | `3.175` / `9.203 GB` | `-3.2%` / `+1.55 GB` |

Telemetry: `eff_k ~54` (55-56 from step 250), `dead_frac ~0.017`,
`mean_cos ~0.43`, `grad_ratio 0.0019-0.0021` steady (no self-anneal to zero
under P=10 + SR), `~55` revivals per logged window.

Read: the target gap widens slowly (`+0.0003 -> +0.0021`) and ends above the
noise floor, so ELSA at this `lam` is a small mean tax, not free. The tax is in
the hard tail; the median and p10 improve. Whether the median gain is
structure or noise is not settled (one seed; per-sequence quantile noise
unmeasured). Source per-step series not read.
