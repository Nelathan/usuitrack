# Facts

Measured numbers that neither state a rule (`SPEC.md`) nor frame an open question
(`PLAN.md`). Each carries its date and source. Replace superseded reads rather
than appending a logbook; pre-persistence LFM2.5, LFM3 twin/diagonal-aim, and
Anima runs 8–29 logs live in git history (`git show 4d9c763:docs/FACTS.md`).

---

## Olmicro-275M & `elsa` 12L (current persistence-aim algorithm)

### Olmicro-275M 1k WSD baseline (`twin` reference, 2026-12-05)

`allenai/olmicro-275m-base` (`04437a6`), 1000 steps, bs16 x 1024 (`12228` supervised tokens/step), WSD (100 warmup, 800 stable, 100 linear decay to `0.0`), `beta 0.95`, `rank_fraction 0.05`, Molegrad on, `FULL_SHARE = 2`, seed 1 (`outputs/olmicro_275m_wsd1k_lr*_s1.log`). 96 2D matrices: 16 `(8, 640)` linear-attn `a_proj`/`b_proj` full-space (`r=8`), 80 tracked (`r=32/64/96`). Source val starts at `2.9617`.

| `lr` | wandb | target @100 | @300 | @500 | @700 | @900 | **final @1000** | source @1000 (`Δ`) | speed |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `1e-4` | `170dt7wa` | 2.4850 | 2.3480 | 2.3125 | 2.2893 | 2.2765 | **2.2631** | 3.1234 (`+0.1617`) | 0.00949 |
| `2e-4` | `drl5ktg8` | 2.4294 | 2.3291 | 2.2971 | 2.2729 | 2.2627 | **2.2407** | 3.1676 (`+0.2059`) | 0.01004 |
| `4e-4` | `fv0zeyzd` | 2.4098 | 2.3350 | 2.3113 | 2.2895 | 2.2816 | **2.2435** | 3.2414 (`+0.2797`) | 0.01078 |

### X2: Persistence aim `G_t^T M_{t-1}` & MP-edge lock (2026-12-05–06)

**`elsa` 12-layer mixture toy** (`d=256`, 1k WSD, `beta=0.9`, `step_rule="fixed"`, `norm_bounds=(None, sqrt(fan_out))`, `rf=0.05` → `r=32`, `lr=2e-2` unless noted):

- **Residual & MP-edge probe (`twin` baseline, s1):** Under `G^T G Q`, `Q` captures `0.975–0.988` of `||G||` on `qkv`/`attn_out`/`mlp_in`, yet `G_perp` has split-batch cosine `0.52 (50) -> 0.17 (800)` and top-8 subspace overlap `0.58–0.62` (vs `0.189` random). `85–89%` of `W`'s MP upper edge (`k = 30–37`) locks inside `Q`, while `82–96%` of persistent `G_perp` sits in `W`'s bulk with ~3% of `||G||^2`.
- **Mechanism under `A_t = G_t^T M_{t-1}` (`persist_pure`):** Breaks the edge lock from inside the aim without `Q_perp` probing: `edge k` expands to `53.5/58.6`, `in_Q` drops to `0.369/0.348`, `ray pr = 29/32`, `pr12 = 20.0–20.8` (matching `full`), crushing `r=96` `twin` across steps 200–800 (`.0651 -> .0328 -> .0173` at `lr=3e-2`). Dropping `mprot` (`alpha=0`) matched or beat `alpha=1`; plain fixed `eta` beat `tan_pow05`.
- **Noisy small-batch check (`bs=16`, 16x noisier, `lr=5e-3`, 400 steps):** `M_{t-1}` inside `G_t^T M_{t-1}` denoises `H` with no `Y` buffer, beating both `TRACKER_BETA=0.9` and `0.0` under `G^T G Q` through step 300 (`@200 .2358`, `@300 .2051`).

| `elsa` 12L arm | s1 @200 | s1 @400 | **s1 @1000** | **s2 @1000** | `b12_r2` (s1) |
|---|---:|---:|---:|---:|---:|
| `twin` baseline (`rf=0.05`, `r=32`, `lr=2e-2`) | .0883 | .0544 | .0205 | .0193 | .844 |
| `persist_pure` (`A = G_t^T M_{t-1}`, `alpha=0, eta=0.05/0.065`, `lr=3e-2`) | .0683 | .0427 | **.0175** | — | .829 |
| `persist_pure` (`rand_init`, `alpha=1, eta=0.05`, `lr=3e-2`) | **.0636** | .0403 | **.0173** | — | .806 |
| *(ruler: `twin` `rf=0.10`, `r=64`, `lr=1e-2`)* | .0835 | .0496 | .0171 | — | .841 |
| *(ruler: `full`, `rf=1.0`, `lr=5e-3`)* | .0575 | .0347 | .0113 | — | .793 |

**`olmicro-275m-base` persistence validation (`1k` WSD, `beta=0.95`, `c=0.05`, Molegrad ON):**
Matrix optimizer state dropped **`59.9 -> 42.3 MiB`** (`-29.4%`, total `42.9` vs `60.5 MiB`, peak CUDA `2.24 GiB`), step time `0.536 s/step`, `corr = 0.00034`.

| arm | `lr` | wandb | @100 | @300 | @500 | @700 | @900 | **final @1000** | source @1000 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `twin` baseline | `2e-4` | `drl5ktg8` | 2.4294 | 2.3291 | 2.2971 | 2.2729 | 2.2627 | 2.2407 | 3.1676 |
| `twin` (hot LR) | `4e-4` | `fv0zeyzd` | 2.4098 | 2.3350 | 2.3113 | 2.2895 | 2.2816 | 2.2435 | 3.2414 |
| `persist_pure` (`alpha=1`, `eta=0.05`) | `2e-4` | `f3abayu3` | 2.4160 | 2.3151 | 2.2840 | 2.2586 | 2.2486 | 2.2354 | **3.1511** |
| `persist_pure` (`alpha=1`, `use_rs=0` no `R_s`) | `4e-4` | `f3d5plbc` | 2.3933 | 2.3081 | 2.2799 | 2.2559 | 2.2516 | 2.2290 | 3.2124 |
| `persist_pure` (`alpha=1`, upper LR bracket) | `8e-4` | `av4yrt96` | 2.4163 | 2.3276 | 2.3060 | 2.2926 | 2.2868 | 2.2518 | 3.3185 |
| `persist` (`a80593d`, 6-step `G_T`, s1 / s2) | `4e-4` | `dup0biox` / `eml0o81o` | 2.3924 | 2.3016 | 2.2720 | 2.2517 | 2.2525 | 2.2311 / 2.2235 | 3.2064 / 3.2009 |

Skipping `R_s` transport correction on bf16 (`f3d5plbc`) diverged past step 700 (`+0.0030` target, `+0.0048` source vs `u90wpsjb` `2.2260 / 3.2076`), so `R_s = retract(Q^T Q_+)` stays.

### Post-persistence component audit: tracker polar, `G_T` retract, `Z` norm, Aurora, `rand_init`, TF32 Gram & probes (2026-12-06)

**`elsa` 12L pretraining (`r=32`, `lr=3e-2`, `1k` steps, `bs=256`, `seed=1`):**

| arm | @200 | @400 | @600 | @800 | @1000 | `b12` | `pr12` | `spd` | `max o_err` | `gt_cond` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shipped` (`polar(H)` + 6-step `G_T`) | 0.0684 | 0.0426 | 0.0364 | 0.0329 | **0.0169** | 0.832 | 19.0 | 0.0679 | 2.1e-5 | 1.005 |
| `retract1` (`polar(H)` + 1-step `retract(G_T)`) | 0.0685 | 0.0434 | 0.0364 | 0.0339 | **0.0177** | 0.828 | 19.1 | 0.0679 | **2.6e-6** | 1.005 |
| `ns2_retract1` (2-step NS on `H`) | 0.0699 | 0.0462 | 0.0380 | 0.0347 | 0.0189 | 0.818 | 19.7 | 0.0435 | 2.8e-6 | 1.008 |
| `nopolar_frob` (`eta=0.035 / 0.07 / 0.14`) | .0742/.0725/.0813 | .0475/.0535/.0522 | .0390/.0421/.0444 | .0353/.0374/.0403 | .0197/.0204/.0199 | .784–.815 | 20.6–21.8 | .035–.125 | 2.6e-6–4.1e-4 | 1.04–1.62 |
| `nopolar_col` (`eta=0.05 / 0.07`) | .0738/.0758 | .0470/.0523 | .0392/.0424 | .0352/.0373 | .0186/.0196 | .795/.811 | 20.4/21.0 | .049/.068 | 2.6e-6/3.3e-6 | 1.07/1.14 |
| `z_raw` (unnormalized `Z`) | 0.0675 | 0.0457 | 0.0387 | 0.0352 | 0.0180 | 0.820 | 19.7 | 0.0680 | 2.7e-6 | 1.005 |
| `z_softclip` (`Z / max(||Z||, ema)`) | 0.0687 | 0.0439 | 0.0375 | 0.0340 | 0.0182 | 0.835 | 19.0 | 0.0678 | 2.7e-6 | 1.005 |
| `no_aurora` (plain `newton_schulz`) | 0.0798 | 0.0482 | 0.0419 | 0.0374 | 0.0189 | 0.847 | 17.4 | 0.0677 | 2.7e-6 | 1.005 |
| `rand_init` (random frame init) | 0.0665 | 0.0446 | 0.0393 | 0.0340 | 0.0184 | 0.825 | 20.1 | 0.0680 | 2.0e-6 | 1.005 |

- **`polar(H)` is essential:** Even under `G_t^T M_{t-1}`, `H` has effective rank `2.19–3.01 / 32` (`top1 / ||H|| = 0.725–0.806`, median `cond = 273–5009`, `10^7` at step 10). Dropping polar or cutting to 2 NS steps starves the other ~30 planes.
- **Aurora row-balancing stays:** Dropping it costs `+0.0113` at step 200 and `+0.0012` final.

**`olmicro-275m-base` 1k WSD validation (`lr=4e-4`, `c=0.05`, `beta=0.95`, Molegrad ON):**

| arm | seed | wandb | @100 | @200 | @400 | @600 | @800 | @900 | **final target** | target p50 | **source** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `retract1` (1-step `G_T`, `range_finder`) | 1 | `zonpa8jm` | 2.3923 | 2.3413 | 2.2842 | 2.2653 | 2.2432 | 2.2400 | **2.2235** | 2.1963 | **3.1920** |
| `retract1` (1-step `G_T`, `range_finder`) | 2 | `olmicro-275m-a-retract1-s2` | — | — | 2.2840 | — | — | — | **2.2228** | 2.1935 | **3.2007** |
| **`rand_init + retract1 + ieee` (shipped)** | 1 | `9gd2z9v7` | 2.3954 | **2.3374** | 2.2842 | 2.2657 | 2.2447 | 2.2414 | **2.2239** | **2.1884** | **3.1967** |
| `z_raw + retract1` | 1 | `z6sfiqq5` | 2.3961 | 2.3363 | 2.2827 | 2.2644 | 2.2430 | 2.2396 | 2.2231 | 2.1952 | 3.2020 |

- **1-step `retract(G_T)` (`3f7c05f`):** Improves 2-seed mean from `2.2273 / 3.2037` to **`2.2231 / 3.1964`** (seed spread `0.0076 -> 0.0006`), `8x` more orthonormal in fp32 (`2.6e-6` vs `2.1e-5`), and `+3.1%`–`+6.9%` faster on `r >= 64` blocks (`olmicro-275m` MLP `3.09 -> 2.88 ms`, `nanodit` MLP `4.73 -> 4.51 ms`, `olmicro-1.4b` MLP `15.33 -> 14.86 ms`).
- **TF32 Gram precision fix (`3a037be`):** Under `allow_tf32=True`, 10-bit TF32 on `tall.mT @ tall` for ill-conditioned `H` (`sv = [0.9996, 0.0177, ..., 3.1e-4]`) drove `g_min = -1.035e-5`, blowing up the quintic polynomial (`||C||_2 = 14,777`, `sv_max(U_H) = 16.34`). Running Gram and closing products under `ieee_fp32()` drops `g_min` to `-5.1e-8` and `sv_max` to **`1.024`** at `~0.5–1.0 ms/step` overhead (`< 0.2%` of `olmicro-275m`).
- **Random frame init (`a3ca4ec`):** Matches `range_finder` on final target (`2.2239` vs `2.2235`, best p50 `2.1884`) while retiring `range_finder` and all first-step Molegrad fit hooks.
- **`Z / ||Z||_F` kept (PLAN V1):** `z_raw` gave up `+0.010` source (`3.2020` vs `3.1920`), trailed on `elsa`, and drops burst protection.
- **Molegrad `PROBES = 16` removed (`18a4a34`):** Linear backward microbench (`T=4096`) sped up `+9.1%` (`olmicro-275m` attn `0.090 -> 0.082 ms`), `+10.2%` (`olmicro-275m` MLP `0.309 -> 0.278 ms`), `+12.6%` (`nanodit` attn `0.136 -> 0.118 ms`), `+3.4%` (`nanodit` MLP), `+2.6%` (`olmicro-1.4b` attn).

### Olmicro-1.4B scale validation: 1k WSD LR bracket (2026-12-06)

`allenai/olmicro-1.4b-base` (`fa0993b`), shipped persistence-aim UsuiTrack (`Molegrad` ON, `rank_fraction=0.05`, `r ∈ [16, 192]` crossing `KERNEL_RANK=96`, 192 matrices / 185 fallbacks, `beta=0.95`, `bs16 x 1024`, `12,228` supervised tok/step, WSD 100 warmup + 100 linear decay to `0.0`, seed 1, `outputs/olmicro_1.4b_wsd*_s1.log`). Initial losses: `2.1872` target / `2.5174` source. Wall speed `2.87–2.89 s/step` (`~5,700 tok/s`), peak CUDA `6.83–6.98 GiB` alloc (`7.19–7.70 GiB` reserved), state `365.8 MB` (`363.3 MB` matrix + `2.5 MB` fallback; memory-matched LoRA is `r=52`, `343.8 MiB`), `nonfinite_grads = 0`.

| `lr` | steps | wandb | @100 | @200 | @300 | @500 | @700 | @900 | **final target** | target p50 | **source @final (`Δ`)** | `cos @plateau` (`@end`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `5e-5` | 1k | `ymqlc5m7` | 1.7811 | 1.6976 | 1.6768 | 1.6815 | 1.6796 | 1.6724 | **1.6677** | **1.6566** | **2.6549 (`+0.1375`)** | `+0.0052` (`+0.0277`) |
| `1e-4` | 1k | `xdhgg35r` | 1.7363 | 1.6765 | 1.6724 | 1.6804 | 1.6777 | 1.6695 | **1.6644** | **1.6580** | **2.6806 (`+0.1632`)** | `-0.0027` (`+0.0198`) |
| `2e-4` | 1k | `y9p03q6x` | 1.7034 | 1.6829 | 1.6863 | 1.6914 | 1.6984 | 1.6961 | 1.6843 | 1.6813 | 2.7353 (`+0.2179`) | `-0.0068` (`+0.0190`) |
| `4e-4` | 500 | `qs0okos2` | 1.7016 | 1.7205 | 1.7173 | 1.7087 | — | — | 1.7087 | 1.7027 | 2.7371 (`+0.2196`) | `-0.0071` (`+0.0210`) |

Optimum on `1.4B` sits cleanly at `5e-5`–`1e-4` (`4x` below `275m`'s `4e-4`): `1e-4` wins mean target (`1.6644`), `5e-5` edges median `p50` (`1.6566`), cuts source drift by `-0.0257`, and stays cosine-positive throughout. `2e-4` and `4e-4` overheat on the plateau (`4e-4` burns `+0.220` source in 500 steps and anneals `+0.044` worse than `1e-4`, ruling out a valley crossing).

### Packed zero-leakage (`synth_packed`) Olmicro-275M & Olmicro-1.4B vs. memory-matched LoRA (2026-12-07–08)

`--batching synth_packed` (`1 x 16384`, online BFD `window=64`, `99.57%` fill, `21.08` docs/step, `15,008.6` supervised tok/step `+22.7%` vs right-padded, zero cross-doc leakage via `fla` `cu_seqlens` + compiled `flex_attention` `BlockMask`), 1k WSD (100 warmup + 100 linear decay to `0.0`), seed 1, RTX 4070 SUPER bf16.

- **2×2 cross-eval diagnostic (`olmicro-275m-base`, 100 steps, `lr=4e-4`, seed 1):** Training `synth_packed` beats training `synth_right_padded_no_mask` on *both* eval sets (`val_rp`: `2.3878` vs `2.3941`, `-0.0063`; `val_pk`: `2.4257` vs `2.4324`, `-0.0067`). Full 1k packed `olmicro-275m` (`5qle1949`, `lr=4e-4`, `0.568 s/step`, `26,407` sup tok/s, `2.55 GiB` peak): target `2.8646 -> 2.2648`, source `2.7735 -> 3.0035` (`+0.2300`), `weights/norm_ratio = 1.00293`, `weights/participation` rose on all 15/15 roles (`0.42362 -> 0.42487`).
- **`olmicro-1.4b-base` (`fa0993b`) Dec 8 head-to-head vs. state-matched bf16 LoRA (`r=52`, `alpha=52`, PyTorch 2.14.1, pre-`3a2200e`):** Target starts at `2.1760`, source (packed FinePDFs/DCLM/FineWeb-Edu) at `2.3471`. Matrix+fallback state: UsuiTrack `365.8 MB` (`363.3 + 2.5 MB`) vs LoRA `r=52` `363.1 MB` (`360.5 + 2.5 MB`, `0.75%` match). `nonfinite_grads = 0` on all UsuiTrack arms. *(Superseded for public release reporting by the PyTorch 2.15 `v0.3.1` vs. fp32 LoRA `r=16, alpha=32` sweep below.)*

| arm (`olmicro-1.4b`, packed 1k WSD) | wandb | @100 | @200 | @500 | **final target @1k** | **source @1k (`Δ`)** | peak alloc (steady bwd) | state | **s/step** |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| LoRA `r=52`, `lr=1e-4` | `syop9l1m` | 1.8259 | 1.7898 | 1.7466 | 1.7277 | 2.4710 (`+0.1239`) | 7.40 GB (`7.40`) | 363.1 MB | 3.25 |
| LoRA `r=52`, `lr=2e-4` | `fhm2tpty` | 1.8119 | 1.7656 | 1.7278 | 1.7183 | 2.5057 (`+0.1586`) | 7.75 GB (`7.40`) | 363.1 MB | 3.25 |
| LoRA `r=52`, `lr=4e-4` | `ibevmc3t` | 1.7959 | 1.7522 | 1.7201 | 1.7333 | 2.5646 (`+0.2175`) | 7.75 GB (`7.40`) | 363.1 MB | 3.26 |
| **UsuiTrack + `Molegrad`, `lr=5e-5`** | `axzujhbj` | 1.7957 | 1.7161 | 1.7144 | **1.7076** | **2.4804 (`+0.1333`)** | 7.51 GB (`7.11`) | 365.8 MB | **2.95** |
| **UsuiTrack + `Molegrad`, `lr=1e-4`** | `99gib87c` | **1.7528** | **1.6960** | **1.7031** | **1.7069** | 2.5010 (`+0.1539`) | **7.24 GB** (`7.11`) | 365.8 MB | **2.95** |

LoRA's LR optimum is bracketed at `2e-4` (`4e-4` overheats after step 500 and raises source drift to `+0.2175`). At matched optimizer bytes, UsuiTrack + `Molegrad` beats LoRA's best arm on every metric simultaneously: target loss (`-0.0114` at `1e-4`, `-0.0107` at `5e-5`, already `-0.056` to `-0.070` ahead by step 200), source retention (`-0.0253` less drift at `5e-5`, `-0.0047` less at `1e-4`), step speed (`2.95` vs `3.25 s/step`, `10%` faster, `5,081` vs `4,617` sup tok/s), and steady backward VRAM (`7.11` vs `7.40 GB`). Weight norms held within `+0.03%` of init (`norm_ratio = 1.00008` at `5e-5`, `1.00026` at `1e-4`).

### Post-persistence `beta × lr` grid & `lr_eff` scaling law (2026-12-08)

Same packed 1k WSD setup (`--batching synth_packed`, `15,009` sup tok/step, `rank_fraction=0.05`, Molegrad ON, `--basis-lag-diagnostic --basis-lag-interval 10`). Because `unit_polar(M_t)` fixes per-step norm to `lr` while the EMA boosts coherent signal fraction by `sqrt((1 + beta) / (1 - beta))`, coherent displacement scales as **`lr_eff = lr * sqrt((1 + beta) / (1 - beta))`**.

**`olmicro-275m-base` 4×3 grid (`beta ∈ {0.85, 0.90, 0.95, 0.98}` × `lr ∈ {2e-4, 4e-4, 8e-4}`, seed 1, `0.565–0.568 s/step`, `nonfinite_grads = 0`, sorted by `lr_eff`):**
`source Δ` is **12/12 strictly monotonic** in `lr_eff` (`ρ = 1.000`), and target forms a clean bowl centered at `lr_eff ≈ 2.5e-3`. Windows: `e` = steps `100–250`, `p` = plateau `300–850`.

| `beta` | `lr` | wandb | `lr_eff` (`×1e-3`) | `@100` | `@500` | **final `@1k`** | **source `Δ`** | `cos_e` | `cos_p` | `crv_p` | `norm_ratio` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.85` | `2e-4` | `c5y5q0uf` | `0.70` | 2.4457 | 2.3499 | 2.3032 | `+0.1525` | `+0.0566` | `+0.0010` | 0.6846 | 1.00054 |
| `0.90` | `2e-4` | `e1sksq6k` | `0.87` | 2.4417 | 2.3222 | 2.2853 | `+0.1572` | `+0.0600` | `-0.0042` | 0.6826 | 1.00065 |
| `0.95` | `2e-4` | `mqntpgi4` | `1.25` | 2.4458 | 2.3161 | 2.2732 | `+0.1670` | `+0.0732` | `+0.0037` | 0.6780 | 1.00097 |
| `0.85` | `4e-4` | `mzw36jo5` | `1.40` | 2.4188 | 2.3086 | 2.2723 | `+0.1801` | `+0.0130` | `-0.0058` | 0.6829 | 1.00141 |
| `0.90` | `4e-4` | `kl7wm93b` | `1.74` | 2.4171 | 2.3036 | 2.2672 | `+0.1953` | `+0.0154` | `-0.0113` | 0.6801 | 1.00182 |
| `0.98` | `2e-4` | `qhxiagzj` | `1.99` | 2.4636 | 2.3081 | 2.2650 | `+0.2082` | `+0.0548` | `+0.0007` | 0.6747 | 1.00176 |
| **`0.95`** | **`4e-4`** | `8uuf33v9` | `2.50` | 2.4257 | 2.3016 | **2.2609** | `+0.2256` | `+0.0211` | `-0.0122` | 0.6753 | 1.00292 |
| `0.85` | `8e-4` | `d3i61yom` | `2.81` | 2.4109 | 2.3014 | 2.2642 | `+0.2337` | `-0.0114` | `-0.0151` | 0.6823 | 1.00401 |
| `0.90` | `8e-4` | `wyqa1unq` | `3.49` | 2.4116 | 2.3050 | 2.2695 | `+0.2638` | `-0.0113` | `-0.0161` | 0.6790 | 1.00546 |
| `0.98` | `4e-4` | `6vzx5wr2` | `3.98` | 2.4492 | 2.3110 | 2.2734 | `+0.2873` | `+0.0220` | `-0.0113` | 0.6724 | 1.00584 |
| `0.95` | `8e-4` | `7xdbmkjh` | `5.00` | 2.4274 | 2.3183 | 2.2875 | `+0.3361` | `-0.0061` | `-0.0157` | 0.6732 | 1.00954 |
| `0.98` | `8e-4` | `igt815cb` | `7.96` | 2.4718 | 2.3606 | 2.3358 | `+0.4536` | `-0.0028` | `-0.0154` | 0.6689 | 1.02034 |

**Matched-`lr_eff ≈ 2.50e-3` ridge on `olmicro-275m-base`:**
`0.90 @ 5.7e-4` (`qyhb9dfp`, clean: `2.2612 / +0.2233`, `crv_p 0.6793`, `cos_p -0.0143`), `0.95 @ 4e-4` (`8uuf33v9` clean `2.2609 / +0.2256`; `dfmwxa6u` burst `max_pgn=20,869` → `2.2669 / +0.2298`, `crv_p 0.6750`), `0.98 @ 2.5e-4` (`lp639qqr` / `8nh8szws`, both hit bursts `2,101` / `6,024` → `2.2663 / 2.2655`, `+0.2306 / +0.2308`, straightest `crv_p 0.6731`, healthiest `cos_p -0.0066`), `0.99 @ 1.8e-4` (`dbq7suqu`, clean: `2.2652 / +0.2297`, `crv_p` reverses upward to `0.6772`, `lag_p` drops `0.2287 → 0.2258` — past the staleness knee at `τ = 100`). Note: `275M` exhibited occasional backward gradient bursts (`10^2–10^5×`) on normal prose batches (`11/16` packed runs plus right-padded `zonpa8jm` and `dup0biox`), poisoning unclipped fallback `StochasticAdamW(betas=(0.9, 0.99))` moments and costing `+0.004–+0.006` target / `+0.004` source (controlled clean-vs-burst pair `8uuf33v9` vs `dfmwxa6u` diverged `+0.010` at step 700 right on the burst).

**Post-fix `275M` head-to-head (`3a2200e`: `zlib` loop filter + `--fallback-grad-clip-norm 10.0` + fallback `betas=(0.95, 0.95)`):**
`0.95 @ 4e-4` (`ajr9io2u`, hit `23,833` burst `@750`) finished **`2.2602 / +0.2258`** (`@100 2.4296`, `@500 2.3026`, `@900 2.2701`, `cos_p -0.0116`, `crv_p 0.6747`, `norm_ratio 1.00292`, matching burst-free `8uuf33v9`), and `0.98 @ 2.5e-4` (`rku70wkx`, hit `2,869` burst `@475`) finished **`2.2600 / +0.2278`** (`@100 2.4617`, `@500 2.3062`, `@900 2.2664`, `cos_p -0.0080`, `crv_p 0.6714`, `norm_ratio 1.00255`, recovering `-0.0063` target over unclipped `lp639qqr`). Fallback clipping + `(0.95, 0.95)` neutralizes the `275M` bursts completely; because `0.98` ties `0.95` on `275M` (`-0.0002` target, `+0.0020` source), library default `beta` remains `0.95`.

**Burst-free `olmicro-1.4b-base` packed verification at matched `lr_eff ≈ 0.625e-3` (`max_pgn ≤ 0.068`, `nonfinite_grads = 0` on all 3 arms):**

| `beta` | `lr` | wandb | `lr_eff` (`×1e-3`) | `@100` | `@200` | `@300` | `@500` | `@900` | **final `@1k`** | **source `Δ`** | `cos_e` | `cos_p` | `crv_p` | `norm_ratio` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.90` | `1.43e-4` | `y3k5gns7` | `0.623` | **1.7379** | 1.7032 | 1.7179 | 1.7072 | 1.7162 | 1.7112 | `+0.1557` | `+0.0415` | `+0.0030` | 0.6854 | 1.00032 |
| `0.95` | `1.00e-4` | `99gib87c` | `0.624` | 1.7528 | **1.6960** | 1.7076 | 1.7031 | 1.7123 | 1.7069 | `+0.1539` | `+0.0542` | `+0.0073` | — | 1.00026 |
| **`0.98`** | **`6.30e-5`** | `ibi64guv` | `0.627` | 1.7858 | 1.7042 | **1.6954** | **1.7018** | **1.7043** | **1.7030** | **`+0.1534`** | `+0.0693` | **`+0.0179`** | **0.6847** | **1.00020** |

On burst-free `1.4B`, `lr_eff` matched `source Δ` within `0.002` across `0.90 → 0.98`, and **`beta = 0.98` strictly Pareto-dominated both `0.95` and `0.90`**: `-0.0039` target vs `0.95` (`-0.0082` vs `0.90`, `-0.0153` vs state-matched LoRA `r=52`), slightly better retention (`+0.1534`), tighter `norm_ratio` (`1.00020`), `6×` higher plateau `cos_p` (`+0.0179` vs `+0.0030`), and nearly half the plateau bounce (`1.695 → 1.704` vs `1.696 → 1.712`). Because `crv_p` barely shifted (`0.6854 → 0.6847`), the `1.4B` gain comes mainly from cutting raw `lr` by `2.27×` at constant coherent travel `lr_eff`, keeping sharp channels well below the stability ceiling while smoothing `M_{t-1}`.

### Coherence-scaled Grassmann step `eta_t` (`follow_eta`, 2026-12-08–09)

Motivation & Stage 0 pruning (`outputs/olmicro_1.4b_packed_p500_stage0a_anatomy_s1.log`, `stage0b_freeze150_s1.log`):
- Freezing `Q` at step 150 (`freeze:150`) still bounced `+0.0122` (`1.6992 → 1.7114`, identical to moving `1.6993 → 1.7116`), proving the `1.4B` constant-LR plateau bounce is weight dynamics rather than frame drift.
- On plateau, per-plane temporal coherence $P_t$ collapses uniformly below white noise (`P_p50 = 0.021 < 0.0256`, only `3–5% > 2×` noise) because stepping along `M_t` cancels the mean gradient inside `Q`.
- `H_eq = H (M^T M)^{-1/2}` is a no-op (`cos(U_H, U_{H_eq}) = 0.988–0.992`); raw `H` without `polar` oscillates (`1.4B @25`: `H_cos = -0.208` vs `uH_cos = +0.054`); long-memory tangent EMA `Y_U` (`beta_h = 0.95`) overshoots on `275M` (`+0.0085` to `+0.0157` worse loss, `cos = -0.026`); braking `eta` below `0.07` on plateau hits the static-LoRA trap (`mlin_e004`: `+0.0012` target, `+0.0089` source; un-normalized `mlin`/`mquad`: `+0.0094`/`+0.0182` target, `+0.0200`/`+0.0276` source).

Across all four regimes (seed 1), white-noise-normalized linear coherence scaling $\eta_t = \operatorname{clamp}(0.07 \cdot m_{\text{coh}} / \sqrt{p_{\text{noise}}},\; \max=0.30)$ (`s1a_mlin_norm`) is the sole formula beating constant `eta = 0.07` everywhere with zero regressions (`s1b_mquad_norm` edges `275M` 1k WSD and `srcΔ`, but loses `elsa bs=256` and gives back `1.4B @150–@400` because squaring holds `eta = 0.30` past step 50):

| benchmark | arm | `@50` | `@100` | `@200` | `@250` | `@500` | **final** | **source `Δ`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `elsa` 12L `bs=256` (`beta=0.90`, 1k) | `base` (`0.07`) | — | — | — | — | — | `0.0174` | `b12=0.827` |
| `elsa` 12L `bs=256` (`beta=0.90`, 1k) | **`follow_eta` (`mlin_norm`)** | — | — | — | — | — | **`0.0173`** | `b12=0.818` |
| `elsa` 12L `bs=16` (`beta=0.90`, 400) | `base` / **`mlin_norm`** / `mquad_norm` | — | — | — | — | — | `0.1683` / **`0.1675`** / **`0.1675`** | — |
| `olmicro-275m` packed 1k WSD (`4e-4`) | `base` (`0.07`) | — | 2.4294 | 2.3641 | — | 2.3023 | 2.2607 | `+0.2274` |
| `olmicro-275m` packed 1k WSD (`4e-4`) | **`follow_eta` (`mlin_norm`)** | — | 2.4208 | **2.3608** | — | **2.3022** | **2.2590** | `+0.2223` |
| `olmicro-275m` packed 1k WSD (`4e-4`) | `mquad_norm` | — | **2.4192** | 2.3616 | — | 2.3023 | **2.2584** | **`+0.2183`** |
| `olmicro-1.4b` packed 500p (`1e-4`) | `base` (`stage0a`) | 1.9106 | 1.7587 | 1.6989 | 1.6993 | 1.7050 | 1.7050 | `+0.1221` |
| `olmicro-1.4b` packed 500p (`1e-4`) | **`follow_eta` (`mlin_norm`)** | **1.9007** | **1.7539** | **1.6972** | **1.6970** | **1.7039** | **1.7039** | **`+0.1192`** |
| `olmicro-1.4b` packed 500p (`1e-4`) | `mquad_norm` | 1.9009 | 1.7562 | 1.6991 | 1.6991 | 1.7044 | 1.7044 | **`+0.1182`** |

Follow-up formula probes on shipped `969900d` (2026-12-09, `outputs/stage2_anatomy_275m_s1.log`, `stage2_elsa_screen.log`, `olmicro_275m_packed_p500_s2_*_s1.log`):
- **Hard `polar(H)` beats Tikhonov bounded singular values** $F_\lambda(H) = H(H^\top H + \lambda^2 \sigma_{\text{rms}}^2 I)^{-1/2}$ everywhere. `H` is heavy-tailed (`max / p50 ≈ 40–250×`), yet all four singular-value quartiles carry positive next-step forward signal (`1.25–59×` random energy on `275M` plateau). Even gentle $\lambda = 0.15$ starved ~85% of planes during startup (`275M @50: 2.5372 vs 2.5246`, `@500: 2.3039 vs 2.3022`) and degraded noisy `elsa bs=16` monotonically (`0.1675 → 0.1713 → 0.1738`), even with plateau RMS speed matched.
- **Flooring `eta_t` at `0.07` (`min=0.07`) is unnecessary.** Across all 80 tracked `275M` matrices on plateau, `eta_t` stays tightly in `[0.062, 0.076]` (`p50 = 0.068–0.070`); flooring tied `shipped` to 4 decimals on `275M` (`2.3022` vs `2.3022`) and `elsa bs=16` (`0.1675`), and slightly trailed on `elsa bs=256` (`0.0180` vs `0.0178`).

### nGPT v4 schedules (`log15` / `1 - sqrt(r)`) and bounded Aurora (`D_ii = 1 / max(a_i, k mean(a))`) (2026-12-12)

Evaluated `arXiv:2608.01284v4` (*Training nGPT*, Dec 2026) schedules (`log15` with `rho=0.15`, Tencent HY `1 - sqrt(r)` `msqrt`) against WSD, and bounded Aurora row balancing (`D_ii = 1 / max(a_i, k * mean(a))`) against shipped hard Aurora (`k=0`).

**`elsa` 12L mixture pretraining (5k steps, `d=256`, `rf=0.05`, `bs=256`, `warmup=250`, bf16, seed 1, `outputs/probe_elsa_5k_alr_aurora.log`):**

| arm | `sched` | `usui_lr` | `k` | `gap @5k` | `b6` | `b12` | `fc12` | `pr12` | `nr` | `sr` | `part` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wsd_003` | `wsd` | `0.030` | `0.0` | 0.0107 | 0.353 | 0.896 | 0.944 | 34.6 | 1.000 | 0.122 | 0.256 |
| `log15_same` | `log15` | `0.030` | `0.0` | **0.0069** | **0.406** | 0.890 | 0.950 | **25.8** | 0.988 | 0.120 | **0.263** |
| `log15_mid` | `log15` | `0.050` | `0.0` | 0.0073 | 0.404 | 0.901 | **0.952** | 26.1 | 1.000 | 0.120 | 0.259 |
| `log15_auc` | `log15` | `0.075` | `0.0` | 0.0074 | 0.364 | 0.903 | 0.950 | 30.9 | 1.000 | 0.122 | 0.259 |
| `msqrt_auc` | `msqrt` | `0.077` | `0.0` | 0.0075 | 0.377 | **0.904** | 0.951 | 33.1 | 1.000 | 0.122 | 0.262 |
| `aurora_k05` | `wsd` | `0.030` | `0.5` | 0.0102 | 0.362 | 0.897 | 0.946 | 31.2 | 1.000 | 0.119 | 0.253 |
| `aurora_k10` | `wsd` | `0.030` | `1.0` | 0.0100 | 0.355 | 0.896 | 0.945 | 29.7 | 1.000 | 0.118 | 0.252 |

**`olmicro-275m-base` packed 1k WSD/schedule/Aurora sweep (`beta=0.95`, `rf=0.05`, Molegrad ON, seed 1, init target `2.8647` / source `2.7736`, `outputs/olmicro275_alr_*_s1.log`):**

| arm | `lr` | `k` | **final target @1k** | **source `Δ`** | `norm_ratio` | `sr` | `part` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wsd-4e4` | `4e-4` | `0.0` | 2.2603 | `+0.2213` | 1.00290 | 0.10724 | 0.42487 |
| `log15-4e4` | `4e-4` | `0.0` | 2.2780 | `+0.1582` | 1.00082 | — | — |
| `log15-8e4` | `8e-4` | `0.0` | 2.2626 | `+0.2100` | 1.00255 | 0.10723 | 0.42471 |
| **`msqrt-8e4`** | `8e-4` | `0.0` | **2.2610** | **`+0.2068`** | **1.00239** | 0.10721 | 0.42463 |
| `aurora-k05` | `4e-4` | `0.5` | **2.2593** | `+0.2196` | 1.00290 | 0.10725 | 0.42490 |
| `aurora-k10` | `4e-4` | `1.0` | 2.2628 | `+0.2300` | 1.00288 | 0.10727 | 0.42494 |

- **Moment row-norm tails explain why `k=1.0` fails on real LLMs:** On `olmicro-275m`, MLP `(20, 5120, 96)` and linear-attn/QKV `(24, 1024, 32)` / `(16, 2048, 64)` moments have `28.7–53.4×` outlier rows early (`12.7–20.0×` at step 500) and `25–45%` of rows `< 0.5× mean`; those outliers drag `mean(a)` above ~65% of normal rows, turning `k=1.0` Aurora off across the active body (`+0.0025` target, `+0.0087` source vs `wsd-4e4`). `k=0.5` beats today's `wsd-4e4` cleanly across checkpoints (`-0.0010` target, `-0.0017` source) but overlaps the earlier shipped `follow_eta` run (`2.2590 / +0.2223`) within single-seed noise; bounded Aurora remains open in `PLAN.md` pending real pretraining row-tail reads and outlier-decoupled tests (`polar.py` stays untouched meanwhile).
- **Schedules:** `log15` and `1 - sqrt(r)` beat WSD on fixed-horizon 5k `elsa` (`-35%` gap, `-8.8` `pr12`) and `msqrt-8e4` strictly Pareto-dominated `log15-8e4` on `olmicro-275m` (`2.2610 / +0.2068`, matching WSD target with `-0.0145` less source drift), but both bake the total horizon `T` into the curve and cannot extend cleanly from a stable checkpoint (`40k → 200k`), so WSD stays the default for extendable pretraining.

### Target-radius angular step (`target_rad`), real pretraining Aurora ablation & HarMax (`genome_train` `v2` + `belief_train`, 2026-12-13)

**1. `genome_train` `v2` (`prokaryote_evo2` chunk-shuffled, `44.90M` / `99.8%` UsuiTrack across 3 rank tiers: `kv [64,512]` full `r=64`, `q/o [512,512]` `r=32`, `mlp [2048,512]` `r=64`; 2,500 steps WSD, 250 warmup, 500 cooldown, `bs=16x1`, `seq_len=2048`, `beta=0.95`, `adamw lr=3e-3`, `seed=1`, `869–884s`, wandb `pink-marker/usui-genome`, `outputs/genome_prok_v2_*_s1.json`):**

| arm | loss / rule / `lr` | Aurora | `@500` | `@1500` | `@2000` | **`nll @2500`** (`bpb`) | `ctx_gain` | `codon` (`cos/dist`) | `nr` (`kv/q/o/mlp`) | `sr` (glob) | `part` (glob) | `cos @end` |
|---|---|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|
| `ce-fix008` | CE `fixed` `0.008` | `k=0.0` | 3.8294 | 3.7928 | 3.7836 | `3.7600` (`1.8082`) | `+0.0587` | `+0.334 / 0.818` | `1.00 / 0.66 / 0.41 / 0.85` | `0.123` | `0.321` | `-0.035` |
| `ce-rad004` | CE `rad` `0.004` | `k=0.0` | 3.8257 | 3.7859 | 3.7788 | `3.7583` (`1.8074`) | `+0.0589` | `+0.338 / 0.813` | `0.99 / 0.98 / 0.82 / 0.98` | `0.119` | `0.298` | `-0.038` |
| **`ce-rad006`** | **CE `rad` `0.006`** | **`k=0.0`** | 3.8252 | 3.7863 | 3.7797 | **`3.7564`** (`1.8065`) | **`+0.0614`** | `+0.344 / 0.810` | **`1.00 / 1.00 / 0.99 / 1.00`** | `0.110` | `0.267` | `-0.042` |
| `ce-rad010` | CE `rad` `0.010` | `k=0.0` | 3.8278 | 3.7951 | 3.7901 | `3.7612` (`1.8088`) | `+0.0592` | `+0.361 / 0.796` | `1.00 / 1.00 / 1.00 / 1.00` | `0.102` | `0.234` | `-0.049` |
| `rad006-noau` | CE `rad` `0.006` | none | 3.8262 | 3.7871 | 3.7827 | `3.7599` (`1.8081`) | `+0.0599` | `+0.351 / 0.806` | `1.00 / 1.00 / 1.00 / 1.00` | `0.113` | `0.277` | `-0.046` |
| `rad006-au05` | CE `rad` `0.006` | `k=0.5` | 3.8268 | **3.7840** | **3.7784** | **`3.7564`** (`1.8064`) | `+0.0596` | `+0.339 / 0.813` | `1.00 / 1.00 / 0.99 / 1.00` | `0.111` | `0.268` | `-0.042` |
| `rad006-au10` | CE `rad` `0.006` | `k=1.0` | 3.8249 | 3.7881 | 3.7801 | `3.7581` (`1.8072`) | `+0.0613` | `+0.350 / 0.807` | `1.00 / 1.00 / 1.00 / 1.00` | `0.112` | `0.271` | `-0.044` |
| `hx-rad006` | HarMax `rad` `0.006` | `k=0.0` | 3.8305 | 3.7933 | 3.7855 | `3.7621` (`1.8092`) | `+0.0580` | **`+0.375 / 0.791`** | `1.00 / 1.00 / 1.00 / 1.00` | **`0.119`** | **`0.289`** | `-0.047` |

- **`target_rad` (`ΔW = -θ · R_target · O_t`, `R_target = sqrt(fan_out)`):** Fixes `"fixed"`'s `4.0×` within-model angular mismatch (`kv 1.00×`, `mlp 0.354×`, `q/o 0.250×`), grows all 3 non-zero roles to `1.000` in exact lockstep (`@500: 0.763/0.731/0.760 → @1000: 0.994/0.964/0.978`), forms a clean bowl centered at `θ = 0.006 rad` (`0.34°`), and beats `ce-fix008` by `-0.0036` NLL (`+0.0027` `ctx_gain`).
- **Real pretraining row tails & Aurora spectrum:** On `genome_train` `v2` (`outputs/wave1_rows_and_belief_rad.log`), row tails sit at `max/mean = 2.1–8.0×` (`16.5×` early peak on `mlp_up/gate`, where `15–21%` of rows lie `< 0.5·mean` carrying `1.8%` of `||M||_F^2`, and `54–61%` of all rows lie `< 1.0·mean` carrying `21–40%` of energy). Dropping Aurora (`no_aurora`) costs `+0.0035` NLL (`3.7599`), `k=1.0` loses half of Aurora's benefit (`+0.0017`, `3.7581`), and `k=0.5` leads the plateau by `-0.0013`–`-0.0023` while tying shipped `k=0.0` to `0.0000` final (`3.7564` vs `3.7564`, identical `sr/part/cos/mpr`).
- **HarMax vs CE at matched `nr = 1.000`:** Identical wall time (`884s` vs `870s`) and sink usage (`0.028/0.017` vs `0.026/0.018`), `+8.2%` higher global `sr` (`0.119` vs `0.110`; `kv +15.5%`) and `part` (`0.289` vs `0.267`; `mlp +12.3%`), and sharpest genetic-code clustering (`+0.375 / 0.791`), at `+0.0057` NLL (`+0.0027 bpb`).

**2. `belief_train` rank-invariance falsification (`12L d=256`, 2.5k WSD, `bs=256`, `beta=0.9`, `seed=1`, `outputs/belief_rad_rf_invariance_s1.json`):**

| arm (`rf=0.05` anchor: `fixed 0.020 == rad 0.00707`) | `rf` (`r`) | `nr @500` | `nr @1500` | `nr @2500` | `gap @2000` | **`gap @2500`** | `fc12` | `pr12` | `cos @1000` | `sr @2500` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anchor` (shared) | `0.05 (32)` | `0.643` | `0.953` | `0.979` | `0.0253` | `0.0112` | `0.949` | `18.8` | `-0.061` | `0.122` |
| `fixed` `lr=0.020` | `0.10 (64)` | `0.733` | `0.975` | `0.987` | `0.0267` | `0.0102` | `0.954` | `21.8` | `-0.062` | `0.153` |
| **`rad` `θ=0.00707`** | **`0.10 (64)`** | **`0.654`** | **`0.955`** | **`0.981`** | **`0.0244`** | **`0.0098`** | **`0.954`** | **`20.9`** | **`-0.059`** | **`0.162`** |
| `fixed` `lr=0.020` | `1.00 (256)` | `0.990` | `0.996` | `1.000` | `0.0363` | `0.0106` | `0.902` | `19.2` | `-0.114` | `0.243` |
| **`rad` `θ=0.00707`** | **`1.00 (256)`** | **`0.660`** | **`0.967`** | **`0.984`** | **`0.0184`** | **`0.0071`** | `0.909` | **`17.3`** | **`-0.078`** | `0.209` |

Under `target_rad`, one fixed scalar `θ = 0.00707 rad` holds `norm_ratio` invariant across `r = 32 → 64 → 256` (`0.643/0.654/0.660` @500) and improves `gap` monotonically (`0.0112 → 0.0098 → 0.0071`, `-33%` vs `fixed` at `full`), whereas `fixed` overheats `full` by `2.83×` (`cos = -0.114`, finishing worse than `r=64`).

### Smooth `eigh`-free post-polar alignment gate (`soft_raw`, 2026-12-14)

4-model validation (seed 1) comparing raw `G_t^T M_{t-1}` (`-1`), binary `eigh` post-polar hold (`P_+(S_{t-1})`), smooth `eigh`-free `soft_raw` (`D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})`, `s = S / ||S||_F`, `tau = 0.5 / r`; shipped `1174457`), and AB2 midpoint aim (`arm/ab2` `50cd86e`):

| lane (metric, lower is better) | `raw` (`-1`) | `hold_gate` (`eigh`) | **`soft_raw` (`eigh`-free)** | `ab2` (`arm/ab2`) |
|---|---:|---:|---:|---:|
| `belief_train` (`gap @2.5k`, `r=32`, `0.00707 / 0.90`, `outputs/design_space/crossed/`) | `0.0112` (`234s`) | **`0.0098`** (`271s`) | `0.0110` (`249s`, `cap 0.412`) | `0.0113` (`250s`, `b12 0.875`) |
| `olmicro-275m` (`tgt / Δsrc @1k`, `4e-4 / 0.95`, `outputs/olmicro275_packed_wsd1k_*_s1.log`) | **`2.2609 / +0.2256`** | `2.2656 / +0.2328` (`txwlmh1r`, `0.570s`) | `2.2645 / +0.2347` (`fpayj6tf`, `0.557s`) | **`2.2620 / +0.2334`** (`0ya7eacn`, `0.556s`) |
| `genome_train` (`nll @2.5k`, `0.006 / 0.95`, `outputs/genome_prok_v2_ce_rad006_*_s1.json`) | `3.7564` (`870.5s`) | `3.7551` (`tvh6cvt9`, `888.5s`) | **`3.7542`** (record, `57ab5bkf`, `881.6s`) | `3.7557` (`3n2dd587`, `880.4s`) |
| `nanodit` (`HO / LU @6k`, `0.0025 / 0.98`, `rf=0.10`, seed 41) | `1.22979 / 1.27274` (`482.2 img/s`) | `1.22558 / 1.26891` (`448.0 img/s`) | **`1.22464 / 1.26808`** (`469.2 img/s`, `ada SV1 45.4%`) | — (120-step `cap 0.718`, `453.9 img/s`) |

- **Post-polar vs pre-polar (`belief_train`, matched `0.00707 / 0.90`, `outputs/belief_hold_prepolar*_rf005_s1.json`):** post-polar exact `eigh` (`0.0098`) beat both pre-polar zero-`eigh` (`0.0105`) and pre-polar exact `eigh` (`0.0109`), proving wall shielding inside `polar(H)`.
- **Un-whitened `S_raw` vs whitened `S_cos` (`outputs/tools/aim_sensor_probe.py`):** `S_cos = EMA(sym(polar(M)^T polar(Z)))` had `0.007` correlation with true capture velocity (`0.97×` white-noise floor), whereas `S_raw` had `0.30` (`1.46×` above noise floor).
- **`v0.3.1` (`1174457`, folded `C_H (tan η D)` + CUDA `bmm(out_dtype=fp32)` + free `tr(K)` cosine) `olmicro-1.4b` packed 1k WSD vs. fair fp32 LoRA `r=16, alpha=32` (2026-12-15–16, PyTorch `2.15.0+cu134`, `3a2200e` `synth_packed` `15,012.7` sup tok/step, `99.60%` fill, seed 1, init target `2.1759` / source `2.3471`, `outputs/olmicro_1.4b_packed_wsd1k_v031_*_s1.log`):**
  LoRA uses standard PEFT `r=16, alpha=32` with fp32 adapter weights + fp32 AdamW (`betas=(0.9, 0.99)`), bf16 per-matmul adapter casting (`_AmpLoraLinear` + `cast_input_dtype_enabled=False`, matching `Trainer(bf16=True)` AMP), zero quantization, in the exact same `torch.compile` + CCE harness over the same 192 linear matrices (`224.4 MB` state = `74.0 MB` fp32 adapters + `147.9 MB` fp32 AdamW + `2.5 MB` fallback). UsuiTrack uses `beta=0.95`, `rf=0.05`, Molegrad ON, fallback `StochasticAdamW(betas=(0.95, 0.95))` (`379.5 MB` state = `377.0 MB` matrix including `13.7 MB` fp32 `alignment` + `2.5 MB` fallback; `nonfinite_grads = 0`):

| arm (`olmicro-1.4b`, packed 1k WSD, PyTorch 2.15) | wandb | `@100` | `@200` | `@500` | **final target @1k** | **source @1k (`Δ`)** | peak alloc | state | **s/step** |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| fp32 LoRA `r=16, α=32`, `lr=1e-4` | `7fl7scxa` | 1.8297 | 1.7978 | 1.7542 | 1.7343 | 2.4723 (`+0.1252`) | 8.23 GB | 224.4 MB | 3.23 |
| fp32 LoRA `r=16, α=32`, `lr=2e-4` (best) | `vy8mtap8` | 1.8268 | 1.7780 | 1.7339 | 1.7245 | 2.4978 (`+0.1507`) | 8.23 GB | 224.4 MB | 3.25 |
| fp32 LoRA `r=16, α=32`, `lr=4e-4` | `o3a9m048` | 1.8049 | 1.7584 | 1.7210 | 1.7292 | 2.5391 (`+0.1920`) | 8.23 GB | 224.4 MB | 3.21 |
| **UsuiTrack `v0.3.1` + `Molegrad`, `lr=5e-5`** | `6ci41dvd` | 1.7987 | 1.7181 | 1.7151 | **1.7083** | **2.4856 (`+0.1385`)** | **7.19 GB** | 379.5 MB | **2.88** |
| **UsuiTrack `v0.3.1` + `Molegrad`, `lr=1e-4`** | `klasyp0c` | **1.7546** | **1.6983** | **1.7063** | 1.7087 | 2.5091 (`+0.1620`) | **7.19 GB** | 379.5 MB | **2.88** |

  LoRA's LR optimum is cleanly bracketed on both sides at `2e-4` (`4e-4` bounces after step 500 to `1.7292` and drives source drift to `+0.1920`). UsuiTrack `lr=5e-5` beats LoRA's best arm on every axis simultaneously: `-0.0162` target (`-0.060` ahead by step 200), `-0.0122` less source drift, `13.2%` faster wall-time at matched 220W TDP (`2.824 s/step` in 100-step 220W check `outputs/olmicro_1.4b_packed_p100_v031_220w_lr5e-5_s1.log`, vs LoRA `3.25 s/step` at 220W; UsuiTrack's full 1k run used 200W at `2.88 s/step`), and `-1.05 GB` lower peak allocated VRAM (`7.19` vs `8.23 GB`; optimizer peak `4.51` vs `4.61 GB` on Dec 8), with `norm_ratio = 1.00008` (`1.00027` at `1e-4`).
- **`v0.3.1` (`1174457`) `step()` microbench** (RTX 4070 SUPER, `torch 2.15.0+cu134`, bf16, Molegrad pending leaves):
  - `olmicro-1.4b c=0.05`: `64.05 ms` (`diag=F`) / `65.83 ms` (`diag=T`), `111.0 MiB` transient (`diag` overhead cut from `+7.16 ms` to `+1.78 ms`).
  - `nanodit-d768x24 c=0.10`: `27.98 ms` (`diag=F`) / `29.66 ms` (`diag=T`), `135.6 MiB` transient (`c=0.05`: `13.99 / 16.98 ms`, `105.0 MiB`).
  - `27b-2layers c=0.05` (`r=256,480`): `63.09 ms` (`diag=F`) / `65.18 ms` (`diag=T`), `169.5 MiB` transient; `moe-1layer c=0.05` (`E=128`): `33.07 / 34.25 ms`, `169.9 MiB`.

---

## Kernel & step performance (V2 & fast-step)

### V2 kernel & transient-VRAM overhaul (`52d2c32`..`HEAD`, 2026-12-09)

RTX 4070 SUPER (`torch 2.14.1+cu132`, `triton 3.8.0`, `allow_tf32="high"`, Molegrad pending leaves, bf16 weights). Four changes: (1) `frame.follow` `T = cos Q + sin U_H` (5→2 IEEE `[d, r]` matmuls) + fused `addmm`/`baddbmm` horizontal projection and re-projection + in-place temporaries; (2) fused Triton `blend_moment` (6×→1× fp32 copies, fusing `grad_moment_cosine`), Triton `round_stochastic` (0 extra bytes), zero-copy single-entry `_batch`, block chunking of oversized 3D stacks to `BLOCK_BYTES`, and progressive `parts` draining; (3) `gram.py` v2 (in-register single-CTA `r<=64` with 0 scratch + multi-CTA upper-triangle symmetric `tf32x3` with fused `P = aI + bM + cM^2` epilogue and exact diagonal symmetrization for `r>64`, routing 2-step `_retract_gram` through it and retiring `KERNEL_RANK = 96`); (4) `write.py` v2 (`GROUP_M=8` L2 swizzle, native bf16/fp16 Tensor Core dots with fp32 accumulate on low-precision weights, 1-float unbounded partials).

| workload | `step()` `diag=F` (before → after) | `step()` `diag=T` (before → after) | peak `step()` transient (before → after) |
|---|---:|---:|---:|
| `olmicro-275m c=0.05` (`r≤64`) | `8.62 → 6.56 ms` (**-24%**) | `11.39 → 8.26 ms` (**-27%**) | `120.0 → 53.5 MiB` (**-55%**) |
| `olmicro-275m c=0.10` (`r≤128`) | `13.28 → 9.04 ms` (**-32%**) | — → `10.53 ms` | `240.0 → 109.0 MiB` (**-55%**) |
| `olmicro-1.4b c=0.05` (`r=96,160`) | `82.84 → 57.10 ms` (**-31%**) | `98.59 → 64.26 ms` (**-35%**) | `330.9 → 177.5 MiB` (**-46%**) |
| `nanodit-d768x24 c=0.10` (bounded, `r≤192`) | `38.84 → 25.30 ms` (**-35%**) | `49.36 → 28.92 ms` (**-41%**) | `344.0 → 157.1 MiB` (**-54%**) |
| `27b-2layers c=0.05` (`r=256,480`) | `83.15 → 56.69 ms` (**-32%**) | `95.59 → 62.99 ms` (**-34%**) | `251.8 → 167.5 MiB` (**-33%**) |
| `moe-1layer c=0.05` (`E=128, r=64,96`) | `42.75 → 28.45 ms` (**-33%**) | `52.30 → 33.09 ms` (**-37%**) | `482.0 → 177.9 MiB` (**-63%**) |

- **`gram.py` v2 (5-step NS):** `16×32` `0.067 → 0.031 ms` (0 MiB scratch), `24×64` `0.259 → 0.077 ms` (0 MiB), `128×64` `0.529 → 0.210 ms`, `10×96` `0.668 → 0.284 ms`, `16×128` `0.787 → 0.278 ms`, `10×192` `0.796 → 0.447 ms`, `1×480` `0.891 → 0.551 ms`, `4×480` `1.517 → 1.193 ms` (expected larger gain on H100 where `tf32x3` Tensor Cores outpace SIMT FP32 ~5×). Exact diagonal-tile symmetrization (`0.5*(acc + acc^T)`) is required so tiny rounding asymmetry does not seed non-normal quintic amplification on ill-conditioned Grams (`sv_max`: `1.288 → 1.000016` on rank-1 + `3e-4` noise).
- **`write.py` v2:** `2×(18432×5120, r=480)` `8.46 → 5.21 ms` (**-38%**) unbounded and `14.07 → 8.22 ms` (**-42%**) bounded; `1.4b` MLP bounded `4.97 → 3.04 ms` (**-39%**); lift `cos = 0.9999973` vs fp32 `O @ Q^T`.
- **Real `olmicro-275m-base` 100-step packed parity (`outputs/olmicro_275m_packed_p100_kernel_v2_s1.log`):** `@50 2.5245` vs `2.5246`, `@100 2.4209` vs `2.4209`, `nonfinite_grads = 0`, `0.5554` vs `0.5691 s/step` (`-13.7 ms/step`), optimizer peak delta `173` vs `284 MiB` (`-111 MiB`), reserved peak `-185 MB`.
- **Why Molegrad `action` (`G^T M`) stays fp32:** Probed on real `olmicro-275m` gradients across `K ∈ {1, 4, 16}` micro-batches. At `K=1`, bf16 `action` is bit-identical (`dQ cos = 1.0`). At `K=4` and `K=16`, `0.25–0.40%` bf16 accumulation error on `A` sits above `H`'s quiet singular values and gets amplified by `polar(H)` (`dQ cos p50 = 0.863 / 0.722`, min `0.607 / 0.421`). Reclaiming pending `action` VRAM on 27B/35B-A3B therefore requires stepping in the final backward hook (fast-step Ch. 4), not truncating `action` to bf16.

### V2 end-to-end `UsuiTrack.step()` benchmark: `FULL_SHARE` and `KERNEL_RANK` (2026-12-05)

Real `UsuiTrack.step()` wall time (CUDA-synced median of 12–15 steps, Molegrad `_pending` leaves for tracked matrices, `side="right"`), across `olmicro-275m` (96 mats), `olmicro-1.4b` (192 mats), and `nanodit-d768x24` (149 mats).

**`KERNEL_RANK` sweep (`FULL_SHARE = 1`):**

| model | `c` | ranks | `kr=0` (bmm) | `kr=96` | `kr=128` | `kr=160` | `kr=192` | `kr=256` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| olmicro-275m | 0.05 | `8,32,64,96` | 19.44 ms | **14.88 ms** | 14.86 ms | 14.82 ms | 14.82 ms | 14.86 ms |
| olmicro-275m | 0.10 | `8,96,128,192` | 28.66 ms | **26.89 ms** | 30.37 ms | 30.38 ms | 55.65 ms | 55.95 ms |
| olmicro-1.4b | 0.05 | `16,64,96,128,192` | 106.43 ms | **107.59 ms** | 114.26 ms | 111.80 ms | 185.38 ms | 185.45 ms |
| olmicro-1.4b | 0.10 | `16,128,160,224,256` | 152.32 ms | **152.29 ms** | 154.55 ms | 167.06 ms | 167.08 ms | 513.42 ms |
| nanodit-d768x24 | 0.05 | `32,64,96` | 24.65 ms | **17.38 ms** | 17.37 ms | 17.32 ms | 17.36 ms | 17.34 ms |
| nanodit-d768x24 | 0.10 | `32,64,96,160,192` | 41.11 ms | **36.57 ms** | 36.51 ms | 52.96 ms | 60.11 ms | 60.22 ms |

`KERNEL_RANK = 96` is optimal: single-CTA `gram.py` wins at `r <= 96` and loses to cuBLAS batched GEMM from `r = 128` up.

**`FULL_SHARE` sweep (`KERNEL_RANK = 128`; at `olmicro-275m c=0.10`, `FULL_SHARE=4` flips 30 MLP matrices to full space):**

| model | `c` | `FULL_SHARE=4` | `FULL_SHARE=2` | `FULL_SHARE=1` |
|---|---:|---|---|---|
| olmicro-275m | 0.05 | 14.89 ms / 59.9 MiB (16 full) | 14.88 ms / 59.9 MiB (16 full) | 14.87 ms / 59.9 MiB (16 full) |
| olmicro-275m | 0.10 | 67.53 ms / 223.4 MiB (46 full) | **30.40 ms / 126.9 MiB (16 full)** | 30.41 ms / 126.9 MiB (16 full) |
| nanodit-d768x24 | 0.10 | 36.13 ms / 176.0 MiB (2 full) | **36.66 ms / 171.5 MiB (0 full)** | 36.57 ms / 171.5 MiB (0 full) |

Per-shape isolation (`bmm` at `r >= 128`):
- `olmicro275 mlp_up (5120,640) x10`: full `17.68 ms / 62.5 MiB` vs tracked `r=192` **`4.96 ms / 24.8 MiB`** (`3.6x` faster, `0.40x` state).
- `nanodit mlp (3072,768) x24`: full `48.91 ms / 108.0 MiB` vs tracked `r=256` **`12.17 ms / 60.0 MiB`** (`4.0x` faster, `0.56x` state).
- `olmicro1.4b mlp (10240,1280) x10`: full `117.65 ms / 250.0 MiB` vs tracked `r=256` **`16.10 ms / 65.0 MiB`** (`7.3x` faster, `0.26x` state).
- `nanodit ada.1 (4608,768) x1`: full `2.29 ms / 6.8 MiB` vs tracked `r=192` `2.82 ms / 2.4 MiB` (`+0.53 ms`, `0.35x` state).

### Blocks, CUDA write, Gram kernel, and fused `StochasticAdamW` on `nanodit` (2026-11-16)

- **Blocks** took `nanodit` `step()` from `140 ms -> ~62 ms` (eliminating per-matrix launches).
- **CUDA write** (`usuitrack/write.py`) took `nanodit` `step()` from `79 -> 45 ms` (and LFM3 `-0.22` to `-0.6 s/step`).
- **Gram polar kernel** (`usuitrack/gram.py`, `r <= 96`) took `nanodit` `step()` from `39 -> 29 ms`.
- **Fused `StochasticAdamW`** (`usuitrack/adamw.py`, 70 tensors / 0.15M elems) took fallback `step()` from **`12.2 -> 0.5 ms`** (`11.67 -> 0.31 ms` isolated).

### 3D-stack Molegrad backward microbench (`StackedLinear` & `GroupedLinear`, 2026-12-06)

RTX 4070 SUPER, `torch 2.14.1+cu132`, bf16, full backward (`grad_x + Z + A`) against forming `G` + `project_and_aim`:

| pattern | shape | `G` path | Molegrad | speedup | grad buffer (`G -> Z+A`) |
|---|---|---:|---:|---:|---|
| `GroupedLinear` (MoE) | `E=8, T=8192, [2048x1024], r=64` | 1.315 ms | **1.102 ms** | 1.19x | `33.6 -> 3.1 MB` (`10.7x`) |
| `GroupedLinear` (MoE) | `E=16, T=8192, [2048x1024], r=64` | 1.733 ms | **1.309 ms** | 1.32x | `67.1 -> 6.3 MB` (`10.7x`) |
| `GroupedLinear` (MoE) | `E=64, T=16384, [1024x1024], r=64` | 2.727 ms | 3.005 ms | 0.91x | `134.2 -> 16.8 MB` (`8.0x`) |
| `StackedLinear` (QKV) | `k=3, T=8192, [1024x1024], r=64` | 1.512 ms | **1.132 ms** | 1.34x | — |
| `StackedLinear` (QKV) | `k=3, T=8192, [2048x2048], r=96` | 5.840 ms | **3.798 ms** | 1.54x | — |
| `StackedLinear` (GateUp) | `k=2, T=8192, [4096x1024], r=96` | 3.969 ms | **2.842 ms** | 1.40x | — |

---

## LFM3-1.7B reference numbers

### UsuiTrack against a memory-matched LoRA: LoRA forgets twice as much (2026-11-01; updated 2026-12-07)

`LiquidAI/LFM3-1.7B-Base` (`545fc8f`), 1k steps, bs16 x 1024, seed 1, `rank_fraction=0.05`, constant `lr=4e-5` (`lr_warmup_steps=50`, `lr_final_ratio=1.0`, `beta=0.95`) vs LoRA rank 56, alpha 56 (same matrix set and optimizer bytes). Target is SYNTH (starts at `1.857030`), source FineWeb-mix (starts at `2.649378`).

| arm | target @1k | source @1k | source rise | s/step | peak | state |
|---|---:|---:|---:|---:|---:|---:|
| `G` (pre-persistence, Nov 1) | 1.322008 | 2.699799 | 0.050 | 4.09 | 7.48 GB | 352.0 MB |
| molegrad (pre-persistence, Nov 1) | **1.321333** | **2.699158** | 0.050 | 3.66 | 7.47 GB | 352.0 MB |
| **persist + molegrad (shipped, `ph4wcn9l`, Dec 7)** | 1.322959 | 2.701327 | 0.052 | **3.15** | 7.48 GB | **346.9 MB** |
| LoRA `1e-4` | 1.326224 | 2.737972 | 0.089 | 3.34 | 7.64 GB | 347.4 MB |
| LoRA `2e-4` | 1.323579 | 2.761907 | 0.113 | 3.33 | 7.64 GB | 347.4 MB |

LoRA leads target early and loses the lead by step 400 (`1e-4`) or 900 (`2e-4`); its source rise is `1.7x–2.2x` UsuiTrack's (`+0.037` to `+0.061` worse). Shipped persistence-aim (`ph4wcn9l`, `outputs/lfm3_1.7b_persist_const4e-5_s1.log`, `r ∈ [16, 192]`) runs **`13.9%` faster** than Nov 1 Molegrad (`3.15` vs `3.66 s/step`, beating LoRA's `3.34 s/step` at matched state `346.9 MB`), leads `@500` (`1.3392` vs `1.3408`), and lands `+0.0016` target / `+0.0022` source vs Nov 1 at constant `4e-5` with a gentler plateau cosine (`-0.0007` at step 1000 vs `-0.0069` on `lfm3-const4e5-s1`, suggesting room for a slightly warmer LR or WSD).

### Run-to-run noise: pairing cancels the batch wiggle, not the drift (2026-10-31)

From 273 finished wandb runs (`outputs/d6/`). Eval-to-eval batch wiggle (`sigma` from second differences every 100 steps from step 300) correlates `0.94–0.98` at the same seed:

| lane | wiggle sigma, target / source | left after pairing at one seed | null-pair endpoint drift @1k (target / source) |
|---|---|---|---|
| LFM2.5 | `1.3e-3` / `1.1e-2` | `4.7e-4` / `3.0e-3` | `~1.0–1.6e-3` / `1.8–5.6e-3` |
| LFM3 | `7.1e-4` / `1.7e-3` | `1.8e-4` / `3.9e-4` | `<= 6e-4` / `<= 1.0e-3` (`2e-3` after a burst) |

Below the drift floor, a single-eval delta is not a claim; always compare at a shared eval step and seed.

---

## Anima lane (hardware, walk & batching)

### What the model is made of (2026-09-14; updated 2026-12-10)

`circlestone-labs/Anima-Base-v1.0-Diffusers` (2B Cosmos DiT, 28 transformer blocks + 6 `text_conditioner` blocks, bf16). Current `ai-toolkit` (`usuitrack-molegrad`, `side="right"`, `rf=0.05`, `FULL_SHARE=2`, `train_text_conditioner=true`, `ignore_if_contains=["text_conditioner.embed"]`) routes **515 2D linears (`2058.10M` params: 514 tracked + 1 full-space `proj_out`) to UsuiTrack** and **169 1D tensors (`69.1k` params) to `StochasticAdamW`**, compiling all 34 blocks (`optimizer.pt = 485.8 MB`):

| role | tensors | params | base rms | trained by |
|---|---|---:|---:|---|
| attn1 q/k/v/out, attn2 q/out | 2D | 117M each | 0.0099–0.0116 | UsuiTrack |
| attn2 k/v | 2D | 58.7M each | 0.0094 / 0.0146 | UsuiTrack |
| ff_up, ff_down | 2D | 470M each | 0.0111 / 0.0114 | UsuiTrack |
| patch_embed, proj_out | 2D | 0.14M / 0.13M | 0.0158 / 0.0055 | UsuiTrack (`proj_out` full-space) |
| adaln (`norm1/2/3/out` `linear_1`/`2`) | 2D | 178M (~9%) | 0.0259–0.0406 | UsuiTrack |
| time_embed (linears / norm) | 2D / 1D | 16.8M / 2k | 0.0088 / 0.192 | UsuiTrack / AdamW fallback |
| text_conditioner (6 blocks, `embed` frozen) | 2D / 1D | ~89M / 1D norms | — | UsuiTrack / AdamW fallback |
| norm_q/norm_k gains | 1D | 14k | 0.774 | AdamW fallback |

Pinned PCIe on this box: `12.2 GB/s` H2D, `12.6 GB/s` D2H. Sampling: ~`18.2 s` per `1024x1024` image at 30 steps (Run 32).

### bf16 stochastic rounding walks the weights (2026-09-14)

At small `relative_step` (`2.3e-6–3.7e-6`, well below a bf16 ulp), stochastic rounding induces a `sqrt(N)` random walk that dominates `||W_t - W_0||`:
- Run 13 (`350 -> 400`, plateau): `|w400-w350| / |w350-base| = 0.374–0.382` (pure walk predicts `sqrt(50/350) = 0.378`), `cos(increment, net) = 0.001–0.004`, `88–96%` of coordinates unchanged.
- Toy on `attn1.to_q` (`2048x2048`, `3.7e-6/step`, 350 steps): bf16+SR displacement is `7x` fp32 travel for an incoherent stream (`2.13e-3` vs `3.0e-4`) and `1.6x` even for a fully coherent path (`2.47e-3` vs `1.30e-3`).
- Consequence: distance-from-base on bf16 Anima reads the rounding walk, not learning.

### Accumulation beats offloading on Anima under molegrad (2026-10-31; updated 2026-12-10)

bs16 per step at 768 px, `rank_fraction 0.05`, unnested checkpoints, per-block compile (20 seeded steps, Oct 31 eager write; compiled V2 write + persistence aim cuts `bs4 x 4` to `9.22–9.40 s/it`):

| arm | s/step | peak GiB | reserved GiB | note |
|---|---:|---:|---:|---|
| bs16, offloaded | 10.78 | 9.29 | 9.97 | PCIe copy every block |
| bs8 x 2, no offload | 9.88 | 9.12 | 9.57 | OOMs on aspect-ratio buckets with desktop VRAM (`ai-toolkit` skips batches) |
| **bs4 x 4, no offload (V2 + persist, Dec 10)** | **9.22–9.40** | **7.12** | **7.46** | **0 OOMs across 2,800+ steps (Runs 30–32)** |

Offloading pins and copies every block input across PCIe every step; **`bs4 x 4` without offloading** is both faster than offloaded `bs16` and leaves ~2.8 GiB headroom on the 12 GB RTX 4070 SUPER.

### Persistence-aim Anima full-FT chain: Runs 30–32 (2026-12-10)

768 px bucketed Pinterest taste dataset (`192` steps/ep, `bs4 x 4` no offload, `side="right"`, `rf=0.05`, `beta=0.95`, `Molegrad` ON, `transformer` + `time_embed` + `text_conditioner` trained, linear decay over final epoch to `0.0`, `outputs/anima-mole/run3{0,1,2}.log`):

| run (wandb) | init / opt | steps (ep) | `lr` (`lr_eff`) | s/it | plateau `cos` (decay) | `orth_share` (start→end) | `part` | visual read |
|---|---|---:|---|---:|---|---|---:|---|
| Run 30 (`yym0vvtm`) | base / fresh (50w) | 960 (5) | `5e-5` (`3.12e-4`) | 9.29 | `-0.008..-0.013` (`+0.0006` avg, `+0.039` peak) | `0.725 → 0.759` (`0.737` decay) | `0.056` | Full win over Run 29 (composition & vibrancy); slightly hot (transient defects between ckps) |
| Run 31 (`p25f4tv3`) | R30 ep4 / fresh (50w) | ~810 (4 saved) | `4e-5` (`2.50e-4`) | 9.3 | `-0.007..-0.013` (stopped early) | `0.712 → 0.768` | `0.061` | Still evolving but visibly degrading on plateau |
| **Run 32 (`zsddj6u2`)** | **R31 ep4 / warm `optimizer.pt`** | **1152 (6)** | **`2e-5` (`1.25e-4`)** | **9.22** | **`-0.0005`..`-0.005` (`+0.0041`, `+0.0196` peak)** | **`0.768 → 0.681 → 0.616`** | **`0.040`** | **Repaired ep8 degradation; crisp composition, lighting & anatomy across prompts** |

- **Warm-load LR step-down works cleanly:** Loading Run 31's `_000000768/optimizer.pt` into Run 32 at `2e-5` (`num_warmup_steps=0`) flipped `grad_moment_cosine` positive immediately (`-0.0128 → +0.0154` at step 20) with no cold-start transport spike (`transport_speed = 0.0528`), dropped `aim_orthogonal_share` monotonically (`0.768 → 0.616`), and tightened `moment_participation` (`0.0577 → 0.0401`).
- **Cumulative weight stability:** Across all 14 cumulative epochs (`2,688` steps, zero weight decay), `weights/norm` moved `723.58 → 723.70` (**`+0.017%`**, `norm_ratio = 1.00005–1.00006` per leg) with zero rank drift (`weights/stable_rank = 0.04440`).
- **Operating point for next curated-data run:** `lr = 2e-5` (`beta = 0.95`, `lr_eff = 1.25e-4`) for 10–20 epochs with linear decay on the last epoch.

### `relative_step` under `lr` on Anima is AdaLN's empty planes (2026-10-31; updated 2026-12-10)

`unit_polar` divides by `1/sqrt(r)`, so a moment filling `k` of `r` planes steps at `sqrt(k/r)` of `lr`.
- Pre-persistence (Oct 31, saved `optimizer.pt`): Attention/FF/stream ends `0.995–1.001`; AdaLN `linear_1` (`r=36`) `0.589` (~9–12 live planes), `linear_2` (`r=63`) `0.695` (~24–30 live planes), pulling fleet `relative_step` to `0.83 * lr` (`0.829` predicted vs `0.827` read) because AdaLN holds `52%` of `sum ||W||^2`.
- Persistence-aim + `side="right"` (Dec 10, Runs 30–32 `step_norm/*`): bulk + `text_conditioner` roles stay `0.99–1.00`, `adaln_1`/`adaln_2` rise to **`0.86–0.89`** (weight `stable_rank = 0.0049`), and `time_embed` sits at **`0.71–0.82`** (weight `stable_rank = 0.00076`).
