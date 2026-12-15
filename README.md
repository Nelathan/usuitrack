![UsuiTrack — Thin Subspace Momentum • Polar Frame Tracking](https://raw.githubusercontent.com/Nelathan/usuitrack/main/assets/banner.jpg)

# UsuiTrack

**Full-weight matrix optimization at LoRA memory, faster than LoRA, with less
forgetting.**

For each `[m, n]` matrix, UsuiTrack stores only two thin tensors: a moving
rank-`r` orthonormal frame (`[n, r]`) and a projected first moment (`[m, r]`).
Pairing it with `Molegrad` computes both directly from activations and output
gradients, saving the full weight gradient `G` (`[m, n]`) and one to two
full-size optimizer moments — or, at the same byte budget as LoRA, updating the
full weight matrix every step while rotating the active subspace along
persistent gradient directions.

Built in PyTorch and Triton for full fine-tuning, continued pretraining, and
from-scratch pretraining on consumer GPUs.

## Results

### Full fine-tuning vs. memory-matched LoRA (RTX 4070 SUPER, bf16)

Best LoRA arm from each LR sweep (`{1e-4, 2e-4, 4e-4}` on Olmicro-1.4B; `{1e-4, 2e-4}` on LFM3-1.7B, AdamW) against `UsuiTrack(rank_fraction=0.05, beta=0.95)` + `Molegrad` over the exact same matrix parameters (1,000 steps, seed 1, PleIAs SYNTH target vs. held-out pretraining source):

- **Olmicro-1.4B (`allenai/olmicro-1.4b-base`):** packed zero-leakage `16,384`-token batches (`99.6%` fill), WSD schedule (100 warmup + 100 linear decay to `0`), LoRA `r=52` (`alpha=52`). Target starts at `2.176`; source (FinePDFs/DCLM/FineWeb-Edu) starts at `2.347`.
- **LFM3-1.7B (`LiquidAI/LFM3-1.7B-Base`):** batch `16 x 1024`, constant LR, LoRA `r=56` (`alpha=56`). Target starts at `1.857`; source (FineWeb-mix) starts at `2.649`.

| benchmark | arm | **target @1k** | **source @1k (`Δ`)** | **peak VRAM** | state | **s/step** |
|---|---|---:|---|---:|---:|---:|
| Olmicro-1.4B | LoRA `r=52` (best, `lr=2e-4`) | 1.7183 | 2.5057 (`+0.159`) | 7.75 GB | 363 MB | 3.25 |
| Olmicro-1.4B | **UsuiTrack + `Molegrad`, `lr=5e-5`** | **1.7083** | **2.4856 (`+0.139`)** | **7.19 GB** | 380 MB | **2.88** |
| LFM3-1.7B | LoRA `r=56` (best, `lr=2e-4`) | 1.3236 | 2.7619 (`+0.113`) | 7.64 GB | 347 MB | 3.33 |
| LFM3-1.7B | **UsuiTrack + `Molegrad`, `lr=4e-5`** | **1.3230** | **2.7013 (`+0.052`)** | **7.48 GB** | **347 MB** | **3.15** |

On both architectures, UsuiTrack + `Molegrad` beats LoRA's best arm on every axis simultaneously: lower target loss (already `-0.048` ahead by step 200 on Olmicro-1.4B), less source forgetting (`-0.020` on Olmicro-1.4B, `1.7x–2.2x` less on LFM3-1.7B), faster steps (`11.4%` faster on Olmicro-1.4B), and lower peak VRAM (`-561 MB` on Olmicro-1.4B, `-160 MB` on LFM3-1.7B).

### 3D-stack `Molegrad` backward speedup (`StackedLinear` & `GroupedLinear`)

Full backward (`grad_x + Z + A`) vs. materializing `G` + projecting on RTX 4070
SUPER (bf16):

| layer | shape | `G` path | `Molegrad` | speedup | grad buffer |
|---|---|---:|---:|---:|---|
| `StackedLinear` (QKV) | `k=3, T=8192, [2048x2048], r=96` | 5.84 ms | **3.80 ms** | **1.54x** | — |
| `StackedLinear` (GateUp) | `k=2, T=8192, [4096x1024], r=96` | 3.97 ms | **2.84 ms** | **1.40x** | — |
| `GroupedLinear` (MoE) | `E=8, T=8192, [2048x1024], r=64` | 1.32 ms | **1.10 ms** | **1.19x** | `33.6 -> 3.1 MB` (`10.7x`) |
| `GroupedLinear` (MoE) | `E=16, T=8192, [2048x1024], r=64` | 1.73 ms | **1.31 ms** | **1.32x** | `67.1 -> 6.3 MB` (`10.7x`) |

At very high expert counts (`E=64`, tiny per-expert slices), `GroupedLinear`
trades `0.91x` backward speed for an `8x` smaller gradient buffer.

## Install

```bash
uv add usuitrack
# or: pip install usuitrack
# or directly from GitHub:
uv add git+https://github.com/Nelathan/usuitrack
```

Requires Python `>=3.11` and `torch>=2.9`. On CUDA, the weight write, moment
blend, bf16 stochastic rounding, `r x r` polar/retraction loop (all ranks), and
fused `StochasticAdamW` run as Triton kernels
(bundled with PyTorch's Linux CUDA wheels); off CUDA everything runs in plain
PyTorch.

## Quickstart

Pass all 2D and stacked 3D linear weights (`[m, n]` or `[k, m, n]`) to
`UsuiTrack`, and put biases, norms, 1D/4D parameters, and `nn.Embedding` lookup
tables in `StochasticAdamW`. Place the model on its target device and dtype
first, then attach `Molegrad`:

```python
import torch
from torch import nn
from usuitrack import Molegrad, StochasticAdamW, UsuiTrack

model = model.to(device="cuda", dtype=torch.bfloat16)

embedding_params = {
    id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()
}
matrix_params = [
    p for p in model.parameters() if p.ndim in (2, 3) and id(p) not in embedding_params
]
other_params = [
    p for p in model.parameters() if p.ndim not in (2, 3) or id(p) in embedding_params
]

matrix_opt = UsuiTrack(matrix_params, lr=1e-4)
Molegrad(model, matrix_opt)
other_opt = StochasticAdamW(other_params, lr=1e-4, betas=(0.9, 0.99))

loss = model(**batch).loss
loss.backward()
matrix_opt.step()
other_opt.step()
matrix_opt.zero_grad()
other_opt.zero_grad()
```

Both the frame tangent and each step's projected gradient are normalized before
entering the tracker or moment, making matrix updates invariant to gradient
scale (non-finite entries are zeroed).

See [`examples/`](https://github.com/Nelathan/usuitrack/tree/main/examples) for standalone PyTorch, Hugging Face `Trainer`, and
Unsloth full-finetuning loops.

## Usage

### Gradient paths

- **`Molegrad(model, matrix_opt)` (recommended):** Computes exact `Z` and
  persistence aim `A` straight from activations and output gradients on
  subspace-tracked layers, skipping `dW` GEMMs and full `G` buffers while
  preserving exact micro-batch accumulation. Full-space matrices (narrow
  projections or full-space 3D stacks such as grouped convs) stay on standard
  autograd automatically.
- **Layerwise gradient release (`release_matrix_grads=True`):** For custom
  layers `Molegrad` cannot wrap. Consumes and frees each `param.grad` in a
  backward hook as soon as it finishes, accumulating micro-batches linearly into
  rank-sized pending work.
- **Standard `G` path:** Runs both phases inside `step()` on `param.grad`.

### 3D stacks (`StackedLinear`, `GroupedLinear`, and `custom=`)

`UsuiTrack` steps every `[k, m, n]` weight as `k` independent `[m, n]` matrices.
`Molegrad` wraps `StackedLinear` (shared-input fused projections like QKV or
SwiGLU gate/up) and `GroupedLinear` (ragged MoE experts via `F.grouped_mm`)
automatically. Keep `StackedLinear.bias` (`[k, out]`, 2D) in the fallback
optimizer.

To preserve existing `state_dict` keys on raw 3D `nn.Parameter`s, bind them with
`custom=` and invoke them through the returned handle:

```python
from usuitrack import Molegrad, UsuiTrack

matrix_opt = UsuiTrack(matrix_params, lr=1e-4)
mole = Molegrad(model, matrix_opt, custom=[block.qkv_weight, moe.expert_weight])

# Inside forward():
qkv = mole.stacked_linear(x, block.qkv_weight, block.qkv_bias)
out = mole.grouped_linear(tokens, moe.expert_weight, group_offsets)
```

### Rank, side, and learning rate

- **Rank (`rank_fraction=0.05`):** Sized per matrix as
  `rank_fraction * sqrt(m * n)` rounded to the nearest multiple of `32` (min
  `32`). Any matrix where `2 * r >= min(m, n)` steps in its full
  space (`r = min(m, n)`).
- **Side (`side="right"`):** Tracks every matrix's input side by default. Set
  `side="left"` or `side="auto"` (shorter side) per param group where needed.
- **Learning rate and schedule:** Under the default `max_norm=None`, `lr` is the
  relative step `||dW|| / ||W||` per matrix across every module. Drive warmup
  and decay (WSD or cosine) with any standard PyTorch scheduler. Measured
  optima at batch 16 x 1024:
  - `1.4B–1.7B` LLMs: `4e-5` to `1e-4`
  - `275M–350M` LLMs: `1e-4` to `4e-4`
  - `2B` image DiT (batch 8): `~1.3e-5`

### Fine-tuning (`max_norm=None`) vs. Pretraining & zero-init (`max_norm=R`)

Every matrix steps by `lr` radians of its Frobenius radius — no separate step
rule or weight decay:

- **Fine-tuning (`max_norm=None`, default):** Scales every step against
  `||W||_F` (`lr · ||W||_F`) with no norm cap. Pretrained models often span a
  wide weight-RMS range across roles (e.g. `5–8×` between output projections and
  modulation layers), so scaling by `||W||_F` lets a single fleet `lr` step
  every module proportionally with zero extra state or clamp overhead. Requires
  nonzero initial weights.
- **Pretraining and zero-initialized layers (`max_norm=R`):** Scales every step
  against the target ceiling `R` (`lr · R`) and radially caps each `[m, n]`
  matrix (or 3D slice) at `||W||_F ≤ R` after every write. Zero-initialized
  layers move from step 1, every shape and rank grows toward `R` in lockstep
  without retuning `lr` across `rank_fraction`, and once `||W||_F = R` the step
  becomes `lr` rad on the sphere of radius `R`. Typical pretraining LRs sit
  around `4e-3`–`8e-3` rad (`~0.23°–0.46°`) with warmup, a stable plateau, and
  linear or cosine cooldown.
  - **Initialization:** Initialize main trunk matrices at `1 / sqrt(fan_in)`
    (expected Frobenius norm `sqrt(fan_out)`) so they start isotropic; reserve
    zero-init for identity-start residual writers or modulation gates (such as
    `o_proj`, `down_proj`, `adaLN-zero`).
  - **Grouping by `fan_out`:** Set `max_norm = math.sqrt(fan_out)` per group:

```python
import math
from collections import defaultdict
from usuitrack import UsuiTrack

by_fan_out = defaultdict(list)
for p in matrix_params:
    by_fan_out[p.shape[-2]].append(p)

groups = [
    {"params": ps, "max_norm": math.sqrt(fan_out)}
    for fan_out, ps in by_fan_out.items()
]
matrix_opt = UsuiTrack(groups, lr=6e-3)
```

Groups choose `max_norm`, `side`, and `lr` independently, so one optimizer can
mix unbounded fine-tune weights and bounded zero-init layers.

### Diagnostics and weight geometry

- **Per-step diagnostics (`diagnostics=True`):** Accumulates `relative_step`,
  `grad_moment_cosine`, `projected_grad_norm`, `nonfinite_grads`,
  `moment_participation`, `aim_orthogonal_share`, `transport_speed` (and
  `grad_capture` on single-backward `G`-path runs) on device;
  `matrix_opt.pop_diagnostics()` performs one host transfer at your logging
  cadence. See `usuitrack.diagnostics.READS`.
- **On-demand weight geometry (`weight_reads`):** Call
  `matrix_opt.weight_reads(roles=..., reference_norms=...)` at eval time for
  global and per-role `weights/norm`, `weights/norm_ratio`, normalized
  `weights/stable_rank`, and exact shorter-side Gram `weights/participation`
  using Gram + Lanczos (`usuitrack.diagnostics.WEIGHT_READS`).

### API summary

Top-level exports: `UsuiTrack`, `Molegrad`, `StackedLinear`, `GroupedLinear`,
`StochasticAdamW`, `copy_stochastic_`.

| `UsuiTrack` argument / group key | default | purpose |
|---|---|---|
| `lr` | `4e-5` | Angular step in radians against `||W||_F` (`max_norm=None`) or `max_norm`. |
| `beta` | `0.95` | Projected gradient EMA decay. |
| `rank_fraction` | `0.05` | Subspace rank fraction (`round(c * sqrt(mn) / 32) * 32`, min `32`). |
| `side` | `"right"` | Tracked axis: `"right"` (input), `"left"` (output), or `"auto"` (shorter). |
| `max_norm` | `None` | Optional radial Frobenius ceiling `R` per matrix/slice; also sets step radius `lr · R`. |
| `release_matrix_grads` | `False` | Free each `param.grad` in backward hooks when using the `G` path. |
| `diagnostics` | `False` | Enable on-device per-step reads drained by `pop_diagnostics()`. |

## How it works

[`docs/SPEC.md`](https://github.com/Nelathan/usuitrack/blob/main/docs/SPEC.md) is the authoritative mathematical and runtime
specification. [`docs/LEGEND.md`](https://github.com/Nelathan/usuitrack/blob/main/docs/LEGEND.md) is the mountain-pass fable
behind the name and intuition.

- **Thin state, random init:** Each tracked `[m, n]` matrix keeps an
  orthonormal frame `Q: [n, r]` (drawn randomly at group build), a projected
  first moment `M: [m, r]` in the parameter dtype, and a tiny fp32 `[r, r]`
  symmetric mode-alignment EMA `S`.
- **Persistence aim & smooth post-polar gating:** Each step crosses today's
  gradient with yesterday's moment (`A_t = G_o^T M_{t-1}`), cancelling
  zero-mean batch noise in expectation while keeping `Molegrad` and micro-batch
  accumulation exact. A smooth, `eigh`-free, `O(r)`-equivariant speed matrix
  `D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})` (`s = S_{t-1} / ||S_{t-1}||_F`,
  `tau = 0.5 / r`) modulates `polar(A - Q(Q^T A))` post-polar — keeping
  persistent modes at full coherence-scaled speed `eta_t` (`0.07`–`0.30` rad)
  while braking oscillating curvature walls smoothly without wall lock-in or
  anti-tracking ejection — and closes in two Polar Express retraction steps on
  exact IEEE-fp32 `G_T`.
- **Moving-frame transport:** The weight update lifts through the held frame
  `Q_t` before `Q` moves. Once `Q_+` is stored, `M_t` and `S_t` rotate by the
  orthogonal polar factor `R_s` of the stored overlap `Q_t^T Q_+`, preserving
  coordinates and singular values while correcting bf16 rounding twist.
- **Balanced polar direction:** The moment averages unit-norm projected
  gradients first, then runs one Aurora leverage-balancing row rescale followed
  by a 5-step quintic Newton-Schulz polar map on the exact IEEE-fp32 short-side
  Gram.
- **Angular radius sizing & bf16 stochastic rounding:** Updates scale by `lr`
  radians of `||W||_F` (`max_norm=None`) or `max_norm` (radially capped),
  accumulate in fp32, and round once on write — stochastically for bf16 via
  Triton Philox on CUDA, keeping sub-ulp updates unbiased. `StochasticAdamW`
  applies the same rule to fallback tensors.

## Scope and limits

- Single-GPU only (DDP/FSDP and multi-process `Molegrad` leaf all-reduce are
  unimplemented).
- Untested under `autocast`/`GradScaler` and `torch.compile` of `step()`.
- Supports `bfloat16`, `float16`, and `float32` (`float64` is unsupported).
- Measured on Ada (`RTX 4070 SUPER`); the CUDA write's register lift uses
  native bf16/fp16 Tensor Core dots on low-precision weights and TF32 on fp32
  weights (Ampere+ hardware).

## Credits

All algorithms below are reimplemented directly with zero external runtime
dependencies beyond PyTorch:

- **Leverage balancing:** [Aurora](https://github.com/tilde-research/aurora-release)
  (Tilde Research).
- **Newton-Schulz quintic schedule:** [Muon](https://github.com/KellerJordan/Muon)
  (Keller Jordan) and the per-step-tuned batched coefficients from
  [HeavyBall](https://github.com/HomebrewML/HeavyBall) (`@scottjmaddox`,
  `@YouJiacheng`).
- **Stiefel retraction:** Amsel et al. (2025),
  [*The Polar Express*](https://arxiv.org/abs/2505.16932).
- **Trust ratio:** You et al. (2019),
  [*Large Batch Optimization for Deep Learning (LAMB)*](https://arxiv.org/abs/1904.00962).
- **bf16 stochastic rounding & `StochasticAdamW`:** Zamirai et al. (2020),
  [*Revisiting BFloat16 Training*](https://arxiv.org/abs/2010.06192),
  [Nerogar's fast PyTorch rounding](https://github.com/pytorch/pytorch/issues/120376#issuecomment-1974828905),
  and [torchastic](https://github.com/lodestone-rock/torchastic).
- **Small-batch optimization framing:** Martin Marek's
  [batch-size study](https://github.com/martin-marek/batch-size).

## License

MIT. See [`LICENSE`](https://github.com/Nelathan/usuitrack/blob/main/LICENSE).
