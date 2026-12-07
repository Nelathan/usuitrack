![UsuiTrack — Thin Subspace Momentum • Polar Frame Tracking](assets/banner.jpg)

# UsuiTrack

A PyTorch optimizer for matrix parameters that keeps a rank-limited, moving
low-rank basis instead of a full-size first or second moment. It targets full
fine-tuning and continued pretraining on consumer GPUs, where AdamW's two
full-size moments per matrix are often the thing standing between you and a
bigger model or a bigger batch.

UsuiTrack is not a LoRA replacement in the usual sense. It doesn't freeze a
low-rank parameterization of the weight; it tracks a moving rank-`r` subspace
of the *gradient* and updates the full weight through it, every step. The
subspace itself adapts as training proceeds.

## Result

One controlled comparison on `LiquidAI/LFM3-1.7B-Base`, 1k steps at batch 16
and sequence 1024, seed 1, the same matrix parameters trained by each arm and
the same optimizer state: UsuiTrack at `rank_fraction=0.05`, lr `4e-5`, against
LoRA rank 56 (alpha 56) with AdamW, whose adapters plus both moments hold the
same bytes. Target is the training set (PleIAs SYNTH); source is held-out
pretraining-style text (a FineWeb mix) that the model should keep, starting at
2.649 for every arm.

| | target loss | source loss | peak allocated VRAM | optimizer state | s/step |
|---|---|---|---|---|---|
| LoRA rank 56, lr `1e-4` | 1.3262 | 2.7380 | 7.64 GB | 347 MB | 3.34 |
| LoRA rank 56, lr `2e-4` | 1.3236 | 2.7619 | 7.64 GB | 347 MB | 3.33 |
| UsuiTrack | 1.3220 | **2.6998** | 7.48 GB | 352 MB | 4.09 |
| UsuiTrack with `Molegrad` | **1.3213** | **2.6992** | 7.47 GB | 352 MB | 3.66 |

LoRA leads target loss early (step 100: 1.384 at `2e-4` against 1.433) and
UsuiTrack overtakes by step 400 or 900, depending on LoRA's lr. The
difference that matters is retention: LoRA's source loss rises 1.8x to 2.2x as
far as UsuiTrack's, and raising its lr buys target at roughly nine times its
cost in source. LoRA steps faster; its adapters cost activation memory instead.
One seed and two LoRA learning rates: this is a measured comparison, not a
sweep. The UsuiTrack rows predate ranks in steps of 32, which move LFM3's
matrices by 15 planes at most (51 to 64 and 177 to 192, 102 and 198 to 96 and
192), about 2% less state by shape arithmetic, unmeasured in a run; the current
tracker keeps only `frame` and `moment`, matching that state layout.

## Install

Not yet on PyPI:

```bash
uv add git+https://github.com/Nelathan/usuitrack
```

Requires `torch>=2.1`, Python `>=3.11`. On CUDA the weight write, the polar
map's `r x r` iterations and `StochasticAdamW`'s step are Triton kernels, and
Triton comes with torch's Linux CUDA wheels. It is measured on one
Ada card; the write's lift runs in TF32, untried on cards older than Ampere. Off CUDA
the optimizer is plain PyTorch.

## Use

UsuiTrack accepts 2D matrix parameters (`[m, n]`) and stacked 3D matrices
(`[k, m, n]`, stepped as `k` independent `[m, n]` matrices, e.g. grouped
convolution kernels `[G, c_out, c_in * kH * kW]` or MoE expert stacks `[E, out, in]`).
Give it every `Linear`-style weight and route everything else (1D/4D tensors,
biases, norms, and lookup tables) to a separate optimizer, the same split Muon
and other orthogonalized optimizers use. Lookup tables (`nn.Embedding`) are 2D
but are not shared linear maps, and belong in the fallback. `docs/SPEC.md` has
the reasoning.

Rank is not configured per matrix: `rank_fraction` (default `0.05`) sizes each
matrix at `rank_fraction * sqrt(m * n)` rounded to the nearest multiple of 32 (at
least 32), capped at 256, so a 1024x1024 projection runs at 64 and a 4608x1024
MLP matrix at 96. A matrix whose rank would reach half its smaller side
steps in its full space instead, with no frame: a 2048x64 projection steps
in all 64 planes. The tracked
side defaults to `side="right"`, the input side of every matrix; a param group
can set `side="left"`, or `"auto"` for the shorter side.

`lr` is the relative step, `||dW|| / ||W||` per matrix, so the default `4e-5`
means the same in every module. Schedule it like any optimizer's: a trainer's or
torch's scheduler drives it, and the optimizer has no schedule of its own.

```python
import torch
from torch import nn
from usuitrack import StochasticAdamW, UsuiTrack

embedding_params = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
matrix_params = [p for p in model.parameters() if p.ndim in (2, 3) and id(p) not in embedding_params]
other_params = [p for p in model.parameters() if p.ndim not in (2, 3) or id(p) in embedding_params]

matrix_opt = UsuiTrack(matrix_params, lr=1e-4)
other_opt = StochasticAdamW(other_params, lr=1e-4, betas=(0.9, 0.99))

loss = model(**batch).loss
loss.backward()
matrix_opt.step()
other_opt.step()
matrix_opt.zero_grad()
other_opt.zero_grad()
```

An optional layerwise-release mode drops each matrix gradient right after
it's consumed instead of holding the whole backward's gradients in memory at
once:

```python
matrix_opt = UsuiTrack(matrix_params, lr=1e-4, release_matrix_grads=True)
```

Because both the projected gradient `Z` and the persistence aim `A` are linear
in `G`, multiple micro-batch backwards accumulate directly into the rank-sized
pending work identically to summing `G`. Since the matrix gradients are gone by
the time `backward()` returns, a trainer's gradient clipping and logged gradient
norm see only the fallback parameters. `docs/SPEC.md`, "Two-phase execution",
has the contract.

With activation checkpointing, the weight-gradient GEMMs are a quarter of the
linear layers' matmul FLOPs. `Molegrad` skips them: each tracked `Linear`'s
backward returns the rank-`r` projection the optimizer consumes, straight from
the layer's input and output gradient, and the full gradient is never formed.
On LFM3-1.7B it ties the ordinary path's loss through 1k steps at 11% less
time per step, and gradient accumulation works without holding any gradient.
It is the recommended path; the ordinary one is for models it cannot wrap.

```python
from usuitrack import Molegrad, UsuiTrack

matrix_opt = UsuiTrack(matrix_params, lr=1e-4)
Molegrad(model, matrix_opt)  # after the model's device and dtype and the optimizer
```

The loop is unchanged; `step()` collects the projections. `Molegrad` automatically
wraps **subspace-tracked** plain `nn.Linear`, `StackedLinear` (shared-input 3D
stacks `[k, out, in]`, e.g. QKV or SwiGLU gate/up), and `GroupedLinear` (ragged
MoE experts via `F.grouped_mm`); for existing models with raw 3D `nn.Parameter`s
whose `state_dict` keys must stay intact, pass `custom=[...]` and call
`mole.stacked_linear(x, weight, bias)` or `mole.grouped_linear(x, weight, offs)`.
Full-space matrices (narrow projections or full-space 3D stacks such as grouped
convs) stay on standard PyTorch autograd. `nn.Embedding` lookup tables,
`StackedLinear.bias` (which is 2D `[k, out]` and belongs in the fallback
optimizer), and unbound tracked non-`Linear` weights are refused with the
reason. `docs/SPEC.md`, "Molegrad", has the contract.

See [`examples/`](examples) for a plain-PyTorch loop, an HF `Trainer`
integration, and a full-finetune run through Unsloth's `FastModel` loader
(no LoRA, no quantization: UsuiTrack drives the full weights directly).

There is no gradient clipping, and nothing to configure: every consumer of the
gradient is insensitive to its magnitude. The basis tracker normalizes its
horizontal tangent by Frobenius norm before orthogonalizing it, and the update
normalizes each step's projected gradient to unit norm before it enters the
moment, so a bad batch contributes one unit of weight like any other step.
Non-finite entries are still zeroed.

### Diagnostics

Off by default. With `diagnostics=True` the optimizer accumulates a few reads
on-device and hands them back as a plain dict of floats, for whatever logger you
already have:

```python
matrix_opt = UsuiTrack(matrix_params, diagnostics=True)
...
if step % 25 == 0:
    for key, value in matrix_opt.pop_diagnostics().items():
        my_logger.log(f"usuitrack/{key}", value, step=step)
```

Each value is the mean since the last call (`nonfinite_grads` is a count), so call it on your logging cadence:
it is the one device-to-host transfer. `usuitrack.diagnostics.READS` says how to
read each key. `grad_capture` (`||G_o Q|| / ||G||`) is reported on
single-backward `G`-path runs and omitted under `Molegrad` (where `G` is never
formed) or accumulated `release_matrix_grads`.

For on-demand weight geometry at eval time (zero cost during `step()`), call
`matrix_opt.weight_reads(roles=..., reference_norms=...)`: it computes global and
per-role Frobenius norm, `norm_ratio` (against `norm_bounds` ceilings or
caller-supplied `||W_0||`), normalized `stable_rank`, and exact `participation`
ratio from shorter-side Gram matrices without full SVD (`usuitrack.diagnostics.WEIGHT_READS`).

UsuiTrack is built for full-parameter training; LoRA is the comparison point
above, not a mode of operation.

### Norm bounds

A param group's `norm_bounds = (low, high)` clamps each `[m, n]` matrix's
Frobenius norm after every write into `[low, high]` (per slice for a 3D
`[k, m, n]` stack), absolute norms the caller states; either side may be `None`,
and the default `(None, None)` bounds nothing. For pretraining under
`step_rule="fixed"` with `std = 1/sqrt(fan_in)` init, each matrix's expected
init norm is `sqrt(fan_out)`, so grouping by `param.shape[-2]` gives every shape
its natural ceiling:

```python
import math
from collections import defaultdict

by_fan_out = defaultdict(list)
for p in matrix_params:
    by_fan_out[p.shape[-2]].append(p)
groups = [
    {"params": ps, "step_rule": "fixed", "norm_bounds": (None, math.sqrt(fan_out))}
    for fan_out, ps in by_fan_out.items()
]
matrix_opt = UsuiTrack(groups, lr=1e-2)
```

`(c, c)` pins the norm so that with the trust rule `lr` stays the relative step
for the whole run rather than shrinking as the weights grow. A floor lifts a
zero-initialized matrix onto it from its first nonzero write. The bounds are
configuration: a checkpoint load keeps the configured ones.

### Step rule and zero-initialized matrices

A param group's `step_rule` chooses how a step is sized. `"trust"`, the default, is
the relative step above: `lr` is `||dW|| / ||W||`, so **a matrix initialized to
zero would never move** under it, and a trust group refuses one. `"fixed"` sizes the step by the matrix's shape instead:
`lr * sqrt(max(1, m/n) * r)` in norm for a moment that fills its rank (Muon's
aspect factor on the stored `[out, in]` shape times the polar factor's `sqrt(r)`),
whatever the weight's norm. `lr` is then an absolute step, so its sensible value
differs from the trust rule's, and a zero-initialized matrix, such as an
adaLN-zero output projection, moves from its first nonzero gradient. Groups choose
independently:

```python
matrix_opt = UsuiTrack(
    [
        {"params": matrix_params},
        {"params": [final.weight], "step_rule": "fixed"},
    ],
    lr=1e-4,
)
```

Every tracked matrix draws a random orthonormal frame on its device when its
group is added (so place the model before building the optimizer), avoiding
any first-step full-gradient fit on both pretraining and finetuning.
`docs/SPEC.md`, steps 2 and 8, has the contract.

## How it works

[`docs/SPEC.md`](docs/SPEC.md) is the precise mathematical specification:
coordinates, the per-step pipeline, and the design decisions with their
reasons. [`docs/LEGEND.md`](docs/LEGEND.md) is a long-form narrative account
of the same mechanism, written for intuition rather than reference. The two
are meant to be read together and are checked against each other.

In short: each tracked matrix keeps only a small orthonormal basis (`r` columns,
sized by `rank_fraction`, initialized randomly when its group is added) and a
projected first moment `M` in that basis. To move the basis without locking onto
high-variance batch chatter or sharp curvature walls, each step crosses today's
gradient with yesterday's moment (`A_t = G_o^T M_{t-1}`). Because `M_{t-1}` is
independent of batch `t`'s noise, zero-mean variance cancels in expectation and
overshooting walls flip sign and push the frame off them into persistent bulk
directions. Taking the Grassmann horizontal component `H = A - Q(Q^T A)` and
stepping along `polar(H)` by `eta = 0.07` radians (closed by a single `r x r`
Gram retraction, with no eigendecomposition, no frame-moment buffers, and
nothing read back to the host) sweeps the subspace smoothly while keeping
Molegrad and micro-batch accumulation exact. Momentum transports through basis
motion by the in-span rotation between old and new basis, instead of being
re-projected and losing energy. Direction comes from two steps kept apart:
a leverage-balancing row rescale
([Aurora](https://github.com/tilde-research/aurora-release), from Tilde
Research), then a Newton-Schulz polar map that does the orthogonalizing, using
the per-step-tuned quintic schedule from the Muon lineage (see `docs/SPEC.md`
step 7 for provenance). The moment averages each step's projected gradient at
unit norm, and the polar map runs once, on the moment, so a batch's strong
planes weight the average and its noise planes stay small. Magnitude is
relative to the weight it lands on: `lr` is the fraction of `||W||` a matrix
moves per step, the same in every module whatever its shape or rank (LAMB's
trust ratio); see `docs/SPEC.md` step 8. That puts it on LoRA's scale. The
default `4e-5` was set on a 1.7B LLM at 16 x 1024 tokens per step, under a
cosine decay to a fifth of it over the run, which beat a constant `lr`; a 350M
LLM at the same batch takes more, `1e-4`, so the relative step does not
transfer across sizes one-to-one. On a 2B
image DiT at batch 8 the best relative step measured so far is about `1.3e-5`.
For bf16 weights the update is accumulated in fp32 and written back with
stochastic rounding, because an orthogonalized step is often a fraction of a
bf16 ulp and round-to-nearest would discard it outright; `StochasticAdamW` is
provided for the fallback group for the same reason.

The design question behind all of this -- what a small-batch, noisy-gradient
run actually needs from an optimizer -- was framed for me by Martin Marek's
[batch-size study](https://github.com/martin-marek/batch-size). No code taken.

## Status and limitations

This is an early release. The core algorithm is measured (see above); the
generic-PyTorch integration surface is not yet fully swept:

- Tested on a single GPU. No DDP, FSDP, or other distributed testing.
- Not tested under `autocast`/`GradScaler`, `torch.compile` of the optimizer
  step, or exotic tensor subclasses.
- Checkpoints from before this release's two-tensor state layout (`frame`,
  `moment`) do not load.
- Minimum PyTorch version (`2.1`) is inferred from the API surface used
  (`register_post_accumulate_grad_hook`), not empirically swept across
  versions.

If you hit one of these, open an issue. This list is the honest starting
point, not a promise every box will stay unchecked.

## License

MIT. See [`LICENSE`](LICENSE).
