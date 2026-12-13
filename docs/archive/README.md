# Archive

Everything that is no longer a live question. `docs/PLAN.md` carries what is.

## Rules

- **New closures** go at the bottom of the matching topic file below (distilled conclusion + causal mechanism, settled-fact tense).
- **Frozen legacy files** (`legacy-plan-2026-10-28.md`) are read-only — never append to or edit them. Where a topic closure and the legacy log disagree, the topic closure wins.

## Index

| File | Contents |
|---|---|
| `step-and-norm.md` | Step scaling (`trust`/`fixed`, Muon aspect factor, rank-deficient steps), weight-norm control (`norm_bounds`, MuonGS), moment ordering & `Z` normalization, `beta`/caution, LR schedules & controllers, nGPT v4 closures. |
| `frame-and-subspace.md` | Rank sizing (`rank_fraction`, `FULL_SHARE`, rank caps), tracked side (`right` vs residual-facing), persistence vs energy aim, Oja/Grassmann tracker & `eta`, Molegrad aims, polar tangent & `eigh`, Adafactor removal. |
| `precision-and-memory.md` | bf16 rounding walk & basis spin, gradient accumulation & real-batch replacement, polar dtype, release surface & eager write, memory-matched LoRA, Anima fallback/AdaLN & run records. |
| `diagnostics.md` | Cheap diagnostics API, sigma hump, agreement meter, directional burst exposure. |
| `legacy-plan-2026-10-28.md` | **Frozen verbatim** — "PARKED at release" (the PLAN of 2026-10-28) and the 2026-08-20 to 2026-09-03 investigation log (former `PLAN.md`). Read for primary evidence, not current guidance. |
