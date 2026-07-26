# ppml-estimator

`ppml-estimator` estimates factorized Poisson pseudo-maximum-likelihood models with
elastic-net regularization. It is designed for outcomes observed once per group when each
group is assembled from reusable components with nonnegative exposures.

The project is alpha software. Version 0.1.0 intentionally covers point estimation,
generalized approximate leave-one-out (ALO) tuning, prediction, checkpoints, and safe model
persistence. Standard errors and penalized-model inference are not included.

## Relational data model

Input is normalized into three tables:

- `groups`: one row per group, containing its key, outcome, optional weight and offset, and
  group-level predictors;
- `components`: one row per reusable component, containing its key and component-level
  predictors;
- `memberships`: group and component foreign keys plus a nonnegative exposure.

For group \(g\), the fitted mean is

\[
\mu_g = \sum_{m \in g} e_m \exp(o_g + \eta_m).
\]

Duplicate group/component memberships are combined by summing exposure. The estimator minimizes

\[
\frac{1}{\sum_g w_g}
\sum_g w_g\{\mu_g-y_g\log(\mu_g+10^{-7})\}
+\sum_j\lambda_{1,o(j)}|\beta_j|
+\sum_j\lambda_{2,o(j)}\beta_j^2.
\]

The intercept is never penalized. Numeric main effects have order zero. Pure categorical terms
have the number of categorical factors as their order; a categorical-by-numeric slope inherits
the categorical order.

## Example

```python
import pandas as pd

from ppml_estimator import FactorizedDataset, PPMLElasticNet

groups = pd.DataFrame(
    {
        "market": ["north", "south", "west"],
        "hires": [12, 8, 15],
        "demand": [1.2, 0.8, 1.5],
    }
)
components = pd.DataFrame(
    {
        "occupation": ["farm", "packing"],
        "skill": ["field", "plant"],
        "wage": [18.0, 22.0],
    }
)
memberships = pd.DataFrame(
    {
        "market": ["north", "north", "south", "west", "west"],
        "occupation": ["farm", "packing", "farm", "farm", "packing"],
        "hours": [1.0, 0.4, 0.8, 0.7, 0.9],
    }
)

data = FactorizedDataset.from_frames(
    groups,
    components,
    memberships,
    formula="1 + demand + wage + C(skill) + C(skill):demand",
    group_key="market",
    component_key="occupation",
    outcome="hires",
    exposure="hours",
)

model = PPMLElasticNet(
    l1={0: 0.002, 1: 0.01},
    l2={0: 0.001, 1: 0.005},
    tuning="fixed",
    backend="auto",
).fit(data)

print(model.feature_names_)
print(model.coef_)
print(model.training_predictions_)
```

The supported Wilkinson subset includes intercept control, numeric main effects, categorical
terms and interactions through three categorical factors, one-numeric categorical slopes,
parentheses, `+`, `-`, `:`, `*`, `**`, and `C(...)`. Arbitrary transforms, numeric-by-numeric
terms, ambiguous predictor names, and higher-order categorical interactions are rejected before
a long dense design can be materialized.

Continuous predictors are standardized by default using the unweighted mean and population scale
in their unique source table. Category reference levels, levels, and transforms are persisted.
Unknown categories are errors by default.

## Fixed penalties and ALO tuning

Both `l1` and `l2` are required. A scalar broadcasts to every present non-intercept order. A
mapping must cover each present order exactly. Fixed penalties may be zero. ALO starts must be
strictly positive and are tuned independently by order:

```python
model = PPMLElasticNet(
    l1=0.01,
    l2=0.005,
    tuning="alo",
    alo_max_iter=8,
    backend="cpu",
).fit(data)

print(model.selected_l1_)
print(model.selected_l2_)
print(model.alo_report_)
```

`heredity="strong"` removes an interaction whenever an encoded parent is inactive.
`heredity="none"` applies the ordinary elementwise elastic-net proximal update.

## CPU and GPU behavior

`backend="cpu"` is the Rayon `f64` correctness path. The portable WGPU path uses `f32`; small
CPU/GPU differences are expected, especially around L1 active-set boundaries. The default upper
linear-predictor clip is 15 and can be changed with `predictor_clip`.

`backend="auto"` preflights discrete adapters before integrated adapters and otherwise selects
CPU. Initialization fallback is explicit in model metadata. `backend="gpu"` never silently falls
back and can select an adapter by the index or name returned by `available_devices()`. The
observed Hessian is CPU `f64` only; Fisher-PCG is the portable default.

Adapter and driver choices, Rayon scheduling, parallel reduction order, and `f32` arithmetic can
prevent bit-for-bit reproducibility across machines. Deterministic preprocessing and seeded ALO
probes make results reproducible within those limits.

There is no claimed GPU speedup in 0.1.0. Transfer and adapter-startup costs dominate small fits.
The non-gating benchmark harness in `benchmarks/` is intended to locate the workload crossover on
each tested adapter before making performance claims.

## Prediction and persistence

`predict(dataset)` returns group means and `predict_memberships(dataset)` returns exposed
membership contributions. New frames can be transformed with the fitted schema:

```python
prediction = model.predict(
    groups=new_groups,
    components=new_components,
    memberships=new_memberships,
)
```

Models use a versioned ZIP archive with a JSON manifest, SHA-256 checksums, schema and metadata
JSON, and little-endian coefficient buffers. Loading never executes pickle data:

```python
model.save("model.ppml")
restored = PPMLElasticNet.load("model.ppml", backend="auto")
```

Enabled fit checkpoints are written through an atomic temporary-file replacement. They contain
backend-neutral optimizer state and can resume with a different adapter or on CPU when the same
prepared data fingerprint and penalty settings are supplied. Model coefficients are likewise
backend-neutral: `load(..., backend="cpu" | "gpu" | "auto", device=...)` chooses the runtime used
for subsequent predictions without changing the serialized coefficients.

## Supported platforms

Regular GIL-enabled CPython 3.10 and newer is supported through a `cp310-abi3` extension. Release
automation targets manylinux2014 x86_64/aarch64, macOS x86_64/arm64, and Windows x86_64. Free-
threaded `abi3t`, musllinux, uncommon architectures, and package upload are outside the 0.1.0
scope.

Development setup, required checks, and pull-request conventions are documented in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

The package is licensed under the MIT License.
