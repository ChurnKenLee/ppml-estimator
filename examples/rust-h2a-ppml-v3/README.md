# h2a-ppml

Production Rust port of the compositional H-2A PPML elastic-net marimo/JAX notebook, plus a sparse nonlinear ETWFE/QMLE engine. The crate includes a CLI, stateful Rust APIs, fused CubeCL/WGPU forward kernels, a thin PyO3 extension, uv/maturin packaging, type stubs, and a marimo front end.

## What is implemented

- Exact order-1 through order-3 categorical interactions, categorical-by-continuous slopes, elastic-net proximal updates, and strong-heredity multipliers.
- County-year Poisson aggregation with the notebook's exposure semantics and upper log-rate clipping.
- Projected reads of the four required Parquet files; unused columns are never materialized.
- Soil values stored once per soil cell and county/climate values stored once per county-year. Patch rows retain only maps and exposure, preserving the soil-cell × year factorization.
- Categorical-signature collapse: identical categorical rows share precomposed coefficients. Group/signature and group/patch CSR indices eliminate repeated gathers.
- Rayon reductions for forward evaluation, score/gradient assembly, Fisher and observed Hessian-vector products, and signature-aware scatter operations.
- Adaptive-restart FISTA with backtracking and a persistent Lipschitz warm start.
- Fisher-PCG by default, with a Fisher-Jacobi preconditioner and trace/adjoint warm starts. Symmetric-indefinite observed Hessians can use MINRES.
- Hutchinson ALO and implicit KKT meta-gradients. An Adam outer proposal is accepted only after fitting it and recomputing the reported ALO; failed proposals are backtracked or rejected.
- Atomic, fingerprint-validated checkpoint/resume, including Adam, inner-model, and Lipschitz state.
- Real counters for preprocessing, forward, gradient, HVP, FISTA, and ALO time, plus `P` patches, `S` signatures, soil cells, group-signature pairs, groups, parameters, and active parameters.
- Three CubeCL kernels: signature composition, soil-continuous contribution, and a fused group forward/exposure/reduction kernel. The `cubecl-wgpu` feature keeps GPU dependencies opt-in.
- A separate sparse ETWFE/GLM layer covering Wooldridge's canonical linear-normal, logit-Bernoulli (binary and fractional), logit-binomial, softmax-multinomial/multiple-fractional, and exponential-Poisson QMLE cases.
- Unequal-probability and frequency weights, Poisson offsets/exposure, binomial trial totals, panel and repeated-cross-section sampling, and unbalanced panels.
- Fully interacted cohort, calendar-time, covariate, and cohort×calendar treatment cells; all-treated designs use the last cohort as the reference. Treatment exit cohorts, categorical dose levels, and continuous treatment intensities are supported.
- Active-wave unit means and cross-sectional period means for two-way Mundlak regression, including optional weighted means.
- Prediction-difference ATTs on difference, ratio, percent, or log-ratio scales, analytic Jacobians, CR1 cluster-robust sandwich covariance, delta-method intervals, dynamic/static/overall aggregation, event-study leads, cohort-polynomial trends, and rank-aware cluster-robust Wald tests.
- A control-only imputation estimator and a numerical canonical-link pooled/imputation equivalence test.

The numerical core is analytic sparse Rust in `f64`. This avoids a dense patch design and avoids reverse-over-reverse autodiff. The optional CubeCL path uses `f32`, matching the broadly portable WGPU surface.

## Rust build and verification

Rust 1.92 or newer is required.

```sh
cargo test --lib --bins
cargo clippy --all-targets --all-features -- -D warnings
cargo check --features cubecl-wgpu
cargo run --release -- smoke --reset --outer-iterations 2
```

The test suite includes:

- collapsed-signature versus legacy patch-gather forward equivalence;
- signature-aware gradient versus legacy scatter equivalence;
- analytic gradient and HVP finite-difference checks;
- Fisher positive-semidefiniteness;
- PCG SPD and MINRES symmetric-indefinite systems;
- Parquet projection/preprocessing/output round trip;
- non-worsening reported-ALO outer acceptance; and
- stateful checkpoint resume.
- weighted fractional-logit and multinomial softmax fits;
- frequency-weight versus replicated-row equivalence;
- weighted analytic gradient and Hessian-vector finite differences;
- pooled versus imputation ATT equivalence;
- unbalanced two-way Mundlak means, all-treated panels, treatment exit; and
- clustered sandwich, delta-method, and pretrend Wald inference.

## Nonlinear ETWFE API

The general panel layer follows the fully flexible pooled specification in Wooldridge (2023): cohort and time controls, their covariate interactions, and separate cohort×calendar treatment terms (plus centered treatment×covariate interactions). It deliberately does not interpret a nonlinear treatment coefficient as an ATT. Every ATT is recomputed as a weighted prediction contrast with the treatment block on versus off, and its full Jacobian is passed through the clustered covariance matrix.

```rust
use h2a_ppml::{EtwfeRequest, fit_etwfe};

let request: EtwfeRequest = serde_json::from_str(include_str!("request.json"))?;
let result = fit_etwfe(&request)?;
for att in &result.atts {
    println!("g={:?}, t={:?}: {} ({:?})", att.cohort, att.period,
             att.estimate, att.standard_error);
}
# Ok::<(), anyhow::Error>(())
```

`PanelInput.cohort_start = None` marks never-treated observations. When no such observations exist, the last-entry cohort is omitted and acts as the comparison group; its own treatment effects are not reported. `cohort_end` is inclusive and creates entry/exit cohorts. For time-varying controls, use only controls not caused by treatment; `MundlakConfig` can append active-wave unit means and period means before interactions are built.

The high-level Python path is JSON-compatible and releases the GIL during estimation:

```python
import h2a_ppml

options = h2a_ppml.default_etwfe_options()
request = {
    "input": {
        "y": y,
        "unit_ids": unit,
        "time": year,
        "cohort_start": first_treated,  # Python None means never treated
        "covariates": x_row_major,
        "covariate_columns": len(x_names),
        "covariate_names": x_names,
        "weights": sampling_weights,
        "cluster_ids": unit,
    },
    "family": "bernoulli",  # gaussian, poisson, bernoulli, or binomial
    **options,
}
result = h2a_ppml.fit_etwfe(request)
print(result["atts"], result["pretrend_wald"])
```

For multinomial or multiple-fractional responses, call `fit_multinomial` with a CSR `design`, row-major `outcomes`, and `classes`. The reference class is zero. The Rust `Family` and `Link` traits and `FamilyKind`/`LinkKind` enums are public for custom integrations.

Inference uses one-way clusters (`cluster_ids`, defaulting to unit IDs). Sampling and frequency weights multiply at the observation level. The score normalization is by total combined weight; cluster meat uses the summed weighted observation scores. CR1 correction and eigenvalue tolerances are configurable. Regularized models use active-set inference; unpenalized QMLE remains the recommended specification for formal ETWFE inference.

### Signature/Rayon benchmark

```sh
cargo bench --bench signature_kernels
```

The fixture has 24,576 patches, 16,384 soil cells, 12,288 groups, four reused categorical signatures, 20 county variables, and 22 soil variables. On the included verification machine, the collapsed Rayon forward measured about 2.33–2.83 ms versus 6.22–6.26 ms for the legacy gather path. Criterion results are hardware- and thread-count-dependent.

## Production CLI

The input directory must contain:

- `bea_farm_nonfarm_emp.parquet`
- `h2a_aggregated.parquet`
- `county_h2a_prediction_climate_basis_annual.parquet`
- `county_h2a_prediction_gnatsgo_soil_cells.parquet`

```sh
cargo run --release -- fit \
  --data /path/to/intermediate \
  --output /path/to/intermediate/h2a_prediction_using_elastic_net_continuous_basis.parquet \
  --checkpoint /path/to/meta_ppml_opt_checkpoint.json \
  --history /path/to/meta_ppml_opt_log.csv \
  --threads 0 \
  --hessian fisher \
  --krylov pcg
```

`--threads 0` uses available parallelism. The production defaults are 1,000 outer iterations, patience 50, 500 inner FISTA iterations, two Hutchinson probes, Fisher-PCG with diagonal preconditioning, and a strict 1,000-iteration final refit. Use `--hessian observed --krylov minres` for the observed symmetric-indefinite system. Run `h2a-ppml fit --help` for all controls.

The CLI reports dimensions and cumulative timings, and history rows record ALO acceptance, backtracks, active parameters, Krylov iterations/failures, FISTA state, and Lipschitz state.

## Stateful Rust API

```rust
use h2a_ppml::{BilevelConfig, BilevelSession, prepare_from_parquet};

let data = prepare_from_parquet("/path/to/intermediate")?;
let mut session = BilevelSession::new(
    data,
    "meta_ppml_opt_checkpoint.json",
    "meta_ppml_opt_log.csv",
    BilevelConfig::default(),
    false,
)?;

while !session.is_complete() {
    let report = session.step()?;
    println!("reported ALO = {}", report.selected_alo);
}
let result = session.finish()?;
# Ok::<(), anyhow::Error>(())
```

`BilevelSession::new_shared` accepts `Arc<PreparedData>` so host bindings can share real-data arrays without copying them.

## Python, uv, maturin, and marimo

Install/build the abi3 extension and development tools:

```sh
uv sync
uv run pytest -q
uv build --wheel
```

Install notebook dependencies and launch the Rust-backed marimo app:

```sh
uv sync --extra notebook
uv run marimo run notebooks/b07_h2a_prediction_elastic_net_rust.py
```

Python usage:

```python
from pathlib import Path
import h2a_ppml

data = h2a_ppml.prepare(Path("/path/to/intermediate"))
config = h2a_ppml.default_config()
config["threads"] = 8
config["alo"]["hessian_mode"] = "Fisher"
config["alo"]["krylov_method"] = "Pcg"

session = h2a_ppml.BilevelSession(
    data,
    "meta_ppml_opt_checkpoint.json",
    "meta_ppml_opt_log.csv",
    config,
)
while not session.is_complete:
    print(session.run_steps(1)[0])
result = session.finish("predictions.parquet")
```

Long preparation, optimization, and final-fit calls release the GIL. `python/h2a_ppml/_core.pyi` and `py.typed` ship with the wheel.

## CubeCL/WGPU API

Compile the opt-in backend:

```sh
cargo check --features cubecl-wgpu
cargo run --example cubecl_wgpu_smoke --features cubecl-wgpu
```

The example compares the fused result to the Rayon oracle on an available WGPU adapter. Call `h2a_ppml::gpu::forward_cubecl_wgpu(device, model, data)` directly to integrate it. Its three launches keep signature composition and soil contribution separate, then fuse patch prediction, clipping, exposure multiplication, and county-year reduction into one group kernel. The normal Rayon implementation remains the `f64` correctness oracle and the default optimizer path.

## Model and solver details

For patch `p` in county-year `g`,

```text
eta_p = bias + categorical intercepts/slopes
m_p   = exposure_p * exp(min(eta_p, 15))
mu_g  = sum(p in g) m_p
```

The weighted-mean Poisson score is `sum_g w_g [mu_g - y_g log(mu_g + 1e-7)] / sum_g w_g`. If `x_p` is the sparse patch design and `a_g = 1 - y_g/(mu_g + eps)`, its gradient is

```text
(1/sum_g w_g) * sum_p w_g * a_g * m_p * x_p.
```

Fisher-PCG is the preferred implicit solver because the Fisher operator is positive semidefinite before damping, making PCG and a positive diagonal preconditioner appropriate. MINRES is available for the observed Hessian, whose residual term can make it indefinite. All Krylov solves operate only on the active parameter set and reuse prior trace/adjoint solutions.

## Method reference

The ETWFE implementation follows Jeffrey M. Wooldridge, “Simple approaches to nonlinear difference-in-differences with panel data,” *The Econometrics Journal* 26(3), C31–C66 (2023), [doi:10.1093/ectj/utad016](https://doi.org/10.1093/ectj/utad016). The software supplies estimators and diagnostics; identification still depends on the paper’s conditional no-anticipation, index parallel-trends, overlap, and correct conditional-mean assumptions.
