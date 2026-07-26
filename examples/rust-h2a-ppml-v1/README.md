# h2a-ppml

This is a working Rust port of `b07_h2a_prediction_elastic_net.py`, the marimo/JAX notebook for compositional county-level PPML with:

- patch exposure and county-year aggregation;
- order-1 through order-3 categorical interactions;
- categorical-by-continuous slopes;
- exact elastic-net proximal updates;
- strong-heredity L1 multipliers;
- adaptive-restart FISTA with backtracking;
- stochastic ALO-CV with an active-set Hutchinson trace estimate;
- matrix-free implicit meta-gradients and Adam hyperparameter tuning;
- atomic, validated checkpoint/resume; and
- county-level Parquet output.

The numerical core is explicit sparse Rust rather than Burn autodiff. For this model the gradient and Hessian-vector product have compact analytic forms. That avoids a dense patch design matrix and avoids relying on unsupported second-order reverse-over-reverse autodiff. Computation uses `f64`; the notebook uses JAX `float32`.

## Build and verify

Rust 1.85 or newer is required.

```sh
cargo test --all-targets
cargo clippy --all-targets -- -D warnings
cargo run --release -- smoke --reset --outer-iterations 2
```

The smoke command runs preprocessing-equivalent model structures, FISTA, ALO, implicit differentiation, Adam, checkpointing, final refit, and Parquet writing.

## Production run

The input directory must contain:

- `bea_farm_nonfarm_emp.parquet`
- `h2a_aggregated.parquet`
- `county_h2a_prediction_climate_basis_annual.parquet`
- `county_h2a_prediction_gnatsgo_soil_cells.parquet`

Run:

```sh
cargo run --release -- fit \
  --data /path/to/intermediate \
  --output /path/to/intermediate/h2a_prediction_using_elastic_net_continuous_basis.parquet \
  --checkpoint /path/to/meta_ppml_opt_checkpoint.json \
  --history /path/to/meta_ppml_opt_log.csv
```

Defaults match the notebook's production settings: 1,000 outer iterations, patience 50, 500 inner FISTA iterations, two Hutchinson samples, and a 1,000-iteration strict final refit. Run `h2a-ppml fit --help` for every tuning option. A checkpoint is resumed automatically only when its data fingerprint and parameter layout match. Pass `--reset` to start over.

## Mathematical implementation

For patch `p` in county-year `g`, the model computes

```text
eta_p = bias + sparse categorical intercepts and slopes
m_p   = exposure_p * exp(min(eta_p, 15))
mu_g  = sum_{p in g} m_p
```

and minimizes mean `mu_g - y_g log(mu_g + 1e-7)` plus elastic-net penalties. If `x_p` denotes the sparse patch design and `a_g = 1 - y_g/(mu_g + eps)`, the Poisson gradient is

```text
(1/G) * sum_p a_g m_p x_p.
```

The Hessian-vector product includes both the patch direction and the induced county-total direction. Unit tests compare the analytic gradient and HVP to central finite differences.

The ALO trace uses the active parameter subspace. The Hutchinson leverage estimate is deliberately excluded from the outer derivative, matching the notebook's `stop_gradient`. The implicit adjoint is therefore driven by the mean group-NLL gradient, then mapped to L1/L2 KKT derivatives and through the softplus parameterization.

