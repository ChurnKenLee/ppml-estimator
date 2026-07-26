# Contributing

`ppml-estimator` is an alpha statistical package. Changes should preserve the normalized
group/component/membership model, the documented objective, and agreement between the Rayon
`f64` correctness backend and portable WGPU `f32` backend.

## Development setup

Prerequisites:

- CPython 3.10 or newer;
- Rust 1.92 or newer;
- [uv](https://docs.astral.sh/uv/);
- a Vulkan, Metal, or DirectX 12 adapter for WGPU tests (Mesa software Vulkan is sufficient).

Create the locked development environment and build the extension:

```console
uv sync --all-groups
uv run maturin develop --locked
```

The optional devenv configuration supplies Rust, maturin, Vulkan tooling, and Mesa. Within that
environment, `ppml-software-gpu <command>` runs a command against Mesa's software Vulkan adapter.

## Required checks

Run these before opening a pull request:

```console
cargo fmt --all -- --check
cargo check --workspace --all-targets --all-features --locked
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --all-features --locked

uv run ruff format --check --no-cache python scripts benchmarks
uv run ruff check --no-cache python scripts benchmarks
uv run basedpyright python
uv run pytest
```

Changes to preprocessing or numerical code should include a materialized or finite-difference
reference test. GPU comparisons should use the tolerances documented in the test suite and should
compare predictions and objectives near L1 active-set boundaries.

## Project boundaries

- Keep the promoted package domain-neutral.
- Do not modify historical `examples/rust-h2a-ppml-v*` sources as part of package work.
- Keep standard errors, penalized inference, ETWFE, multinomial models, and Bayesian methods out
  of the 0.1.x package.
- Do not commit virtual environments, caches, wheels, native extensions, benchmark output, or
  credentials.
- Never use pickle for model persistence.
- Treat the CPU `f64` implementation as the numerical oracle for WGPU work.

## Pull requests and releases

Keep pull requests focused and describe statistical-contract, serialization, backend, and
performance implications. Complete the pull request template and identify any checks that could
not be run locally.

Do not publish directly from a workstation. Releases must follow `RELEASE.md`: CI must pass, the
tag must match the package version, artifacts must pass inspection and installation tests, and
PyPI publication must use the protected GitHub environment and OIDC Trusted Publishing.
