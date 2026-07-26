# 0.1.0 release gate

The build and Trusted Publishing workflow is implemented, but an actual upload is intentionally
outside this repository task.

Before publishing:

1. Create or select the canonical hosted repository. Add its real source/documentation URLs to
   `pyproject.toml`; do not add placeholders.
2. Protect the GitHub `pypi` environment with the intended reviewers.
3. Register that repository, workflow `.github/workflows/release.yml`, environment `pypi`, and
   package name `ppml-estimator` as a PyPI Trusted Publisher (a pending publisher may be used for
   the first release).
4. Recheck that `https://pypi.org/pypi/ppml-estimator/json` returns HTTP 404. The local check on
   2026-07-26 returned 404; the release workflow repeats this immediately before the first publish.
5. Run CI, inspect the documented non-gating crossover benchmark on a real adapter, and publish a
   GitHub release whose tag exactly matches `v0.1.0`.

The release workflow builds five `cp310-abi3` wheels and one sdist, checks metadata and contents,
install-tests native wheels, reconstructs a wheel from the sdist, and publishes only through OIDC.
