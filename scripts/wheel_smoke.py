#!/usr/bin/env python3
"""Exercise the installed abi3 wheel without importing the source tree."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from ppml_estimator import FactorizedDataset, PPMLElasticNet, __version__


def main() -> None:
    assert __version__ == "0.1.0"
    data = FactorizedDataset.from_arrays(
        ["g1", "g2", "g3"],
        ["c1", "c2"],
        ["g1", "g1", "g2", "g3", "g3"],
        ["c1", "c2", "c1", "c1", "c2"],
        [2.0, 1.0, 3.0],
        [1.0, 0.4, 0.8, 0.5, 0.9],
        formula="1 + group_x + component_x",
        group_predictors={"group_x": [1.0, 2.0, 4.0]},
        component_predictors={"component_x": [2.0, 5.0]},
    )
    model = PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=100,
        tol=1e-7,
    ).fit(data)
    assert np.isfinite(model.coef_).all()
    assert np.isfinite(model.predict(data)).all()
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "smoke.ppml"
        model.save(archive)
        restored = PPMLElasticNet.load(archive, backend="cpu")
        np.testing.assert_allclose(restored.predict(data), model.predict(data))


if __name__ == "__main__":
    main()
