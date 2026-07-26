"""Non-gating CPU/WGPU crossover benchmark for synthetic normalized data."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from ppml_estimator import FactorizedDataset, PPMLElasticNet, available_devices


def make_data(groups: int, components: int, memberships_per_group: int) -> FactorizedDataset:
    rng = np.random.default_rng(42)
    group_keys = [f"g{index}" for index in range(groups)]
    component_keys = [f"c{index}" for index in range(components)]
    membership_groups = np.repeat(group_keys, memberships_per_group).tolist()
    membership_components = rng.choice(
        component_keys, size=groups * memberships_per_group, replace=True
    ).tolist()
    exposure = rng.uniform(0.1, 2.0, size=len(membership_groups))
    outcomes = rng.poisson(5.0, size=groups).astype(float)
    if not outcomes.any():
        outcomes[0] = 1.0
    return FactorizedDataset.from_arrays(
        group_keys,
        component_keys,
        membership_groups,
        membership_components,
        outcomes,
        exposure,
        formula="1 + group_x + component_x + C(group_kind) + C(component_kind)",
        group_predictors={
            "group_x": rng.normal(size=groups),
            "group_kind": [f"k{index % 4}" for index in range(groups)],
        },
        component_predictors={
            "component_x": rng.normal(size=components),
            "component_kind": [f"t{index % 6}" for index in range(components)],
        },
    )


def timed_fit(data: FactorizedDataset, backend: str, device: int | None) -> tuple[float, object]:
    started = time.perf_counter()
    model = PPMLElasticNet(
        0.001,
        0.001,
        backend=backend,
        device=device,
        max_iter=100,
        tol=1e-5,
    ).fit(data)
    return time.perf_counter() - started, model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("crossover.csv"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1_000, 10_000])
    parser.add_argument("--components", type=int, default=100)
    parser.add_argument("--memberships-per-group", type=int, default=8)
    arguments = parser.parse_args()
    devices = available_devices()
    if not devices:
        raise SystemExit("No WGPU adapter is available")
    device = devices[0]
    rows: list[dict[str, object]] = []
    for groups in arguments.sizes:
        data = make_data(groups, arguments.components, arguments.memberships_per_group)
        cpu_seconds, cpu = timed_fit(data, "cpu", None)
        gpu_seconds, gpu = timed_fit(data, "gpu", int(device["index"]))
        denominator = np.maximum(np.abs(cpu.training_predictions_), 1e-8)
        relative = np.max(
            np.abs(gpu.training_predictions_ - cpu.training_predictions_) / denominator
        )
        rows.append(
            {
                "groups": groups,
                "components": arguments.components,
                "memberships": data.dimensions["memberships"],
                "features": data.dimensions["features"],
                "device": device["name"],
                "driver": device["driver"],
                "backend": device["backend"],
                "cpu_seconds": cpu_seconds,
                "gpu_seconds": gpu_seconds,
                "cpu_objective": cpu.convergence_report_["objective"],
                "gpu_objective": gpu.convergence_report_["objective"],
                "max_relative_prediction_difference": float(relative),
            }
        )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
