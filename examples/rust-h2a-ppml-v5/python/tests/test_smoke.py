from __future__ import annotations

import json

import h2a_ppml


def test_stateful_session_smoke(tmp_path):
    data = h2a_ppml.synthetic()
    dimensions = json.loads(data.dimensions_json)
    assert dimensions["patches"] == 6
    assert dimensions["soil_cells"] == 4
    assert 0 < dimensions["signatures"] <= dimensions["soil_cells"]

    config = h2a_ppml.default_config()
    config["outer_iterations"] = 1
    config["patience"] = 2
    config["outer_backtracking_steps"] = 1
    config["inner"]["max_iterations"] = 40
    config["inner"]["log_every"] = 0
    config["final_fit"]["max_iterations"] = 60
    config["final_fit"]["log_every"] = 0
    config["alo"]["hutchinson_samples"] = 1
    config["alo"]["cg_max_steps"] = 50

    session = h2a_ppml.BilevelSession(
        data,
        tmp_path / "checkpoint.json",
        tmp_path / "history.csv",
        config,
        reset=True,
    )
    reports = session.run_steps()
    assert len(reports) == 1
    assert reports[0]["selected_alo"] <= reports[0]["current_alo"] + 1e-8
    assert session.is_complete

    output = tmp_path / "predictions.parquet"
    result = session.finish(output)
    assert output.is_file()
    assert result["dimensions"]["active_parameters"] > 0
    assert result["final_fit"]["iterations"] > 0

    admm_output = tmp_path / "admm_predictions.parquet"
    admm = h2a_ppml.fit_admm(
        data,
        [0.01, 0.02, 0.04],
        [0.005, 0.01, 0.02],
        {"max_iterations": 2, "log_every": 0},
        output_path=admm_output,
    )
    assert admm["iterations"] == 2
    assert admm["full_objective"] < float("inf")
    assert admm_output.is_file()


def test_etwfe_fractional_logit_mundlak_and_multinomial():
    y: list[float] = []
    units: list[int] = []
    times: list[int] = []
    cohorts: list[int | None] = []
    x: list[float] = []
    for unit in range(12):
        cohort = 2 if unit < 4 else 3 if unit < 8 else None
        for period in range(4):
            value = unit / 12 - 0.5
            eta = -0.4 + 0.15 * period + 0.3 * value
            if cohort is not None and period >= cohort:
                eta += 0.5
            y.append(1 / (1 + pow(2.718281828459045, -eta)))
            units.append(unit)
            times.append(period)
            cohorts.append(cohort)
            x.append(value)

    panel = {
        "y": y,
        "unit_ids": units,
        "time": times,
        "cohort_start": cohorts,
        "covariates": x,
        "covariate_columns": 1,
        "covariate_names": ["x"],
        "weights": [1.0] * len(y),
    }
    transformed = h2a_ppml.append_mundlak(panel)
    assert transformed["covariate_columns"] == 3

    options = h2a_ppml.default_etwfe_options()
    options["solver"]["max_iterations"] = 2000
    options["solver"]["tolerance"] = 1e-7
    options["solver_method"] = "admm"
    options["admm"].update(
        {
            "max_iterations": 5000,
            "absolute_tolerance": 1e-8,
            "relative_tolerance": 1e-7,
            "stationarity_tolerance": 1e-8,
            "over_relaxation": 1.0,
            "x_gradient_tolerance": 1e-9,
            "log_every": 0,
        }
    )
    request = {"input": panel, "family": "bernoulli", **options}
    result = h2a_ppml.fit_etwfe(request)
    assert result["solver_method"] == "admm"
    assert result["atts"]
    assert result["pretrend_wald"]["p_value"] >= 0.0
    assert result["dimensions"]["observations"] == len(y)
    assert result["dimensions"]["active_parameters"] > 0
    assert result["timings"]["total_seconds"] > 0.0

    multinomial = h2a_ppml.fit_multinomial(
        {
            "design": {
                "nrows": 4,
                "ncols": 2,
                "row_ptr": [0, 2, 4, 6, 8],
                "column_indices": [0, 1, 0, 1, 0, 1, 0, 1],
                "values": [1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0],
                "column_names": ["intercept", "x"],
            },
            "outcomes": [
                0.8, 0.1, 0.1,
                0.4, 0.4, 0.2,
                0.1, 0.5, 0.4,
                0.05, 0.2, 0.75,
            ],
            "classes": 3,
        },
        l2=1e-5,
    )
    assert multinomial["model"]["classes"] == 3


def test_bayesian_glm_selected_lrvb_columns():
    result = h2a_ppml.fit_bayesian_glm(
        {
            "family": "gaussian",
            "data": {
                "design": {
                    "nrows": 4,
                    "ncols": 2,
                    "row_ptr": [0, 2, 4, 6, 8],
                    "column_indices": [0, 1, 0, 1, 0, 1, 0, 1],
                    "values": [1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0],
                    "column_names": ["intercept", "x"],
                },
                "y": [0.1, 0.9, 2.0, 2.8],
            },
            "horseshoe": {"exact_trace_limit": 16},
            "advi": {"max_iterations": 8, "samples_per_step": 4, "patience": 2},
            "lrvb": {
                "probe_samples": 4,
                "damping": 1.0,
                "solver": "minres",
                "symmetry_tolerance": 0.05,
                "krylov_rtol": 1e-5,
                "krylov_max_steps": 100,
            },
            "covariance_columns": [0, 1],
            "allow_unconverged_advi": True,
        }
    )
    assert result["hyper_dimension"] == 4
    assert result["latent_dimension"] == 2
    assert result["covariance"] is None
    assert len(result["covariance_columns"]["values"]) == 8
