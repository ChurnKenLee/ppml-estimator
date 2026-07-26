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
