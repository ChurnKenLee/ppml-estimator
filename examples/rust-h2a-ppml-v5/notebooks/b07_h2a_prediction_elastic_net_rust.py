import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import h2a_ppml
    import marimo as mo

    return Path, h2a_ppml, json, mo


@app.cell
def _(h2a_ppml, json, mo):
    data_dir = mo.ui.text(label="Input Parquet directory", full_width=True)
    output_path = mo.ui.text(
        value="h2a_prediction_using_elastic_net_continuous_basis.parquet",
        label="Prediction output",
        full_width=True,
    )
    checkpoint_path = mo.ui.text(
        value="meta_ppml_opt_checkpoint.json",
        label="Checkpoint",
        full_width=True,
    )
    history_path = mo.ui.text(value="meta_ppml_opt_log.csv", label="History CSV", full_width=True)
    config_editor = mo.ui.code_editor(
        value=json.dumps(h2a_ppml.default_config(), indent=2),
        language="json",
        label="Optimizer configuration",
        min_height=420,
    )
    reset = mo.ui.checkbox(label="Reset compatible checkpoint", value=False)
    run = mo.ui.run_button(label="Run Rust bilevel optimizer")
    mo.vstack(
        [
            mo.md("# Compositional H-2A PPML — Rust engine"),
            mo.md(
                "The Rust/PyO3 session performs projected Parquet loading, signature "
                "collapse, Rayon FISTA, implicit ALO, checkpointing, and final output."
            ),
            data_dir,
            output_path,
            mo.hstack([checkpoint_path, history_path], widths="equal"),
            config_editor,
            mo.hstack([reset, run]),
        ]
    )
    return (
        checkpoint_path,
        config_editor,
        data_dir,
        history_path,
        output_path,
        reset,
        run,
    )


@app.cell
def _(
    Path,
    checkpoint_path,
    config_editor,
    data_dir,
    h2a_ppml,
    history_path,
    json,
    mo,
    output_path,
    reset,
    run,
):
    mo.stop(not run.value, mo.callout("Configure the run, then press the button.", kind="info"))
    mo.stop(not data_dir.value.strip(), mo.callout("Choose an input directory.", kind="warn"))

    _config = json.loads(config_editor.value)
    _data = h2a_ppml.prepare(Path(data_dir.value))
    _session = h2a_ppml.BilevelSession(
        _data,
        Path(checkpoint_path.value),
        Path(history_path.value),
        _config,
        reset=reset.value,
    )
    _reports = []
    while not _session.is_complete:
        _reports.extend(_session.run_steps(1))
    _result = _session.finish(Path(output_path.value))
    mo.vstack(
        [
            mo.md("## Fit complete"),
            mo.ui.table(_reports),
            mo.md(f"```json\n{json.dumps(_result, indent=2)}\n```"),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
