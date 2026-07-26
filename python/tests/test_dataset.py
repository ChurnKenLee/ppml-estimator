from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from ppml_estimator import (
    DataValidationError,
    FactorizedDataset,
    FormulaError,
    PPMLElasticNet,
    UnknownCategoryError,
)


def normalized_dicts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    groups = {
        "group_id": ["g1", "g2", "g3", "g4"],
        "y": [4.0, 2.0, 5.0, 3.0],
        "weight": [1.0, 2.0, 0.5, 1.0],
        "offset": [0.1, -0.2, 0.0, 0.05],
        "gx": [1.0, 2.0, 4.0, 7.0],
        "region": ["west", "east", "west", "north"],
        "period": ["pre", "pre", "post", "post"],
    }
    components = {
        "component_id": ["c1", "c2", "c3"],
        "cx": [2.0, 3.0, 8.0],
        "kind": ["field", "plant", "field"],
    }
    memberships = {
        "group_id": ["g1", "g1", "g2", "g3", "g3", "g4", "g4", "g4"],
        "component_id": ["c1", "c2", "c1", "c2", "c3", "c1", "c3", "c3"],
        "exposure": [1.0, 0.5, 1.2, 0.4, 0.8, 0.7, 0.2, 0.3],
    }
    return groups, components, memberships


def prepare(
    groups: object,
    components: object,
    memberships: object,
    *,
    formula: str = "1 + gx + cx + C(region) + C(kind) + C(region):cx",
) -> FactorizedDataset:
    return FactorizedDataset.from_frames(
        groups,
        components,
        memberships,
        formula=formula,
        group_key="group_id",
        component_key="component_id",
        outcome="y",
        exposure="exposure",
        weight="weight",
        offset="offset",
    )


def test_frame_backends_compile_identically_and_sum_duplicates() -> None:
    groups, components, memberships = normalized_dicts()
    datasets = [
        prepare(pd.DataFrame(groups), pd.DataFrame(components), pd.DataFrame(memberships)),
        prepare(pl.DataFrame(groups), pl.DataFrame(components), pl.DataFrame(memberships)),
        prepare(pa.table(groups), pa.table(components), pa.table(memberships)),
    ]
    assert len({dataset.fingerprint for dataset in datasets}) == 1
    assert len({dataset.feature_names for dataset in datasets}) == 1
    assert len({tuple(dataset.dimensions.items()) for dataset in datasets}) == 1
    assert datasets[0].dimensions["memberships"] == 7
    assert datasets[0].membership_keys_.count(("g4", "c3")) == 1


def test_array_api_is_lower_level_equivalent() -> None:
    groups, components, memberships = normalized_dicts()
    dataset = FactorizedDataset.from_arrays(
        groups["group_id"],
        components["component_id"],
        memberships["group_id"],
        memberships["component_id"],
        groups["y"],
        memberships["exposure"],
        formula="1 + gx + cx + C(region) + C(kind)",
        group_predictors={"gx": groups["gx"], "region": groups["region"]},
        component_predictors={"cx": components["cx"], "kind": components["kind"]},
        weights=groups["weight"],
        offsets=groups["offset"],
    )
    assert dataset.dimensions["groups"] == 4
    assert dataset.dimensions["components"] == 3
    assert dataset.dimensions["memberships"] == 7
    assert dataset.feature_names[0] == "Intercept"


def test_formula_supports_three_categories_slopes_and_power_expansion() -> None:
    groups, components, memberships = normalized_dicts()
    formula = (
        "0 + gx + cx + (C(region) + C(period) + C(kind))**3 + C(region):gx + C(region):C(kind):cx"
    )
    dataset = prepare(groups, components, memberships, formula=formula)
    assert set(dataset.present_orders) == {0, 1, 2, 3}
    assert any(
        name.startswith("C(region)") and name.endswith(":gx") for name in dataset.feature_names
    )
    assert any(
        name.startswith("C(region)") and name.endswith(":cx") and ":C(kind)" in name
        for name in dataset.feature_names
    )
    assert "Intercept" not in dataset.feature_names


def test_deterministic_reference_levels_and_scaling_are_persisted() -> None:
    groups, components, memberships = normalized_dicts()
    dataset = FactorizedDataset.from_frames(
        groups,
        components,
        memberships,
        formula="1 + gx + cx + C(region) + C(kind)",
        group_key="group_id",
        component_key="component_id",
        outcome="y",
        exposure="exposure",
        reference_levels={"region": "west", "kind": "plant"},
    )
    assert dataset.reference_levels == {"region": "west", "kind": "plant"}
    gx = dataset.schema.factor_map["gx"]
    assert gx.mean == pytest.approx(3.5)
    assert gx.scale == pytest.approx(math.sqrt(5.25))
    round_trip = type(dataset.schema).from_dict(dataset.schema.to_dict())
    assert round_trip.to_dict() == dataset.schema.to_dict()
    assert round_trip.design_hash == dataset.schema.design_hash


@pytest.mark.parametrize(
    ("formula", "message"),
    [
        ("1 + log(gx)", "not supported"),
        ("1 + gx:cx", "numeric-by-numeric"),
        ("1 + C(region):C(period):C(kind):C(extra)", "maximum is three"),
    ],
)
def test_unsafe_formula_terms_are_rejected(formula: str, message: str) -> None:
    groups, components, memberships = normalized_dicts()
    groups["extra"] = ["a", "b", "a", "b"]
    with pytest.raises(FormulaError, match=message):
        prepare(groups, components, memberships, formula=formula)


def test_ambiguous_predictor_is_rejected() -> None:
    groups, components, memberships = normalized_dicts()
    groups["shared"] = [1.0, 2.0, 3.0, 4.0]
    components["shared"] = [2.0, 3.0, 4.0]
    with pytest.raises(FormulaError, match="ambiguous"):
        prepare(groups, components, memberships, formula="1 + shared")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda g, _c, _m: g["group_id"].__setitem__(1, "g1"), "must be unique"),
        (lambda _g, _c, m: m["group_id"].__setitem__(0, "missing"), "foreign key"),
        (lambda g, _c, _m: g["y"].__setitem__(0, -1.0), "negative"),
        (lambda g, _c, _m: g.__setitem__("y", [0.0] * 4), "all outcomes"),
        (lambda g, _c, _m: g["weight"].__setitem__(0, -1.0), "negative"),
        (lambda _g, _c, m: m["exposure"].__setitem__(0, -1.0), "negative"),
        (lambda g, _c, _m: g["gx"].__setitem__(0, float("nan")), "nonfinite"),
        (lambda g, _c, _m: g.__setitem__("gx", [1.0] * 4), "zero variance"),
    ],
)
def test_relational_and_numeric_validation(
    mutation: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], None],
    message: str,
) -> None:
    groups, components, memberships = normalized_dicts()
    mutation(groups, components, memberships)
    with pytest.raises(DataValidationError, match=message):
        prepare(groups, components, memberships)


def test_every_group_requires_positive_exposure() -> None:
    groups, components, memberships = normalized_dicts()
    for index, group in enumerate(memberships["group_id"]):
        if group == "g2":
            memberships["exposure"][index] = 0.0
    with pytest.raises(DataValidationError, match="positive exposure"):
        prepare(groups, components, memberships)


def test_unknown_prediction_category_is_rejected_by_fitted_schema() -> None:
    groups, components, memberships = normalized_dicts()
    dataset = prepare(groups, components, memberships)
    prediction_groups = {key: list(values) for key, values in groups.items() if key != "y"}
    prediction_groups["region"][0] = "new-region"
    with pytest.raises(UnknownCategoryError, match="unknown category"):
        FactorizedDataset._from_schema(
            prediction_groups,
            components,
            memberships,
            dataset.schema,
        )


def test_memberships_reject_extra_values_and_keys_must_have_distinct_names() -> None:
    groups, components, memberships = normalized_dicts()
    memberships["membership_predictor"] = list(range(len(memberships["group_id"])))
    with pytest.raises(DataValidationError, match="unexpected columns"):
        prepare(groups, components, memberships)
    with pytest.raises(DataValidationError, match="must be different"):
        FactorizedDataset.from_frames(
            {"id": ["g1"], "y": [1.0]},
            {"id": ["c1"]},
            {"id": ["g1"], "exposure": [1.0]},
            formula="1",
            group_key="id",
            component_key="id",
            outcome="y",
        )


def test_strong_heredity_parent_schema_excludes_intercept() -> None:
    groups, components, memberships = normalized_dicts()
    hierarchical = prepare(
        groups,
        components,
        memberships,
        formula="1 + gx + C(region) + C(region):gx",
    )
    categorical_main = next(
        feature
        for feature in hierarchical.schema.features
        if feature.name.startswith("C(region)") and feature.numeric is None
    )
    assert categorical_main.parents == ()

    PPMLElasticNet(0.01, 0.01, heredity="strong", backend="cpu").fit(hierarchical)
    nonhierarchical = prepare(
        groups,
        components,
        memberships,
        formula="1 + C(region):gx",
    )
    with pytest.raises(FormulaError, match="requires every encoded interaction parent"):
        PPMLElasticNet(
            0.01,
            0.01,
            heredity="strong",
            backend="cpu",
        ).fit(nonhierarchical)
