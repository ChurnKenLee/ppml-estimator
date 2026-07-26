"""Normalized data validation and factorization-safe formula compilation."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import narwhals as nw
import numpy as np
from formulaic import Formula
from formulaic.formula import SimpleFormula

from . import _core
from ._exceptions import DataValidationError, FormulaError, UnknownCategoryError

_IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$", flags=re.UNICODE)
_CATEGORICAL = re.compile(r"^C\(\s*([A-Za-z_]\w*)\s*\)$", flags=re.UNICODE)
_RESERVED_ARRAY_GROUP = "__ppml_group_key__"
_RESERVED_ARRAY_COMPONENT = "__ppml_component_key__"
_RESERVED_ARRAY_OUTCOME = "__ppml_outcome__"
_RESERVED_ARRAY_EXPOSURE = "__ppml_exposure__"
_RESERVED_ARRAY_WEIGHT = "__ppml_weight__"
_RESERVED_ARRAY_OFFSET = "__ppml_offset__"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            return not math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return True
    # Narwhals normally turns backend nulls into None. This catches NaT-like scalars
    # without importing any supported dataframe backend.
    try:
        comparison = value != value
        return isinstance(comparison, bool) and comparison
    except (TypeError, ValueError):
        return True


def _tagged_scalar(value: Any, *, label: str) -> dict[str, Any]:
    if _is_missing(value):
        raise DataValidationError(f"{label} contains a missing or nonfinite value")
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, numbers.Integral):
        return {"type": "int", "value": int(value)}
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            raise DataValidationError(f"{label} contains a missing or nonfinite value")
        return {"type": "float", "value": number}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, datetime):
        return {"type": "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {"type": "date", "value": value.isoformat()}
    raise DataValidationError(
        f"{label} contains unsupported value {value!r} of type {type(value).__name__}; "
        "use strings, booleans, numbers, dates, or datetimes"
    )


def _token(value: Any, *, label: str) -> str:
    return _canonical_json(_tagged_scalar(value, label=label))


def _display_tagged(value: dict[str, Any]) -> str:
    raw = value["value"]
    if value["type"] == "str":
        return str(raw)
    if value["type"] == "bool":
        return "True" if raw else "False"
    return str(raw)


def _frame_columns(frame: Any, *, name: str) -> dict[str, list[Any]]:
    if isinstance(frame, Mapping):
        columns: dict[str, list[Any]] = {}
        for column, values in frame.items():
            if not isinstance(column, str):
                raise DataValidationError(f"{name} column names must be strings")
            if isinstance(values, (str, bytes)):
                raise DataValidationError(f"{name}.{column} must be a column sequence")
            try:
                columns[column] = list(values)
            except TypeError as error:
                raise DataValidationError(f"{name}.{column} must be a column sequence") from error
    else:
        try:
            wrapped = nw.from_native(frame, eager_only=True)
        except Exception as error:
            raise DataValidationError(
                f"{name} must be a pandas, Polars, PyArrow, or Narwhals-compatible eager frame"
            ) from error
        if not all(isinstance(column, str) for column in wrapped.columns):
            raise DataValidationError(f"{name} column names must be strings")
        if len(set(wrapped.columns)) != len(wrapped.columns):
            raise DataValidationError(f"{name} contains duplicate column names")
        columns = {column: wrapped.get_column(column).to_list() for column in wrapped.columns}
    if not columns:
        raise DataValidationError(f"{name} has no columns")
    lengths = {len(values) for values in columns.values()}
    if len(lengths) != 1:
        raise DataValidationError(f"{name} columns have inconsistent lengths")
    if not lengths or next(iter(lengths)) == 0:
        raise DataValidationError(f"{name} has no rows")
    return columns


def _numeric_column(values: Sequence[Any], *, label: str) -> list[float]:
    output: list[float] = []
    for row, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise DataValidationError(f"{label} row {row} is not numeric")
        number = float(value)
        if not math.isfinite(number):
            raise DataValidationError(f"{label} row {row} is missing or nonfinite")
        output.append(number)
    return output


def _infer_numeric(values: Sequence[Any]) -> bool:
    return all(
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
        for value in values
    )


def _unique_key_index(values: Sequence[Any], *, label: str) -> tuple[list[str], dict[str, int]]:
    tokens: list[str] = []
    index: dict[str, int] = {}
    for row, value in enumerate(values):
        token = _token(value, label=f"{label} row {row}")
        if token in index:
            raise DataValidationError(
                f"{label} must be unique; rows {index[token]} and {row} are duplicates"
            )
        index[token] = row
        tokens.append(token)
    return tokens, index


@dataclass(frozen=True)
class Level:
    token: str
    value: dict[str, Any]
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {"token": self.token, "value": self.value, "label": self.label}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Level:
        return cls(
            token=str(value["token"]),
            value=dict(value["value"]),
            label=str(value["label"]),
        )


@dataclass(frozen=True)
class FactorEncoding:
    name: str
    source: str
    categorical: bool
    explicit_categorical: bool
    mean: float | None
    scale: float | None
    levels: tuple[Level, ...]
    reference: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "categorical": self.categorical,
            "explicit_categorical": self.explicit_categorical,
            "mean": self.mean,
            "scale": self.scale,
            "levels": [level.to_dict() for level in self.levels],
            "reference": self.reference,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FactorEncoding:
        return cls(
            name=str(value["name"]),
            source=str(value["source"]),
            categorical=bool(value["categorical"]),
            explicit_categorical=bool(value["explicit_categorical"]),
            mean=None if value["mean"] is None else float(value["mean"]),
            scale=None if value["scale"] is None else float(value["scale"]),
            levels=tuple(Level.from_dict(level) for level in value["levels"]),
            reference=None if value["reference"] is None else str(value["reference"]),
        )


@dataclass(frozen=True)
class ParsedTerm:
    factors: tuple[str, ...]
    categorical: tuple[str, ...]
    numeric: str | None
    position: int


@dataclass(frozen=True)
class FeatureEncoding:
    name: str
    order: int
    categorical: tuple[str, ...]
    level_tokens: tuple[str, ...]
    numeric: str | None
    position: int
    parents: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "order": self.order,
            "categorical": list(self.categorical),
            "level_tokens": list(self.level_tokens),
            "numeric": self.numeric,
            "position": self.position,
            "parents": list(self.parents),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FeatureEncoding:
        return cls(
            name=str(value["name"]),
            order=int(value["order"]),
            categorical=tuple(str(item) for item in value["categorical"]),
            level_tokens=tuple(str(item) for item in value["level_tokens"]),
            numeric=None if value["numeric"] is None else str(value["numeric"]),
            position=int(value["position"]),
            parents=tuple(str(item) for item in value.get("parents", [])),
        )


@dataclass(frozen=True)
class FormulaSchema:
    formula: str
    group_key: str
    component_key: str
    outcome: str
    exposure: str
    weight: str | None
    offset: str | None
    standardize: bool
    predictor_clip: float
    factors: tuple[FactorEncoding, ...]
    features: tuple[FeatureEncoding, ...]
    format_version: int = 1

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(feature.name for feature in self.features)

    @property
    def feature_orders(self) -> tuple[int, ...]:
        return tuple(feature.order for feature in self.features)

    @property
    def present_orders(self) -> tuple[int, ...]:
        return tuple(sorted({order for order in self.feature_orders if order >= 0}))

    @property
    def factor_map(self) -> dict[str, FactorEncoding]:
        return {factor.name: factor for factor in self.factors}

    @property
    def reference_levels(self) -> dict[str, Any]:
        references: dict[str, Any] = {}
        for factor in self.factors:
            if not factor.categorical or factor.reference is None:
                continue
            level = next(level for level in factor.levels if level.token == factor.reference)
            references[factor.name] = level.value["value"]
        return references

    @property
    def design_hash(self) -> str:
        value = {
            "formula": self.formula,
            "standardize": self.standardize,
            "factors": [factor.to_dict() for factor in self.factors],
            "features": [feature.to_dict() for feature in self.features],
        }
        return hashlib.sha256(_canonical_json(value).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "formula": self.formula,
            "group_key": self.group_key,
            "component_key": self.component_key,
            "outcome": self.outcome,
            "exposure": self.exposure,
            "weight": self.weight,
            "offset": self.offset,
            "standardize": self.standardize,
            "predictor_clip": self.predictor_clip,
            "factors": [factor.to_dict() for factor in self.factors],
            "features": [feature.to_dict() for feature in self.features],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FormulaSchema:
        if int(value.get("format_version", -1)) != 1:
            raise DataValidationError("unsupported formula schema version")
        return cls(
            format_version=1,
            formula=str(value["formula"]),
            group_key=str(value["group_key"]),
            component_key=str(value["component_key"]),
            outcome=str(value["outcome"]),
            exposure=str(value["exposure"]),
            weight=None if value["weight"] is None else str(value["weight"]),
            offset=None if value["offset"] is None else str(value["offset"]),
            standardize=bool(value["standardize"]),
            predictor_clip=float(value["predictor_clip"]),
            factors=tuple(FactorEncoding.from_dict(item) for item in value["factors"]),
            features=tuple(FeatureEncoding.from_dict(item) for item in value["features"]),
        )


def _factor_source(
    name: str,
    groups: Mapping[str, Sequence[Any]],
    components: Mapping[str, Sequence[Any]],
) -> str:
    in_groups = name in groups
    in_components = name in components
    if in_groups and in_components:
        raise FormulaError(
            f"predictor {name!r} is ambiguous because it appears in both groups and components"
        )
    if in_groups:
        return "groups"
    if in_components:
        return "components"
    raise FormulaError(f"formula references unknown predictor {name!r}")


def _parse_formula(
    formula: str,
    groups: Mapping[str, Sequence[Any]],
    components: Mapping[str, Sequence[Any]],
) -> tuple[list[ParsedTerm], dict[str, tuple[str, bool]]]:
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaError("formula must be a nonempty string")
    if "~" in formula:
        raise FormulaError("use a one-sided predictor formula; outcome is configured separately")
    try:
        parsed = Formula.from_spec(formula)
    except Exception as error:
        raise FormulaError(f"invalid Wilkinson formula: {error}") from error
    if not isinstance(parsed, SimpleFormula):
        raise FormulaError("formula must have one unstructured predictor side")
    terms: list[ParsedTerm] = []
    factors: dict[str, tuple[str, bool]] = {}
    for position, term in enumerate(parsed):
        categorical_names: list[str] = []
        numeric_names: list[str] = []
        factor_names: list[str] = []
        if len(term.factors) == 1 and term.factors[0].expr == "1":
            terms.append(
                ParsedTerm(
                    factors=("1",),
                    categorical=(),
                    numeric=None,
                    position=position,
                )
            )
            continue
        for factor in term.factors:
            expression = factor.expr
            explicit = False
            categorical_match = _CATEGORICAL.fullmatch(expression)
            if categorical_match:
                name = categorical_match.group(1)
                explicit = True
            elif factor.eval_method.value == "lookup" and _IDENTIFIER.fullmatch(expression):
                name = expression
            else:
                raise FormulaError(
                    f"factor {expression!r} is not supported; only bare columns and C(column) "
                    "are factorization-safe"
                )
            if name in factor_names:
                raise FormulaError(f"term {term!s} repeats factor {name!r}")
            source = _factor_source(name, groups, components)
            values = groups[name] if source == "groups" else components[name]
            categorical = explicit or not _infer_numeric(values)
            previous = factors.get(name)
            if previous is not None and previous != (source, categorical):
                raise FormulaError(
                    f"predictor {name!r} is used inconsistently as numeric and categorical"
                )
            factors[name] = (source, categorical)
            factor_names.append(name)
            if categorical:
                categorical_names.append(name)
            else:
                numeric_names.append(name)
        if len(numeric_names) > 1:
            raise FormulaError(
                f"term {term!s} contains a numeric-by-numeric interaction; at most one numeric "
                "factor is allowed"
            )
        if len(categorical_names) > 3:
            raise FormulaError(
                f"term {term!s} has categorical order {len(categorical_names)}; maximum is three"
            )
        if not categorical_names and not numeric_names:
            raise FormulaError(f"term {term!s} contains no supported predictor")
        terms.append(
            ParsedTerm(
                factors=tuple(factor_names),
                categorical=tuple(categorical_names),
                numeric=numeric_names[0] if numeric_names else None,
                position=position,
            )
        )
    if not terms:
        raise FormulaError("formula produces no terms")
    return terms, factors


def _compile_schema(
    *,
    formula: str,
    groups: Mapping[str, Sequence[Any]],
    components: Mapping[str, Sequence[Any]],
    group_key: str,
    component_key: str,
    outcome: str,
    exposure: str,
    weight: str | None,
    offset: str | None,
    standardize: bool,
    predictor_clip: float,
    reference_levels: Mapping[str, Any] | None,
) -> FormulaSchema:
    terms, factor_kinds = _parse_formula(formula, groups, components)
    requested_references = dict(reference_levels or {})
    unknown_references = set(requested_references).difference(factor_kinds)
    if unknown_references:
        raise FormulaError(
            "reference_levels contains predictors absent from the formula: "
            + ", ".join(sorted(unknown_references))
        )
    encodings: list[FactorEncoding] = []
    encoding_map: dict[str, FactorEncoding] = {}
    for name, (source, categorical) in factor_kinds.items():
        values = groups[name] if source == "groups" else components[name]
        if categorical:
            unique: dict[str, Level] = {}
            for row, value in enumerate(values):
                tagged = _tagged_scalar(value, label=f"{source}.{name} row {row}")
                token = _canonical_json(tagged)
                unique[token] = Level(token=token, value=tagged, label=_display_tagged(tagged))
            levels = tuple(unique[token] for token in sorted(unique))
            if not levels:
                raise DataValidationError(f"{source}.{name} has no category levels")
            if name in requested_references:
                reference = _token(
                    requested_references[name],
                    label=f"reference level for {name}",
                )
                if reference not in unique:
                    raise FormulaError(
                        f"reference level {requested_references[name]!r} is absent from {name!r}"
                    )
            else:
                reference = levels[0].token
            encoding = FactorEncoding(
                name=name,
                source=source,
                categorical=True,
                explicit_categorical=any(name in term.categorical for term in terms),
                mean=None,
                scale=None,
                levels=levels,
                reference=reference,
            )
        else:
            numeric = _numeric_column(values, label=f"{source}.{name}")
            try:
                mean = math.fsum(numeric) / len(numeric)
                variance = math.fsum((value - mean) ** 2 for value in numeric) / len(numeric)
            except OverflowError as error:
                raise DataValidationError(
                    f"{source}.{name} cannot be standardized in finite f64 arithmetic"
                ) from error
            scale = math.sqrt(variance)
            if not math.isfinite(scale) or scale <= 0.0:
                raise DataValidationError(f"{source}.{name} has zero variance")
            encoding = FactorEncoding(
                name=name,
                source=source,
                categorical=False,
                explicit_categorical=False,
                mean=mean,
                scale=scale,
                levels=(),
                reference=None,
            )
        encodings.append(encoding)
        encoding_map[name] = encoding

    provisional: list[FeatureEncoding] = []
    for term in terms:
        if term.factors == ("1",):
            provisional.append(
                FeatureEncoding(
                    name="Intercept",
                    order=-1,
                    categorical=(),
                    level_tokens=(),
                    numeric=None,
                    position=term.position,
                    parents=(),
                )
            )
            continue
        nonreference_levels = [
            tuple(
                level
                for level in encoding_map[name].levels
                if level.token != encoding_map[name].reference
            )
            for name in term.categorical
        ]
        combinations: Sequence[tuple[Level, ...]]
        if nonreference_levels:
            combinations = list(itertools.product(*nonreference_levels))
        else:
            combinations = [()]
        for combination in combinations:
            factor_labels: dict[str, str] = {
                name: f"C({name})[T.{level.label}]"
                for name, level in zip(term.categorical, combination, strict=True)
            }
            rendered = [factor_labels.get(name, name) for name in term.factors]
            provisional.append(
                FeatureEncoding(
                    name=":".join(rendered),
                    order=len(term.categorical) if term.categorical else 0,
                    categorical=term.categorical,
                    level_tokens=tuple(level.token for level in combination),
                    numeric=term.numeric,
                    position=term.position,
                    parents=(),
                )
            )

    # Stable topological ordering gives strong-heredity parents lower indices while
    # preserving Formulaic order within an encoding block.
    provisional.sort(
        key=lambda feature: (
            feature.order,
            1 if feature.numeric is not None and feature.categorical else 0,
            feature.position,
            feature.name,
        )
    )
    if not provisional:
        raise FormulaError("formula produces no estimable columns after treatment coding")
    if len({feature.name for feature in provisional}) != len(provisional):
        raise FormulaError("formula produces duplicate encoded feature names")

    lookup: dict[tuple[frozenset[tuple[str, str]], str | None], str] = {}
    for feature in provisional:
        lookup[
            (
                frozenset(zip(feature.categorical, feature.level_tokens, strict=True)),
                feature.numeric,
            )
        ] = feature.name
    completed: list[FeatureEncoding] = []
    preceding: set[str] = set()
    for feature in provisional:
        parent_names: list[str] = []
        categorical_pairs = list(zip(feature.categorical, feature.level_tokens, strict=True))
        if feature.numeric is not None and feature.categorical:
            parent = lookup.get((frozenset(categorical_pairs), None))
            if parent in preceding:
                parent_names.append(parent)
        for index in range(len(categorical_pairs)):
            reduced = categorical_pairs[:index] + categorical_pairs[index + 1 :]
            if not reduced and feature.numeric is None:
                continue
            parent = lookup.get((frozenset(reduced), feature.numeric))
            if parent in preceding:
                parent_names.append(parent)
        completed_feature = FeatureEncoding(
            name=feature.name,
            order=feature.order,
            categorical=feature.categorical,
            level_tokens=feature.level_tokens,
            numeric=feature.numeric,
            position=feature.position,
            parents=tuple(dict.fromkeys(parent_names)),
        )
        completed.append(completed_feature)
        preceding.add(feature.name)

    return FormulaSchema(
        formula=formula,
        group_key=group_key,
        component_key=component_key,
        outcome=outcome,
        exposure=exposure,
        weight=weight,
        offset=offset,
        standardize=standardize,
        predictor_clip=predictor_clip,
        factors=tuple(encodings),
        features=tuple(completed),
    )


def _transform_factor(
    encoding: FactorEncoding,
    values: Sequence[Any],
    *,
    standardize: bool,
) -> list[float] | list[str]:
    if encoding.categorical:
        known = {level.token for level in encoding.levels}
        output: list[str] = []
        for row, value in enumerate(values):
            token = _token(value, label=f"{encoding.source}.{encoding.name} row {row}")
            if token not in known:
                raise UnknownCategoryError(
                    f"{encoding.source}.{encoding.name} row {row} has unknown category {value!r}"
                )
            output.append(token)
        return output
    numeric = _numeric_column(values, label=f"{encoding.source}.{encoding.name}")
    if not standardize:
        return numeric
    assert encoding.mean is not None and encoding.scale is not None
    return [(value - encoding.mean) / encoding.scale for value in numeric]


def _pack_f64(values: Sequence[float]) -> bytes:
    return np.asarray(values, dtype="<f8").tobytes(order="C")


def _pack_u64(values: Sequence[int]) -> bytes:
    return np.asarray(values, dtype="<u8").tobytes(order="C")


def _pack_i8(values: Sequence[int]) -> bytes:
    return np.asarray(values, dtype="i1").tobytes(order="C")


@dataclass(frozen=True)
class _PreparedFrames:
    native: _core.PreparedData
    group_keys: tuple[Any, ...]
    membership_keys: tuple[tuple[Any, Any], ...]
    dimensions: dict[str, int]


def _prepare_frames(
    *,
    groups_frame: Any,
    components_frame: Any,
    memberships_frame: Any,
    schema: FormulaSchema,
    require_outcome: bool,
) -> _PreparedFrames:
    groups = _frame_columns(groups_frame, name="groups")
    components = _frame_columns(components_frame, name="components")
    memberships = _frame_columns(memberships_frame, name="memberships")
    expected_membership_columns = {
        schema.group_key,
        schema.component_key,
        schema.exposure,
    }
    unexpected_membership_columns = set(memberships).difference(expected_membership_columns)
    if unexpected_membership_columns:
        raise DataValidationError(
            "memberships may contain only group key, component key, and exposure; "
            "unexpected columns: " + ", ".join(sorted(unexpected_membership_columns))
        )
    for frame_name, columns, required in [
        ("groups", groups, [schema.group_key]),
        ("components", components, [schema.component_key]),
        (
            "memberships",
            memberships,
            [schema.group_key, schema.component_key, schema.exposure],
        ),
    ]:
        missing = [column for column in required if column not in columns]
        if missing:
            raise DataValidationError(
                f"{frame_name} is missing required columns: {', '.join(missing)}"
            )
    if require_outcome and schema.outcome not in groups:
        raise DataValidationError(f"groups is missing outcome column {schema.outcome!r}")
    if schema.weight is not None and require_outcome and schema.weight not in groups:
        raise DataValidationError(f"groups is missing weight column {schema.weight!r}")
    if schema.offset is not None and schema.offset not in groups:
        raise DataValidationError(f"groups is missing offset column {schema.offset!r}")
    for factor in schema.factors:
        columns = groups if factor.source == "groups" else components
        if factor.name not in columns:
            raise DataValidationError(
                f"{factor.source} is missing formula predictor {factor.name!r}"
            )

    group_tokens, group_index = _unique_key_index(
        groups[schema.group_key], label=f"groups.{schema.group_key}"
    )
    component_tokens, component_index = _unique_key_index(
        components[schema.component_key], label=f"components.{schema.component_key}"
    )
    exposure_values = _numeric_column(
        memberships[schema.exposure], label=f"memberships.{schema.exposure}"
    )
    for row, exposure in enumerate(exposure_values):
        if exposure < 0.0:
            raise DataValidationError(f"memberships.{schema.exposure} row {row} is negative")

    combined: dict[tuple[int, int], tuple[float, int]] = {}
    for row, exposure in enumerate(exposure_values):
        group_token = _token(
            memberships[schema.group_key][row],
            label=f"memberships.{schema.group_key} row {row}",
        )
        component_token = _token(
            memberships[schema.component_key][row],
            label=f"memberships.{schema.component_key} row {row}",
        )
        if group_token not in group_index:
            raise DataValidationError(
                f"memberships.{schema.group_key} row {row} violates the group foreign key"
            )
        if component_token not in component_index:
            raise DataValidationError(
                f"memberships.{schema.component_key} row {row} violates the component foreign key"
            )
        pair = (group_index[group_token], component_index[component_token])
        if pair in combined:
            previous, position = combined[pair]
            total = previous + exposure
            if not math.isfinite(total):
                raise DataValidationError(
                    f"duplicate memberships for row {row} have nonfinite total exposure"
                )
            combined[pair] = (total, position)
        else:
            combined[pair] = (exposure, row)
    normalized = sorted(
        (
            (group, component, exposure, position)
            for (group, component), (exposure, position) in combined.items()
        ),
        key=lambda item: (item[0], item[3]),
    )
    if not normalized:
        raise DataValidationError("memberships has no rows after normalization")
    component_indices = [component for _, component, _, _ in normalized]
    exposures = [exposure for _, _, exposure, _ in normalized]
    group_offsets = [0]
    cursor = 0
    for group in range(len(group_tokens)):
        while cursor < len(normalized) and normalized[cursor][0] == group:
            cursor += 1
        group_offsets.append(cursor)
        try:
            total_exposure = math.fsum(exposures[group_offsets[group] : cursor])
        except OverflowError as error:
            raise DataValidationError(
                f"group key {groups[schema.group_key][group]!r} has nonfinite total exposure"
            ) from error
        if not math.isfinite(total_exposure) or total_exposure <= 0.0:
            raise DataValidationError(
                f"group key {groups[schema.group_key][group]!r} has no positive exposure"
            )

    if require_outcome:
        outcomes = _numeric_column(groups[schema.outcome], label=f"groups.{schema.outcome}")
        for row, outcome in enumerate(outcomes):
            if outcome < 0.0:
                raise DataValidationError(f"groups.{schema.outcome} row {row} is negative")
        if not any(outcome > 0.0 for outcome in outcomes):
            raise DataValidationError("all outcomes are zero")
        weights = (
            [1.0] * len(group_tokens)
            if schema.weight is None
            else _numeric_column(groups[schema.weight], label=f"groups.{schema.weight}")
        )
        for row, weight in enumerate(weights):
            if weight < 0.0:
                raise DataValidationError(f"groups.{schema.weight} row {row} is negative")
        if not any(weight > 0.0 for weight in weights):
            raise DataValidationError("weights contain no positive value")
        try:
            weight_sum = math.fsum(weights)
        except OverflowError as error:
            raise DataValidationError("weights have a nonfinite total") from error
        if not math.isfinite(weight_sum):
            raise DataValidationError("weights have a nonfinite total")
    else:
        outcomes = [1.0] * len(group_tokens)
        weights = [1.0] * len(group_tokens)
    offsets = (
        [0.0] * len(group_tokens)
        if schema.offset is None
        else _numeric_column(groups[schema.offset], label=f"groups.{schema.offset}")
    )

    transformed: dict[str, list[float] | list[str]] = {}
    for factor in schema.factors:
        columns = groups if factor.source == "groups" else components
        transformed[factor.name] = _transform_factor(
            factor,
            columns[factor.name],
            standardize=schema.standardize,
        )
    factor_map = schema.factor_map
    row_offsets = [0]
    feature_indices: list[int] = []
    feature_values: list[float] = []
    signature_ids: dict[tuple[int, ...], int] = {}
    membership_signatures: list[int] = []
    categorical_features = {
        index for index, feature in enumerate(schema.features) if feature.categorical
    }
    for group, component, _, _ in normalized:
        active_categorical: list[int] = []
        for index, feature in enumerate(schema.features):
            value = 1.0
            active = True
            for factor_name, expected in zip(
                feature.categorical, feature.level_tokens, strict=True
            ):
                encoding = factor_map[factor_name]
                source_row = group if encoding.source == "groups" else component
                actual = transformed[factor_name][source_row]
                if actual != expected:
                    active = False
                    break
            if not active:
                continue
            if feature.numeric is not None:
                encoding = factor_map[feature.numeric]
                source_row = group if encoding.source == "groups" else component
                value *= float(transformed[feature.numeric][source_row])
            if value != 0.0:
                feature_indices.append(index)
                feature_values.append(value)
                if index in categorical_features:
                    active_categorical.append(index)
        row_offsets.append(len(feature_indices))
        signature = tuple(active_categorical)
        membership_signatures.append(signature_ids.setdefault(signature, len(signature_ids)))

    group_signature_pairs = {
        (group, signature)
        for (group, _, _, _), signature in zip(normalized, membership_signatures, strict=True)
    }
    component_signature_pairs = {
        (component, signature)
        for (_, component, _, _), signature in zip(normalized, membership_signatures, strict=True)
    }
    feature_lookup = {feature.name: index for index, feature in enumerate(schema.features)}
    parent_offsets = [0]
    parents: list[int] = []
    for index, feature in enumerate(schema.features):
        for parent_name in feature.parents:
            parent = feature_lookup[parent_name]
            if parent >= index:
                raise FormulaError("internal heredity ordering is invalid")
            parents.append(parent)
        parent_offsets.append(len(parents))

    native = _core.PreparedData(
        len(group_tokens),
        len(component_tokens),
        len(signature_ids),
        len(group_signature_pairs),
        len(component_signature_pairs),
        _pack_u64(group_offsets),
        _pack_u64(component_indices),
        _pack_f64(exposures),
        _pack_f64(outcomes),
        _pack_f64(weights),
        _pack_f64(offsets),
        _pack_u64(row_offsets),
        _pack_u64(feature_indices),
        _pack_f64(feature_values),
        _pack_i8(schema.feature_orders),
        _pack_u64(parent_offsets),
        _pack_u64(parents),
        schema.predictor_clip,
    )
    dimensions = json.loads(native.dimensions_json)
    membership_keys = tuple(
        (
            groups[schema.group_key][group],
            components[schema.component_key][component],
        )
        for group, component, _, _ in normalized
    )
    return _PreparedFrames(
        native=native,
        group_keys=tuple(groups[schema.group_key]),
        membership_keys=membership_keys,
        dimensions=dimensions,
    )


class FactorizedDataset:
    """Validated normalized group/component/membership data and compiled formula schema."""

    def __init__(
        self,
        *,
        native: _core.PreparedData,
        schema: FormulaSchema,
        group_keys: tuple[Any, ...],
        membership_keys: tuple[tuple[Any, Any], ...],
        dimensions: dict[str, int],
        training: bool,
    ) -> None:
        self._native = native
        self.schema = schema
        self.group_keys_ = group_keys
        self.membership_keys_ = membership_keys
        self.dimensions = dimensions
        self.is_training_data = training
        self.fingerprint = hashlib.sha256(
            f"{schema.design_hash}:{native.fingerprint}".encode()
        ).hexdigest()

    @classmethod
    def from_frames(
        cls,
        groups: Any,
        components: Any,
        memberships: Any,
        *,
        formula: str,
        group_key: str,
        component_key: str,
        outcome: str,
        exposure: str = "exposure",
        weight: str | None = None,
        offset: str | None = None,
        standardize: bool = True,
        reference_levels: Mapping[str, Any] | None = None,
        predictor_clip: float = 15.0,
    ) -> FactorizedDataset:
        """Validate normalized frames and compile the factorization-safe formula."""
        if group_key == component_key:
            raise DataValidationError("group_key and component_key must be different columns")
        if not math.isfinite(float(predictor_clip)):
            raise DataValidationError("predictor_clip must be finite")
        group_columns = _frame_columns(groups, name="groups")
        component_columns = _frame_columns(components, name="components")
        membership_columns = _frame_columns(memberships, name="memberships")
        schema = _compile_schema(
            formula=formula,
            groups=group_columns,
            components=component_columns,
            group_key=group_key,
            component_key=component_key,
            outcome=outcome,
            exposure=exposure,
            weight=weight,
            offset=offset,
            standardize=standardize,
            predictor_clip=float(predictor_clip),
            reference_levels=reference_levels,
        )
        prepared = _prepare_frames(
            groups_frame=group_columns,
            components_frame=component_columns,
            memberships_frame=membership_columns,
            schema=schema,
            require_outcome=True,
        )
        return cls(
            native=prepared.native,
            schema=schema,
            group_keys=prepared.group_keys,
            membership_keys=prepared.membership_keys,
            dimensions=prepared.dimensions,
            training=True,
        )

    @classmethod
    def from_arrays(
        cls,
        group_keys: Sequence[Any],
        component_keys: Sequence[Any],
        membership_group_keys: Sequence[Any],
        membership_component_keys: Sequence[Any],
        outcomes: Sequence[float],
        exposure: Sequence[float],
        *,
        formula: str = "1",
        group_predictors: Mapping[str, Sequence[Any]] | None = None,
        component_predictors: Mapping[str, Sequence[Any]] | None = None,
        weights: Sequence[float] | None = None,
        offsets: Sequence[float] | None = None,
        standardize: bool = True,
        reference_levels: Mapping[str, Any] | None = None,
        predictor_clip: float = 15.0,
    ) -> FactorizedDataset:
        """Lower-level equivalent accepting column-oriented Python/array sequences."""
        group_predictors = dict(group_predictors or {})
        component_predictors = dict(component_predictors or {})
        reserved = {
            _RESERVED_ARRAY_GROUP,
            _RESERVED_ARRAY_COMPONENT,
            _RESERVED_ARRAY_OUTCOME,
            _RESERVED_ARRAY_EXPOSURE,
            _RESERVED_ARRAY_WEIGHT,
            _RESERVED_ARRAY_OFFSET,
        }
        collision = reserved.intersection(group_predictors) | reserved.intersection(
            component_predictors
        )
        if collision:
            raise DataValidationError(
                "predictor names collide with reserved array API columns: "
                + ", ".join(sorted(collision))
            )
        groups: dict[str, Sequence[Any]] = {
            _RESERVED_ARRAY_GROUP: group_keys,
            _RESERVED_ARRAY_OUTCOME: outcomes,
            **group_predictors,
        }
        components: dict[str, Sequence[Any]] = {
            _RESERVED_ARRAY_COMPONENT: component_keys,
            **component_predictors,
        }
        memberships = {
            _RESERVED_ARRAY_GROUP: membership_group_keys,
            _RESERVED_ARRAY_COMPONENT: membership_component_keys,
            _RESERVED_ARRAY_EXPOSURE: exposure,
        }
        weight_name = None
        if weights is not None:
            groups[_RESERVED_ARRAY_WEIGHT] = weights
            weight_name = _RESERVED_ARRAY_WEIGHT
        offset_name = None
        if offsets is not None:
            groups[_RESERVED_ARRAY_OFFSET] = offsets
            offset_name = _RESERVED_ARRAY_OFFSET
        return cls.from_frames(
            groups,
            components,
            memberships,
            formula=formula,
            group_key=_RESERVED_ARRAY_GROUP,
            component_key=_RESERVED_ARRAY_COMPONENT,
            outcome=_RESERVED_ARRAY_OUTCOME,
            exposure=_RESERVED_ARRAY_EXPOSURE,
            weight=weight_name,
            offset=offset_name,
            standardize=standardize,
            reference_levels=reference_levels,
            predictor_clip=predictor_clip,
        )

    @classmethod
    def _from_schema(
        cls,
        groups: Any,
        components: Any,
        memberships: Any,
        schema: FormulaSchema,
    ) -> FactorizedDataset:
        prepared = _prepare_frames(
            groups_frame=groups,
            components_frame=components,
            memberships_frame=memberships,
            schema=schema,
            require_outcome=False,
        )
        return cls(
            native=prepared.native,
            schema=schema,
            group_keys=prepared.group_keys,
            membership_keys=prepared.membership_keys,
            dimensions=prepared.dimensions,
            training=False,
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.schema.feature_names

    @property
    def feature_orders(self) -> tuple[int, ...]:
        return self.schema.feature_orders

    @property
    def present_orders(self) -> tuple[int, ...]:
        return self.schema.present_orders

    @property
    def reference_levels(self) -> dict[str, Any]:
        return self.schema.reference_levels

    def __repr__(self) -> str:
        return (
            "FactorizedDataset("
            f"groups={self.dimensions['groups']}, "
            f"components={self.dimensions['components']}, "
            f"memberships={self.dimensions['memberships']}, "
            f"features={self.dimensions['features']})"
        )


__all__ = ["FactorizedDataset", "FormulaSchema"]
