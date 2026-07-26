//! Wooldridge-style extended TWFE design, estimation, ATT contrasts, and diagnostics.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::admm::{AdmmConfig, SolverMethod};
use crate::family::{Family, FamilyKind};
use crate::glm::{
    ElasticNetPenalty, GlmData, GlmFistaConfig, GlmFit, GlmModel, SparseDesign, solve_glm,
    solve_glm_fista,
};
use crate::inference::{
    ClusterVcov, DeltaMethodResult, VcovConfig, WaldResult, cluster_robust_vcov, delta_method,
    wald_test,
};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SamplingScheme {
    #[default]
    Panel,
    RepeatedCrossSection,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TreatmentMode {
    #[default]
    Binary,
    Categorical,
    Continuous,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AttScale {
    #[default]
    Difference,
    Ratio,
    PercentChange,
    LogRatio,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PanelInput {
    pub y: Vec<f64>,
    pub unit_ids: Vec<u64>,
    pub time: Vec<i64>,
    /// First treatment period; `None` denotes never treated.
    pub cohort_start: Vec<Option<i64>>,
    /// Inclusive final treatment period. `None` means treatment continues through the sample.
    #[serde(default)]
    pub cohort_end: Option<Vec<Option<i64>>>,
    /// Observed treatment intensity. If omitted, active treatment has value one.
    #[serde(default)]
    pub treatment_values: Option<Vec<f64>>,
    /// Row-major time-constant or time-varying covariates.
    #[serde(default)]
    pub covariates: Vec<f64>,
    #[serde(default)]
    pub covariate_columns: usize,
    #[serde(default)]
    pub covariate_names: Vec<String>,
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    #[serde(default)]
    pub frequency_weights: Option<Vec<f64>>,
    #[serde(default)]
    pub offsets: Option<Vec<f64>>,
    #[serde(default)]
    pub trials: Option<Vec<f64>>,
    #[serde(default)]
    pub cluster_ids: Option<Vec<u64>>,
}

impl PanelInput {
    pub fn nrows(&self) -> usize {
        self.y.len()
    }

    pub fn validate(&self, sampling: SamplingScheme) -> Result<()> {
        let n = self.nrows();
        ensure!(n > 0, "panel input has no observations");
        ensure!(
            self.unit_ids.len() == n && self.time.len() == n && self.cohort_start.len() == n,
            "panel identifier length mismatch"
        );
        ensure!(
            self.covariates.len() == n * self.covariate_columns,
            "covariate shape mismatch"
        );
        ensure!(
            self.covariate_names.is_empty() || self.covariate_names.len() == self.covariate_columns,
            "covariate-name length mismatch"
        );
        ensure!(
            self.covariates.iter().all(|value| value.is_finite()),
            "covariates contain a non-finite value"
        );
        if let Some(end) = &self.cohort_end {
            ensure!(end.len() == n, "cohort-end length mismatch");
            for row in 0..n {
                if let (Some(start), Some(end)) = (self.cohort_start[row], end[row]) {
                    ensure!(end >= start, "treatment exit precedes entry at row {row}");
                }
            }
        }
        for values in [
            self.treatment_values.as_ref(),
            self.weights.as_ref(),
            self.frequency_weights.as_ref(),
            self.offsets.as_ref(),
            self.trials.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(values.len() == n, "panel array length mismatch");
            ensure!(
                values.iter().all(|value| value.is_finite()),
                "non-finite panel value"
            );
        }
        if let Some(ids) = &self.cluster_ids {
            ensure!(ids.len() == n, "cluster ID length mismatch");
        }
        if sampling == SamplingScheme::Panel {
            let mut unit_state = BTreeMap::<u64, (Option<i64>, Option<i64>)>::new();
            for row in 0..n {
                let end = self.cohort_end.as_ref().and_then(|values| values[row]);
                let state = (self.cohort_start[row], end);
                if let Some(previous) = unit_state.insert(self.unit_ids[row], state) {
                    ensure!(
                        previous == state,
                        "treatment cohort changes within panel unit {}",
                        self.unit_ids[row]
                    );
                }
            }
        }
        Ok(())
    }

    fn end(&self, row: usize) -> Option<i64> {
        self.cohort_end.as_ref().and_then(|values| values[row])
    }

    fn weight(&self, row: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |values| values[row])
            * self
                .frequency_weights
                .as_ref()
                .map_or(1.0, |values| values[row])
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MundlakConfig {
    pub unit_means: bool,
    pub period_means: bool,
    pub weighted_means: bool,
    /// Empty means every input covariate.
    pub columns: Vec<usize>,
    pub unit_suffix: String,
    pub period_suffix: String,
}

impl Default for MundlakConfig {
    fn default() -> Self {
        Self {
            unit_means: true,
            period_means: true,
            weighted_means: false,
            columns: Vec::new(),
            unit_suffix: "__unit_mean".to_owned(),
            period_suffix: "__period_mean".to_owned(),
        }
    }
}

/// Append active-wave unit means and cross-sectional period means (TWMR controls).
pub fn append_mundlak(input: &PanelInput, config: &MundlakConfig) -> Result<PanelInput> {
    input.validate(SamplingScheme::RepeatedCrossSection)?;
    let columns = if config.columns.is_empty() {
        (0..input.covariate_columns).collect::<Vec<_>>()
    } else {
        config.columns.clone()
    };
    ensure!(
        columns
            .iter()
            .all(|&column| column < input.covariate_columns),
        "Mundlak column is out of bounds"
    );
    let names = if input.covariate_names.is_empty() {
        (0..input.covariate_columns)
            .map(|column| format!("x{column}"))
            .collect::<Vec<_>>()
    } else {
        input.covariate_names.clone()
    };
    let mut unit_sums = BTreeMap::<u64, (Vec<f64>, f64)>::new();
    let mut period_sums = BTreeMap::<i64, (Vec<f64>, f64)>::new();
    for row in 0..input.nrows() {
        let weight = if config.weighted_means {
            input.weight(row)
        } else {
            1.0
        };
        if config.unit_means {
            let entry = unit_sums
                .entry(input.unit_ids[row])
                .or_insert_with(|| (vec![0.0; columns.len()], 0.0));
            for (position, &column) in columns.iter().enumerate() {
                entry.0[position] +=
                    weight * input.covariates[row * input.covariate_columns + column];
            }
            entry.1 += weight;
        }
        if config.period_means {
            let entry = period_sums
                .entry(input.time[row])
                .or_insert_with(|| (vec![0.0; columns.len()], 0.0));
            for (position, &column) in columns.iter().enumerate() {
                entry.0[position] +=
                    weight * input.covariates[row * input.covariate_columns + column];
            }
            entry.1 += weight;
        }
    }
    ensure!(
        unit_sums.values().all(|(_, weight)| *weight > 0.0)
            && period_sums.values().all(|(_, weight)| *weight > 0.0),
        "a Mundlak group has zero total weight"
    );
    let added_blocks = usize::from(config.unit_means) + usize::from(config.period_means);
    let output_columns = input.covariate_columns + added_blocks * columns.len();
    let mut covariates = Vec::with_capacity(input.nrows() * output_columns);
    for row in 0..input.nrows() {
        covariates.extend_from_slice(
            &input.covariates[row * input.covariate_columns..(row + 1) * input.covariate_columns],
        );
        if config.unit_means {
            let (sums, weight) = &unit_sums[&input.unit_ids[row]];
            covariates.extend(sums.iter().map(|sum| sum / weight));
        }
        if config.period_means {
            let (sums, weight) = &period_sums[&input.time[row]];
            covariates.extend(sums.iter().map(|sum| sum / weight));
        }
    }
    let mut output_names = names.clone();
    if config.unit_means {
        output_names.extend(
            columns
                .iter()
                .map(|&column| format!("{}{}", names[column], config.unit_suffix)),
        );
    }
    if config.period_means {
        output_names.extend(
            columns
                .iter()
                .map(|&column| format!("{}{}", names[column], config.period_suffix)),
        );
    }
    let mut output = input.clone();
    output.covariates = covariates;
    output.covariate_columns = output_columns;
    output.covariate_names = output_names;
    Ok(output)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EventStudyConfig {
    pub include_pre_treatment_leads: bool,
    pub minimum_relative_period: Option<i64>,
    pub maximum_relative_period: Option<i64>,
    pub bin_endpoints: bool,
    pub cohort_trend_degree: usize,
}

impl Default for EventStudyConfig {
    fn default() -> Self {
        Self {
            include_pre_treatment_leads: true,
            minimum_relative_period: None,
            maximum_relative_period: None,
            bin_endpoints: false,
            cohort_trend_degree: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EtwfeConfig {
    pub sampling_scheme: SamplingScheme,
    pub treatment_mode: TreatmentMode,
    pub interact_covariates_by_cohort: bool,
    pub interact_covariates_by_period: bool,
    pub interact_covariates_with_treatment: bool,
    pub center_treatment_covariates: bool,
    pub event_study: EventStudyConfig,
    pub mundlak: Option<MundlakConfig>,
    pub att_scale: AttScale,
}

impl Default for EtwfeConfig {
    fn default() -> Self {
        Self {
            sampling_scheme: SamplingScheme::Panel,
            treatment_mode: TreatmentMode::Binary,
            interact_covariates_by_cohort: true,
            interact_covariates_by_period: true,
            interact_covariates_with_treatment: true,
            center_treatment_covariates: true,
            event_study: EventStudyConfig::default(),
            mundlak: None,
            att_scale: AttScale::Difference,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct CohortKey {
    pub start: i64,
    pub end: Option<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TreatmentCell {
    pub cohort: CohortKey,
    pub period: i64,
    pub relative_period: i64,
    pub level: Option<f64>,
    pub is_pre_treatment: bool,
    pub main_column: usize,
    pub interaction_columns: Vec<usize>,
    pub rows: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EtwfeDesign {
    pub data: GlmData,
    pub cells: Vec<TreatmentCell>,
    pub periods: Vec<i64>,
    pub reference_period: i64,
    pub reference_cohort: Option<CohortKey>,
    pub all_units_eventually_treated: bool,
    pub control_columns: usize,
}

fn bounded_relative(relative: i64, config: &EventStudyConfig) -> Option<i64> {
    if let Some(minimum) = config.minimum_relative_period
        && relative < minimum
    {
        return config.bin_endpoints.then_some(minimum);
    }
    if let Some(maximum) = config.maximum_relative_period
        && relative > maximum
    {
        return config.bin_endpoints.then_some(maximum);
    }
    Some(relative)
}

#[derive(Clone, Debug)]
struct ColumnBuilder {
    names: Vec<String>,
    rows: Vec<BTreeMap<usize, f64>>,
}

impl ColumnBuilder {
    fn new(nrows: usize) -> Self {
        Self {
            names: Vec::new(),
            rows: vec![BTreeMap::new(); nrows],
        }
    }

    fn add_column(&mut self, name: String, values: impl Iterator<Item = (usize, f64)>) -> usize {
        let column = self.names.len();
        self.names.push(name);
        for (row, value) in values {
            if value != 0.0 {
                self.rows[row].insert(column, value);
            }
        }
        column
    }

    fn finish(self) -> Result<SparseDesign> {
        let nrows = self.rows.len();
        let ncols = self.names.len();
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut column_indices = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in self.rows {
            for (column, value) in row {
                column_indices.push(column);
                values.push(value);
            }
            row_ptr.push(column_indices.len());
        }
        SparseDesign::new(nrows, ncols, row_ptr, column_indices, values, self.names)
    }
}

pub fn build_etwfe_design(input: &PanelInput, config: &EtwfeConfig) -> Result<EtwfeDesign> {
    let owned;
    let input = if let Some(mundlak) = &config.mundlak {
        owned = append_mundlak(input, mundlak)?;
        &owned
    } else {
        input
    };
    input.validate(config.sampling_scheme)?;
    let n = input.nrows();
    if let Some(values) = &input.treatment_values {
        for (row, &treatment_value) in values.iter().enumerate() {
            let active = input.cohort_start[row].is_some_and(|start| {
                input.time[row] >= start && input.end(row).is_none_or(|end| input.time[row] <= end)
            });
            match config.treatment_mode {
                TreatmentMode::Binary => ensure!(
                    (treatment_value - f64::from(active)).abs() <= 1e-12,
                    "binary treatment disagrees with cohort entry/exit at row {row}"
                ),
                TreatmentMode::Categorical => ensure!(
                    (active && treatment_value > 0.0) || (!active && treatment_value == 0.0),
                    "categorical treatment must be positive exactly while active at row {row}"
                ),
                TreatmentMode::Continuous => ensure!(
                    active || treatment_value == 0.0,
                    "continuous treatment must be zero while inactive at row {row}"
                ),
            }
        }
    }
    let periods = input
        .time
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    ensure!(periods.len() >= 2, "ETWFE requires at least two periods");
    let reference_period = periods[0];
    let cohorts = (0..n)
        .filter_map(|row| {
            input.cohort_start[row].map(|start| CohortKey {
                start,
                end: input.end(row),
            })
        })
        .collect::<BTreeSet<_>>();
    ensure!(
        !cohorts.is_empty(),
        "ETWFE requires an eventually treated cohort"
    );
    ensure!(
        cohorts.iter().all(|cohort| cohort.start > reference_period),
        "each treated cohort needs an observed pre-treatment reference period"
    );
    let has_never = input.cohort_start.iter().any(Option::is_none);
    let all_units_eventually_treated = !has_never;
    let reference_cohort = all_units_eventually_treated.then(|| {
        *cohorts
            .iter()
            .max_by_key(|cohort| cohort.start)
            .expect("nonempty cohorts")
    });
    let covariate_names = if input.covariate_names.is_empty() {
        (0..input.covariate_columns)
            .map(|column| format!("x{column}"))
            .collect::<Vec<_>>()
    } else {
        input.covariate_names.clone()
    };
    let row_cohorts = (0..n)
        .map(|row| {
            input.cohort_start[row].map(|start| CohortKey {
                start,
                end: input.end(row),
            })
        })
        .collect::<Vec<_>>();
    let mut builder = ColumnBuilder::new(n);
    builder.add_column("intercept".to_owned(), (0..n).map(|row| (row, 1.0)));
    for cohort in &cohorts {
        if Some(*cohort) == reference_cohort {
            continue;
        }
        builder.add_column(
            format!(
                "cohort[{},{}]",
                cohort.start,
                cohort
                    .end
                    .map_or_else(|| "inf".to_owned(), |v| v.to_string())
            ),
            (0..n).filter_map(|row| (row_cohorts[row] == Some(*cohort)).then_some((row, 1.0))),
        );
    }
    for &period in periods.iter().skip(1) {
        builder.add_column(
            format!("period[{period}]"),
            (0..n).filter_map(|row| (input.time[row] == period).then_some((row, 1.0))),
        );
    }
    for (column, name) in covariate_names.iter().enumerate() {
        builder.add_column(
            name.clone(),
            (0..n).map(|row| {
                (
                    row,
                    input.covariates[row * input.covariate_columns + column],
                )
            }),
        );
    }
    if config.interact_covariates_by_cohort {
        for cohort in &cohorts {
            if Some(*cohort) == reference_cohort {
                continue;
            }
            for (column, name) in covariate_names.iter().enumerate() {
                builder.add_column(
                    format!("cohort[{}]*{name}", cohort.start),
                    (0..n).filter_map(|row| {
                        (row_cohorts[row] == Some(*cohort)).then_some((
                            row,
                            input.covariates[row * input.covariate_columns + column],
                        ))
                    }),
                );
            }
        }
    }
    if config.interact_covariates_by_period {
        for &period in periods.iter().skip(1) {
            for (column, name) in covariate_names.iter().enumerate() {
                builder.add_column(
                    format!("period[{period}]*{name}"),
                    (0..n).filter_map(|row| {
                        (input.time[row] == period).then_some((
                            row,
                            input.covariates[row * input.covariate_columns + column],
                        ))
                    }),
                );
            }
        }
    }
    for degree in 1..=config.event_study.cohort_trend_degree {
        for cohort in &cohorts {
            if Some(*cohort) == reference_cohort {
                continue;
            }
            builder.add_column(
                format!("cohort[{}]*time^{degree}", cohort.start),
                (0..n).filter_map(|row| {
                    (row_cohorts[row] == Some(*cohort)).then_some((
                        row,
                        (input.time[row] - reference_period).pow(degree as u32) as f64,
                    ))
                }),
            );
        }
    }
    let control_columns = builder.names.len();

    let mut cells = Vec::new();
    for cohort in cohorts {
        if Some(cohort) == reference_cohort {
            continue;
        }
        let cohort_rows = (0..n)
            .filter(|&row| row_cohorts[row] == Some(cohort))
            .collect::<Vec<_>>();
        let mut means = vec![0.0; input.covariate_columns];
        let mean_weight = cohort_rows
            .iter()
            .map(|&row| input.weight(row))
            .sum::<f64>();
        if mean_weight > 0.0 {
            for &row in &cohort_rows {
                for (column, mean) in means.iter_mut().enumerate() {
                    *mean += input.weight(row)
                        * input.covariates[row * input.covariate_columns + column]
                        / mean_weight;
                }
            }
        }
        for &period in &periods {
            let raw_relative = period - cohort.start;
            let Some(relative) = bounded_relative(raw_relative, &config.event_study) else {
                continue;
            };
            let is_pre = period < cohort.start;
            if is_pre
                && (!config.event_study.include_pre_treatment_leads || period == reference_period)
            {
                continue;
            }
            if !is_pre && cohort.end.is_some_and(|end| period > end) {
                continue;
            }
            let period_rows = cohort_rows
                .iter()
                .copied()
                .filter(|&row| input.time[row] == period)
                .collect::<Vec<_>>();
            if period_rows.is_empty() {
                continue;
            }
            let levels = if is_pre || config.treatment_mode != TreatmentMode::Categorical {
                vec![None]
            } else {
                let values = period_rows
                    .iter()
                    .map(|&row| {
                        input
                            .treatment_values
                            .as_ref()
                            .map_or(1.0, |values| values[row])
                    })
                    .filter(|value| *value != 0.0)
                    .map(f64::to_bits)
                    .collect::<BTreeSet<_>>();
                values
                    .into_iter()
                    .map(|bits| Some(f64::from_bits(bits)))
                    .collect()
            };
            for level in levels {
                let rows = period_rows
                    .iter()
                    .copied()
                    .filter(|&row| {
                        level.is_none_or(|level| {
                            input
                                .treatment_values
                                .as_ref()
                                .map_or(1.0, |values| values[row])
                                == level
                        })
                    })
                    .collect::<Vec<_>>();
                if rows.is_empty() {
                    continue;
                }
                let value_at = |row: usize| {
                    if is_pre || config.treatment_mode != TreatmentMode::Continuous {
                        1.0
                    } else {
                        input
                            .treatment_values
                            .as_ref()
                            .map_or(1.0, |values| values[row])
                    }
                };
                let cell_tag = format!(
                    "g{}_t{}_e{}{}",
                    cohort.start,
                    period,
                    relative,
                    level.map_or_else(String::new, |level| format!("_a{level}"))
                );
                let main_column = builder.add_column(
                    if is_pre {
                        format!("lead[{cell_tag}]")
                    } else {
                        format!("treat[{cell_tag}]")
                    },
                    rows.iter().copied().map(|row| (row, value_at(row))),
                );
                let mut interaction_columns = Vec::new();
                if config.interact_covariates_with_treatment {
                    for (column, name) in covariate_names.iter().enumerate() {
                        interaction_columns.push(builder.add_column(
                            format!("{}*{name}", if is_pre { "lead" } else { "treat" }),
                            rows.iter().copied().map(|row| {
                                let mut value =
                                    input.covariates[row * input.covariate_columns + column];
                                if config.center_treatment_covariates {
                                    value -= means[column];
                                }
                                (row, value_at(row) * value)
                            }),
                        ));
                    }
                }
                cells.push(TreatmentCell {
                    cohort,
                    period,
                    relative_period: relative,
                    level,
                    is_pre_treatment: is_pre,
                    main_column,
                    interaction_columns,
                    rows,
                });
            }
        }
    }
    let design = builder.finish()?;
    let cluster_ids = input
        .cluster_ids
        .clone()
        .or_else(|| Some(input.unit_ids.clone()));
    let data = GlmData {
        design,
        y: input.y.clone(),
        weights: input.weights.clone(),
        frequency_weights: input.frequency_weights.clone(),
        offsets: input.offsets.clone(),
        trials: input.trials.clone(),
        cluster_ids,
    };
    Ok(EtwfeDesign {
        data,
        cells,
        periods,
        reference_period,
        reference_cohort,
        all_units_eventually_treated,
        control_columns,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttEstimate {
    pub cohort: Option<CohortKey>,
    pub period: Option<i64>,
    pub relative_period: Option<i64>,
    pub level: Option<f64>,
    pub scale: AttScale,
    pub estimate: f64,
    pub standard_error: Option<f64>,
    pub confidence_low: Option<f64>,
    pub confidence_high: Option<f64>,
    pub observations: usize,
    pub weight_mass: f64,
    pub jacobian: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImputationResult {
    pub control_fit: GlmFit,
    pub untreated_predictions: Vec<f64>,
    pub atts: Vec<AttEstimate>,
}

/// Fit the untreated observations only and impute cell ATTs. With a canonical
/// LEF link and a fully flexible pooled treatment block, these estimates are
/// numerically identical to the pooled estimates.
pub fn fit_imputation(
    family: FamilyKind,
    design: &EtwfeDesign,
    solver: &GlmFistaConfig,
) -> Result<ImputationResult> {
    let treated_rows = design
        .cells
        .iter()
        .filter(|cell| !cell.is_pre_treatment)
        .flat_map(|cell| cell.rows.iter().copied())
        .collect::<BTreeSet<_>>();
    let control_rows = (0..design.data.design.nrows)
        .filter(|row| !treated_rows.contains(row))
        .collect::<Vec<_>>();
    ensure!(
        !control_rows.is_empty(),
        "imputation has no untreated observations"
    );
    let post_columns = design
        .cells
        .iter()
        .filter(|cell| !cell.is_pre_treatment)
        .flat_map(|cell| {
            std::iter::once(cell.main_column).chain(cell.interaction_columns.iter().copied())
        })
        .collect::<BTreeSet<_>>();
    let control_column_indices = (0..design.data.design.ncols)
        .filter(|column| !post_columns.contains(column))
        .collect::<Vec<_>>();
    let control_design = design.data.design.select_columns(&control_column_indices)?;
    let full_control_data = GlmData {
        design: control_design,
        y: design.data.y.clone(),
        weights: design.data.weights.clone(),
        frequency_weights: design.data.frequency_weights.clone(),
        offsets: design.data.offsets.clone(),
        trials: design.data.trials.clone(),
        cluster_ids: design.data.cluster_ids.clone(),
    };
    let estimation_data = full_control_data.subset_rows(&control_rows)?;
    let penalty = ElasticNetPenalty::zeros(control_column_indices.len());
    let control_fit = solve_glm_fista(family, &estimation_data, &penalty, solver, None)?;
    let untreated_predictions = control_fit.model.predict(&full_control_data)?;
    let mut atts = Vec::new();
    for cell in design.cells.iter().filter(|cell| !cell.is_pre_treatment) {
        let mass = cell
            .rows
            .iter()
            .map(|&row| design.data.weight(row))
            .sum::<f64>();
        if mass <= 0.0 {
            continue;
        }
        let estimate = cell
            .rows
            .iter()
            .map(|&row| {
                design.data.weight(row) / mass * (design.data.y[row] - untreated_predictions[row])
            })
            .sum();
        atts.push(AttEstimate {
            cohort: Some(cell.cohort),
            period: Some(cell.period),
            relative_period: Some(cell.relative_period),
            level: cell.level,
            scale: AttScale::Difference,
            estimate,
            standard_error: None,
            confidence_low: None,
            confidence_high: None,
            observations: cell.rows.len(),
            weight_mass: mass,
            jacobian: Vec::new(),
        });
    }
    Ok(ImputationResult {
        control_fit,
        untreated_predictions,
        atts,
    })
}

pub fn fit_imputation_with_solver(
    family: FamilyKind,
    design: &EtwfeDesign,
    method: SolverMethod,
    fista: &GlmFistaConfig,
    admm: &AdmmConfig,
) -> Result<ImputationResult> {
    let treated_rows = design
        .cells
        .iter()
        .filter(|cell| !cell.is_pre_treatment)
        .flat_map(|cell| cell.rows.iter().copied())
        .collect::<BTreeSet<_>>();
    let control_rows = (0..design.data.design.nrows)
        .filter(|row| !treated_rows.contains(row))
        .collect::<Vec<_>>();
    ensure!(
        !control_rows.is_empty(),
        "imputation has no untreated observations"
    );
    let post_columns = design
        .cells
        .iter()
        .filter(|cell| !cell.is_pre_treatment)
        .flat_map(|cell| {
            std::iter::once(cell.main_column).chain(cell.interaction_columns.iter().copied())
        })
        .collect::<BTreeSet<_>>();
    let control_column_indices = (0..design.data.design.ncols)
        .filter(|column| !post_columns.contains(column))
        .collect::<Vec<_>>();
    let control_design = design.data.design.select_columns(&control_column_indices)?;
    let full_control_data = GlmData {
        design: control_design,
        y: design.data.y.clone(),
        weights: design.data.weights.clone(),
        frequency_weights: design.data.frequency_weights.clone(),
        offsets: design.data.offsets.clone(),
        trials: design.data.trials.clone(),
        cluster_ids: design.data.cluster_ids.clone(),
    };
    let estimation_data = full_control_data.subset_rows(&control_rows)?;
    let penalty = ElasticNetPenalty::zeros(control_column_indices.len());
    let control_fit = solve_glm(
        method,
        family,
        &estimation_data,
        &penalty,
        fista,
        admm,
        None,
    )?;
    let untreated_predictions = control_fit.model.predict(&full_control_data)?;
    let mut atts = Vec::new();
    for cell in design.cells.iter().filter(|cell| !cell.is_pre_treatment) {
        let mass = cell
            .rows
            .iter()
            .map(|&row| design.data.weight(row))
            .sum::<f64>();
        if mass <= 0.0 {
            continue;
        }
        let estimate = cell
            .rows
            .iter()
            .map(|&row| {
                design.data.weight(row) / mass * (design.data.y[row] - untreated_predictions[row])
            })
            .sum();
        atts.push(AttEstimate {
            cohort: Some(cell.cohort),
            period: Some(cell.period),
            relative_period: Some(cell.relative_period),
            level: cell.level,
            scale: AttScale::Difference,
            estimate,
            standard_error: None,
            confidence_low: None,
            confidence_high: None,
            observations: cell.rows.len(),
            weight_mass: mass,
            jacobian: Vec::new(),
        });
    }
    Ok(ImputationResult {
        control_fit,
        untreated_predictions,
        atts,
    })
}

fn scaled_contrast(mu1: f64, mu0: f64, d1: &[f64], d0: &[f64], scale: AttScale) -> (f64, Vec<f64>) {
    match scale {
        AttScale::Difference => (
            mu1 - mu0,
            d1.iter()
                .zip(d0)
                .map(|(left, right)| left - right)
                .collect(),
        ),
        AttScale::Ratio => {
            let denominator = mu0.max(1e-15);
            (
                mu1 / denominator,
                d1.iter()
                    .zip(d0)
                    .map(|(left, right)| left / denominator - mu1 * right / denominator.powi(2))
                    .collect(),
            )
        }
        AttScale::PercentChange => {
            let (value, derivative) = scaled_contrast(mu1, mu0, d1, d0, AttScale::Ratio);
            (
                100.0 * (value - 1.0),
                derivative.into_iter().map(|value| 100.0 * value).collect(),
            )
        }
        AttScale::LogRatio => (
            mu1.max(1e-15).ln() - mu0.max(1e-15).ln(),
            d1.iter()
                .zip(d0)
                .map(|(left, right)| left / mu1.max(1e-15) - right / mu0.max(1e-15))
                .collect(),
        ),
    }
}

pub fn estimate_atts(
    model: &GlmModel,
    design: &EtwfeDesign,
    vcov: Option<&ClusterVcov>,
    scale: AttScale,
) -> Result<Vec<AttEstimate>> {
    design.data.validate(model.family)?;
    ensure!(
        model.coefficients.len() == design.data.design.ncols,
        "coefficient length mismatch"
    );
    let parameters = model.coefficients.len();
    let mut output = Vec::new();
    for cell in design.cells.iter().filter(|cell| !cell.is_pre_treatment) {
        let mut weighted_mu1 = 0.0;
        let mut weighted_mu0 = 0.0;
        let mut derivative1 = vec![0.0; parameters];
        let mut derivative0 = vec![0.0; parameters];
        let weight_mass = cell
            .rows
            .iter()
            .map(|&row| design.data.weight(row))
            .sum::<f64>();
        if weight_mass <= 0.0 {
            continue;
        }
        for &row in &cell.rows {
            let weight = design.data.weight(row) / weight_mass;
            let x1 = design.data.design.dense_row(row);
            let mut x0 = x1.clone();
            x0[cell.main_column] = 0.0;
            for &column in &cell.interaction_columns {
                x0[column] = 0.0;
            }
            let offset = design.data.offset(row);
            let eta1 = x1
                .iter()
                .zip(&model.coefficients)
                .map(|(x, b)| x * b)
                .sum::<f64>()
                + offset;
            let eta0 = x0
                .iter()
                .zip(&model.coefficients)
                .map(|(x, b)| x * b)
                .sum::<f64>()
                + offset;
            let observation1 = model.family.observation(eta1, 0.0, design.data.trial(row));
            let observation0 = model.family.observation(eta0, 0.0, design.data.trial(row));
            weighted_mu1 += weight * observation1.mean;
            weighted_mu0 += weight * observation0.mean;
            for parameter in 0..parameters {
                derivative1[parameter] += weight * observation1.mean_derivative * x1[parameter];
                derivative0[parameter] += weight * observation0.mean_derivative * x0[parameter];
            }
        }
        let (estimate, jacobian) = scaled_contrast(
            weighted_mu1,
            weighted_mu0,
            &derivative1,
            &derivative0,
            scale,
        );
        let DeltaMethodResult { standard_error, .. } = if let Some(vcov) = vcov {
            delta_method(&jacobian, vcov)?
        } else {
            DeltaMethodResult {
                variance: f64::NAN,
                standard_error: f64::NAN,
            }
        };
        let standard_error = standard_error.is_finite().then_some(standard_error);
        output.push(AttEstimate {
            cohort: Some(cell.cohort),
            period: Some(cell.period),
            relative_period: Some(cell.relative_period),
            level: cell.level,
            scale,
            estimate,
            standard_error,
            confidence_low: standard_error.map(|se| estimate - 1.959_963_984_540_054 * se),
            confidence_high: standard_error.map(|se| estimate + 1.959_963_984_540_054 * se),
            observations: cell.rows.len(),
            weight_mass,
            jacobian,
        });
    }
    Ok(output)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AttAggregation {
    Overall,
    Cohort,
    CalendarTime,
    EventTime,
    Static,
}

pub fn aggregate_atts(
    atts: &[AttEstimate],
    aggregation: AttAggregation,
    vcov: Option<&ClusterVcov>,
) -> Result<Vec<AttEstimate>> {
    let mut groups = BTreeMap::<String, Vec<&AttEstimate>>::new();
    for att in atts {
        let key = match aggregation {
            AttAggregation::Overall => "overall".to_owned(),
            AttAggregation::Cohort => format!("cohort:{:?}", att.cohort),
            AttAggregation::CalendarTime => format!("time:{:?}", att.period),
            AttAggregation::EventTime => format!("event:{:?}", att.relative_period),
            AttAggregation::Static => {
                if att.relative_period != Some(0) {
                    continue;
                }
                "static".to_owned()
            }
        };
        groups.entry(key).or_default().push(att);
    }
    let mut output = Vec::new();
    for values in groups.into_values() {
        let mass = values.iter().map(|att| att.weight_mass).sum::<f64>();
        ensure!(mass > 0.0, "ATT aggregation has zero weight");
        let parameters = values[0].jacobian.len();
        let mut estimate = 0.0;
        let mut jacobian = vec![0.0; parameters];
        let mut observations = 0;
        for att in &values {
            let weight = att.weight_mass / mass;
            estimate += weight * att.estimate;
            observations += att.observations;
            for (target, value) in jacobian.iter_mut().zip(&att.jacobian) {
                *target += weight * value;
            }
        }
        let standard_error = vcov
            .map(|vcov| delta_method(&jacobian, vcov))
            .transpose()?
            .map(|result| result.standard_error);
        output.push(AttEstimate {
            cohort: (aggregation == AttAggregation::Cohort)
                .then_some(values[0].cohort)
                .flatten(),
            period: (aggregation == AttAggregation::CalendarTime)
                .then_some(values[0].period)
                .flatten(),
            relative_period: (aggregation == AttAggregation::EventTime)
                .then_some(values[0].relative_period)
                .flatten()
                .or((aggregation == AttAggregation::Static).then_some(0)),
            level: None,
            scale: values[0].scale,
            estimate,
            standard_error,
            confidence_low: standard_error.map(|se| estimate - 1.959_963_984_540_054 * se),
            confidence_high: standard_error.map(|se| estimate + 1.959_963_984_540_054 * se),
            observations,
            weight_mass: mass,
            jacobian,
        });
    }
    Ok(output)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EtwfePenaltyConfig {
    pub l1: f64,
    pub l2: f64,
    pub penalize_treatment: bool,
}

impl Default for EtwfePenaltyConfig {
    fn default() -> Self {
        Self {
            l1: 0.0,
            l2: 0.0,
            penalize_treatment: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EtwfeRequest {
    pub input: PanelInput,
    #[serde(default)]
    pub family: FamilyKind,
    #[serde(default)]
    pub design: EtwfeConfig,
    #[serde(default)]
    pub solver: GlmFistaConfig,
    #[serde(default)]
    pub solver_method: SolverMethod,
    #[serde(default)]
    pub admm: AdmmConfig,
    #[serde(default)]
    pub penalty: EtwfePenaltyConfig,
    #[serde(default)]
    pub vcov: VcovConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EtwfeResult {
    pub fit: GlmFit,
    pub solver_method: SolverMethod,
    pub column_names: Vec<String>,
    pub vcov: ClusterVcov,
    pub atts: Vec<AttEstimate>,
    pub aggregate_overall: Vec<AttEstimate>,
    pub aggregate_by_event_time: Vec<AttEstimate>,
    pub static_effect: Vec<AttEstimate>,
    pub pretrend_wald: Option<WaldResult>,
    pub reference_period: i64,
    pub reference_cohort: Option<CohortKey>,
    pub all_units_eventually_treated: bool,
    pub dimensions: EtwfeDimensions,
    pub timings: EtwfeTimings,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EtwfeDimensions {
    pub observations: usize,
    pub parameters: usize,
    pub sparse_nonzeros: usize,
    pub treatment_cells: usize,
    pub lead_cells: usize,
    pub active_parameters: usize,
    pub clusters: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EtwfeTimings {
    pub design_seconds: f64,
    pub solve_seconds: f64,
    pub inference_seconds: f64,
    pub total_seconds: f64,
}

pub fn fit_etwfe(request: &EtwfeRequest) -> Result<EtwfeResult> {
    ensure!(
        request.family.is_scalar(),
        "use the multinomial ETWFE entry point for multinomial outcomes"
    );
    let total_started = Instant::now();
    let design_started = Instant::now();
    let design = build_etwfe_design(&request.input, &request.design)?;
    let design_seconds = design_started.elapsed().as_secs_f64();
    let mut penalty = ElasticNetPenalty::broadcast(
        design.data.design.ncols,
        request.penalty.l1,
        request.penalty.l2,
        false,
    );
    if !request.penalty.penalize_treatment {
        for cell in &design.cells {
            penalty.l1[cell.main_column] = 0.0;
            penalty.l2[cell.main_column] = 0.0;
            for &column in &cell.interaction_columns {
                penalty.l1[column] = 0.0;
                penalty.l2[column] = 0.0;
            }
        }
    }
    let solve_started = Instant::now();
    let fit = solve_glm(
        request.solver_method,
        request.family,
        &design.data,
        &penalty,
        &request.solver,
        &request.admm,
        None,
    )?;
    let solve_seconds = solve_started.elapsed().as_secs_f64();
    let inference_started = Instant::now();
    let vcov = cluster_robust_vcov(
        &fit.model.coefficients,
        request.family,
        &design.data,
        &penalty,
        &request.vcov,
    )?;
    let atts = estimate_atts(&fit.model, &design, Some(&vcov), request.design.att_scale)?;
    let aggregate_overall = aggregate_atts(&atts, AttAggregation::Overall, Some(&vcov))?;
    let aggregate_by_event_time = aggregate_atts(&atts, AttAggregation::EventTime, Some(&vcov))?;
    let static_effect = aggregate_atts(&atts, AttAggregation::Static, Some(&vcov))?;
    let lead_columns = design
        .cells
        .iter()
        .filter(|cell| cell.is_pre_treatment)
        .flat_map(|cell| {
            std::iter::once(cell.main_column).chain(cell.interaction_columns.iter().copied())
        })
        .collect::<BTreeSet<_>>();
    let pretrend_wald = if lead_columns.is_empty() {
        None
    } else {
        let mut restriction = vec![0.0; lead_columns.len() * design.data.design.ncols];
        for (row, &column) in lead_columns.iter().enumerate() {
            restriction[row * design.data.design.ncols + column] = 1.0;
        }
        Some(wald_test(
            &fit.model.coefficients,
            &vcov,
            &restriction,
            lead_columns.len(),
            None,
            request.vcov.eigen_tolerance,
        )?)
    };
    let inference_seconds = inference_started.elapsed().as_secs_f64();
    let dimensions = EtwfeDimensions {
        observations: design.data.design.nrows,
        parameters: design.data.design.ncols,
        sparse_nonzeros: design.data.design.values.len(),
        treatment_cells: design
            .cells
            .iter()
            .filter(|cell| !cell.is_pre_treatment)
            .count(),
        lead_cells: design
            .cells
            .iter()
            .filter(|cell| cell.is_pre_treatment)
            .count(),
        active_parameters: fit.active_parameters,
        clusters: vcov.clusters,
    };
    let timings = EtwfeTimings {
        design_seconds,
        solve_seconds,
        inference_seconds,
        total_seconds: total_started.elapsed().as_secs_f64(),
    };
    Ok(EtwfeResult {
        fit,
        solver_method: request.solver_method,
        column_names: design.data.design.column_names.clone(),
        vcov,
        atts,
        aggregate_overall,
        aggregate_by_event_time,
        static_effect,
        pretrend_wald,
        reference_period: design.reference_period,
        reference_cohort: design.reference_cohort,
        all_units_eventually_treated: design.all_units_eventually_treated,
        dimensions,
        timings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(family: FamilyKind) -> EtwfeRequest {
        let units = 12_u64;
        let periods = [0_i64, 1, 2, 3];
        let mut y = Vec::new();
        let mut unit_ids = Vec::new();
        let mut time = Vec::new();
        let mut cohort_start = Vec::new();
        let mut covariates = Vec::new();
        for unit in 0..units {
            let cohort = if unit < 4 {
                Some(2)
            } else if unit < 8 {
                Some(3)
            } else {
                None
            };
            for &period in &periods {
                let x = unit as f64 / units as f64 - 0.5;
                let treated = cohort.is_some_and(|start| period >= start);
                let eta = -0.5 + 0.2 * period as f64 + 0.4 * x + if treated { 0.6 } else { 0.0 };
                let mean = family.observation(eta, 0.0, 1.0).mean;
                y.push(if family == FamilyKind::Poisson {
                    mean
                } else {
                    mean.clamp(0.0, 1.0)
                });
                unit_ids.push(unit);
                time.push(period);
                cohort_start.push(cohort);
                covariates.push(x);
            }
        }
        EtwfeRequest {
            input: PanelInput {
                y,
                unit_ids,
                time,
                cohort_start,
                cohort_end: None,
                treatment_values: None,
                covariates,
                covariate_columns: 1,
                covariate_names: vec!["x".to_owned()],
                weights: Some(vec![1.0; (units as usize) * periods.len()]),
                frequency_weights: None,
                offsets: None,
                trials: None,
                cluster_ids: None,
            },
            family,
            design: EtwfeConfig::default(),
            solver: GlmFistaConfig {
                max_iterations: 4_000,
                tolerance: 1e-8,
                ..GlmFistaConfig::default()
            },
            solver_method: SolverMethod::Fista,
            admm: AdmmConfig::default(),
            penalty: EtwfePenaltyConfig::default(),
            vcov: VcovConfig::default(),
        }
    }

    #[test]
    fn mundlak_means_respect_active_unbalanced_rows() {
        let mut request = fixture(FamilyKind::Bernoulli);
        request.input.y.pop();
        request.input.unit_ids.pop();
        request.input.time.pop();
        request.input.cohort_start.pop();
        request.input.covariates.pop();
        request.input.weights.as_mut().unwrap().pop();
        let transformed = append_mundlak(&request.input, &MundlakConfig::default()).unwrap();
        assert_eq!(transformed.covariate_columns, 3);
        let first_mean = transformed.covariates[1];
        for row in 1..4 {
            assert!((transformed.covariates[row * 3 + 1] - first_mean).abs() < 1e-14);
        }
    }

    #[test]
    fn binary_fractional_etwfe_returns_att_delta_and_pretrend_wald() {
        let request = fixture(FamilyKind::Bernoulli);
        let result = fit_etwfe(&request).unwrap();
        assert!(!result.atts.is_empty());
        assert!(result.atts.iter().all(|att| att.estimate.is_finite()));
        assert!(result.pretrend_wald.as_ref().unwrap().p_value.is_finite());
        for att in &result.atts {
            let cohort = att.cohort.unwrap();
            let period = att.period.unwrap();
            let rows = (0..request.input.nrows())
                .filter(|&row| {
                    request.input.cohort_start[row] == Some(cohort.start)
                        && request.input.time[row] == period
                })
                .collect::<Vec<_>>();
            let truth = rows
                .iter()
                .map(|&row| {
                    let x = request.input.covariates[row];
                    let eta0 = -0.5 + 0.2 * period as f64 + 0.4 * x;
                    crate::family::logistic(eta0 + 0.6) - crate::family::logistic(eta0)
                })
                .sum::<f64>()
                / rows.len() as f64;
            assert!((att.estimate - truth).abs() < 6e-5);
        }

        let design = build_etwfe_design(&request.input, &request.design).unwrap();
        let imputed = fit_imputation(request.family, &design, &request.solver).unwrap();
        assert_eq!(result.atts.len(), imputed.atts.len());
        for (pooled, imputed_att) in result.atts.iter().zip(&imputed.atts) {
            assert!(
                (pooled.estimate - imputed_att.estimate).abs() < 5e-5,
                "pooled={} imputed={} cell={:?}/{:?} pooled_fit={:?} impute_fit={:?}",
                pooled.estimate,
                imputed_att.estimate,
                pooled.cohort,
                pooled.period,
                (
                    result.fit.converged,
                    result.fit.iterations,
                    result.fit.max_parameter_change
                ),
                (
                    imputed.control_fit.converged,
                    imputed.control_fit.iterations,
                    imputed.control_fit.max_parameter_change
                )
            );
        }
    }

    #[test]
    fn etwfe_admm_option_matches_fista_prediction_differences() {
        let fista_request = fixture(FamilyKind::Bernoulli);
        let fista = fit_etwfe(&fista_request).unwrap();
        let mut admm_request = fista_request;
        admm_request.solver_method = SolverMethod::Admm;
        admm_request.admm = AdmmConfig {
            max_iterations: 5_000,
            absolute_tolerance: 1e-8,
            relative_tolerance: 1e-7,
            stationarity_tolerance: 1e-8,
            over_relaxation: 1.0,
            x_gradient_tolerance: 1e-9,
            log_every: 0,
            ..Default::default()
        };
        let admm = fit_etwfe(&admm_request).unwrap();
        assert_eq!(admm.solver_method, SolverMethod::Admm);
        assert!(admm.fit.converged);
        assert_eq!(fista.atts.len(), admm.atts.len());
        for (left, right) in fista.atts.iter().zip(&admm.atts) {
            assert!(
                (left.estimate - right.estimate).abs() < 2e-4,
                "FISTA={} (obj={}), ADMM={} (obj={})",
                left.estimate,
                fista.fit.objective,
                right.estimate,
                admm.fit.objective
            );
        }
    }

    #[test]
    fn all_treated_and_exit_designs_are_supported() {
        let mut request = fixture(FamilyKind::Poisson);
        for cohort in &mut request.input.cohort_start {
            if cohort.is_none() {
                *cohort = Some(3);
            }
        }
        request.input.cohort_end = Some(
            request
                .input
                .cohort_start
                .iter()
                .map(|cohort| cohort.map(|start| if start == 2 { 2 } else { 3 }))
                .collect(),
        );
        let design = build_etwfe_design(&request.input, &request.design).unwrap();
        assert!(design.all_units_eventually_treated);
        assert_eq!(design.reference_cohort.unwrap().start, 3);
        assert!(
            design
                .cells
                .iter()
                .filter(|cell| !cell.is_pre_treatment)
                .all(|cell| cell.period <= cell.cohort.end.unwrap())
        );
    }

    #[test]
    fn categorical_and_continuous_treatment_cells_preserve_intensity() {
        let mut categorical = fixture(FamilyKind::Poisson);
        categorical.design.treatment_mode = TreatmentMode::Categorical;
        categorical.input.treatment_values = Some(
            (0..categorical.input.nrows())
                .map(|row| {
                    categorical.input.cohort_start[row].map_or(0.0, |start| {
                        if categorical.input.time[row] >= start {
                            if categorical.input.unit_ids[row].is_multiple_of(2) {
                                1.0
                            } else {
                                2.0
                            }
                        } else {
                            0.0
                        }
                    })
                })
                .collect(),
        );
        let categorical_design =
            build_etwfe_design(&categorical.input, &categorical.design).unwrap();
        assert!(
            categorical_design
                .cells
                .iter()
                .filter(|cell| !cell.is_pre_treatment)
                .any(|cell| cell.level == Some(2.0))
        );

        let mut continuous = fixture(FamilyKind::Poisson);
        continuous.design.treatment_mode = TreatmentMode::Continuous;
        continuous.input.treatment_values = Some(
            (0..continuous.input.nrows())
                .map(|row| {
                    continuous.input.cohort_start[row].map_or(0.0, |start| {
                        if continuous.input.time[row] >= start {
                            0.5 + continuous.input.unit_ids[row] as f64 / 20.0
                        } else {
                            0.0
                        }
                    })
                })
                .collect(),
        );
        let continuous_design = build_etwfe_design(&continuous.input, &continuous.design).unwrap();
        let cell = continuous_design
            .cells
            .iter()
            .find(|cell| !cell.is_pre_treatment)
            .unwrap();
        let row = cell.rows[0];
        let dense = continuous_design.data.design.dense_row(row);
        assert!(
            (dense[cell.main_column] - continuous.input.treatment_values.as_ref().unwrap()[row])
                .abs()
                < 1e-14
        );
    }
}
