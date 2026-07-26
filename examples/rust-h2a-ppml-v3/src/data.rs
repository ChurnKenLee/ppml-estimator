use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use polars::prelude::*;
use serde::{Deserialize, Serialize};

use crate::metrics::{DataDimensions, TimingCounters};

pub const PATCH_CONTINUOUS_COLUMNS: [&str; 22] = [
    "slope_r",
    "slopegradwta",
    "resdept_r",
    "aws025wta",
    "aws050wta",
    "aws0100wta",
    "aws0150wta",
    "wtdepannmin",
    "wtdepaprjunmin",
    "brockdepmin",
    "cropprodindex",
    "slope_r_obs_share",
    "slopegradwta_obs_share",
    "resdept_r_obs_share",
    "aws025wta_obs_share",
    "aws050wta_obs_share",
    "aws0100wta_obs_share",
    "aws0150wta_obs_share",
    "wtdepannmin_obs_share",
    "wtdepaprjunmin_obs_share",
    "brockdepmin_obs_share",
    "cropprodindex_obs_share",
];

pub const CATEGORICAL_COLUMNS: [&str; 3] = ["taxgrtgroup", "drainagecl", "nirrcapcl"];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GroupKey {
    pub county_ansi: String,
    pub year: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrderData {
    pub order: usize,
    pub combos: usize,
    pub size: usize,
    /// Row-major `[soil cell, combination]` categorical row IDs.
    pub ids: Vec<usize>,
    /// Row-major `[feature row, order]` IDs in the previous order. Empty for order one.
    pub parent_ids: Vec<usize>,
    pub feature_names: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignatureIndex {
    /// Offsets into each signature row for the terms belonging to an order.
    pub order_offsets: Vec<usize>,
    /// Row-major `[signature, categorical term]` row IDs.
    pub rows: Vec<usize>,
}

impl SignatureIndex {
    pub fn terms_per_signature(&self) -> usize {
        self.order_offsets.last().copied().unwrap_or(0)
    }

    pub fn len(&self) -> usize {
        let terms = self.terms_per_signature();
        self.rows.len().checked_div(terms).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GroupSignaturePair {
    pub group: usize,
    pub signature: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedData {
    pub num_groups: usize,
    pub d_county: usize,
    pub d_patch: usize,
    pub county_columns: Vec<String>,
    pub patch_columns: Vec<String>,
    pub categorical_columns: Vec<String>,
    pub group_keys: Vec<GroupKey>,
    pub group_ids: Vec<usize>,
    /// Patch-to-soil-cell map. Patch rows are county-year observations of soil cells.
    pub soil_cell_ids: Vec<usize>,
    /// Soil-cell-to-categorical-signature map.
    pub soil_signature_ids: Vec<usize>,
    pub signatures: SignatureIndex,
    /// Unique `(county-year group, signature)` pairs used by factorized kernels.
    pub group_signature_pairs: Vec<GroupSignaturePair>,
    /// Patch-to-`group_signature_pairs` map.
    pub patch_group_signature_ids: Vec<usize>,
    /// CSR patch membership by county-year group.
    pub group_patch_offsets: Vec<usize>,
    pub group_patch_indices: Vec<usize>,
    pub patch_exposure: Vec<f64>,
    pub y: Vec<f64>,
    /// Optional frequency or sampling weights at the county-year outcome level.
    /// When absent, every group has weight one.
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    /// Row-major `[group, county variable]` standardized design.
    pub x_county: Vec<f64>,
    /// Row-major `[soil cell, patch variable]` standardized design.
    pub x_patch: Vec<f64>,
    pub orders: Vec<OrderData>,
    #[serde(skip, default)]
    pub timings: TimingCounters,
}

impl PreparedData {
    pub fn weight(&self, group: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |weights| weights[group])
    }

    pub fn weight_sum(&self) -> f64 {
        self.weights
            .as_ref()
            .map_or(self.num_groups as f64, |weights| weights.iter().sum())
    }
    pub fn n_patches(&self) -> usize {
        self.group_ids.len()
    }

    pub fn n_soil_cells(&self) -> usize {
        self.soil_signature_ids.len()
    }

    pub fn n_signatures(&self) -> usize {
        self.signatures.len()
    }

    pub fn dimensions(&self, parameters: usize, active_parameters: usize) -> DataDimensions {
        DataDimensions {
            patches: self.n_patches(),
            signatures: self.n_signatures(),
            soil_cells: self.n_soil_cells(),
            group_signature_pairs: self.group_signature_pairs.len(),
            county_year_groups: self.num_groups,
            parameters,
            active_parameters,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_groups > 0, "data contains no county-year groups");
        ensure!(self.n_patches() > 0, "data contains no soil patches");
        ensure!(
            self.group_keys.len() == self.num_groups,
            "group-key length mismatch"
        );
        ensure!(self.y.len() == self.num_groups, "target length mismatch");
        if let Some(weights) = &self.weights {
            ensure!(weights.len() == self.num_groups, "weight length mismatch");
            ensure!(
                weights
                    .iter()
                    .all(|weight| weight.is_finite() && *weight >= 0.0)
                    && weights.iter().any(|weight| *weight > 0.0),
                "weights must be finite, nonnegative, and contain a positive value"
            );
        }
        ensure!(
            self.x_county.len() == self.num_groups * self.d_county,
            "county design shape mismatch"
        );
        ensure!(
            self.x_patch.len() == self.n_soil_cells() * self.d_patch,
            "patch design shape mismatch"
        );
        ensure!(
            self.patch_exposure.len() == self.n_patches(),
            "exposure length mismatch"
        );
        ensure!(
            self.d_county == self.county_columns.len(),
            "county column mismatch"
        );
        ensure!(
            self.d_patch == self.patch_columns.len(),
            "patch column mismatch"
        );
        ensure!(
            self.group_ids.iter().all(|&g| g < self.num_groups),
            "invalid group ID"
        );
        ensure!(
            self.soil_cell_ids.len() == self.n_patches()
                && self
                    .soil_cell_ids
                    .iter()
                    .all(|&soil| soil < self.n_soil_cells()),
            "invalid patch-to-soil-cell map"
        );
        ensure!(
            self.soil_signature_ids
                .iter()
                .all(|&signature| signature < self.n_signatures()),
            "invalid soil signature ID"
        );
        ensure!(
            self.patch_group_signature_ids.len() == self.n_patches()
                && self
                    .patch_group_signature_ids
                    .iter()
                    .all(|&pair| pair < self.group_signature_pairs.len()),
            "invalid patch-to-group-signature map"
        );
        ensure!(
            self.group_signature_pairs.iter().all(|pair| {
                pair.group < self.num_groups && pair.signature < self.n_signatures()
            }),
            "invalid group-signature pair"
        );
        ensure!(
            self.group_patch_offsets.len() == self.num_groups + 1
                && self.group_patch_offsets.first() == Some(&0)
                && self.group_patch_offsets.last() == Some(&self.n_patches())
                && self.group_patch_indices.len() == self.n_patches(),
            "invalid group-patch CSR index"
        );
        ensure!(
            self.group_patch_indices
                .iter()
                .all(|&patch| patch < self.n_patches()),
            "invalid group-patch index"
        );
        ensure!(
            self.y.iter().all(|x| x.is_finite() && *x >= 0.0),
            "invalid target count"
        );
        ensure!(
            self.patch_exposure
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0),
            "invalid patch exposure"
        );
        ensure!(
            self.x_county.iter().all(|x| x.is_finite()),
            "invalid county design"
        );
        ensure!(
            self.x_patch.iter().all(|x| x.is_finite()),
            "invalid patch design"
        );
        for (index, order) in self.orders.iter().enumerate() {
            ensure!(
                order.order == index + 1,
                "interaction orders are not contiguous"
            );
            ensure!(
                order.combos > 0 && order.size > 0,
                "empty interaction order"
            );
            ensure!(
                order.ids.len() == self.n_soil_cells() * order.combos,
                "feature ID shape mismatch at order {}",
                order.order
            );
            ensure!(
                order.ids.iter().all(|&id| id < order.size),
                "invalid feature ID"
            );
            if order.order == 1 {
                ensure!(
                    order.parent_ids.is_empty(),
                    "order-one features cannot have parents"
                );
            } else {
                ensure!(
                    order.parent_ids.len() == order.size * order.order,
                    "parent ID shape mismatch at order {}",
                    order.order
                );
                let previous_size = self.orders[index - 1].size;
                ensure!(
                    order.parent_ids.iter().all(|&id| id < previous_size),
                    "invalid parent ID at order {}",
                    order.order
                );
            }
        }
        ensure!(
            self.signatures.order_offsets.len() == self.orders.len() + 1
                && self.signatures.order_offsets.first() == Some(&0),
            "signature order offsets are invalid"
        );
        let terms = self.signatures.terms_per_signature();
        ensure!(terms > 0, "categorical signatures contain no terms");
        ensure!(
            self.signatures.rows.len() == self.n_signatures() * terms,
            "categorical signature shape mismatch"
        );
        for signature in 0..self.n_signatures() {
            for (order_index, order) in self.orders.iter().enumerate() {
                let start = signature * terms + self.signatures.order_offsets[order_index];
                let end = signature * terms + self.signatures.order_offsets[order_index + 1];
                ensure!(
                    end - start == order.combos
                        && self.signatures.rows[start..end]
                            .iter()
                            .all(|&row| row < order.size),
                    "invalid row map for signature {signature}, order {}",
                    order.order
                );
            }
        }
        Ok(())
    }

    pub fn fingerprint(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(self.num_groups as u64).to_le_bytes());
        hasher.update(&(self.d_county as u64).to_le_bytes());
        hasher.update(&(self.d_patch as u64).to_le_bytes());
        for value in &self.group_ids {
            hasher.update(&(*value as u64).to_le_bytes());
        }
        for value in self
            .soil_cell_ids
            .iter()
            .chain(&self.soil_signature_ids)
            .chain(&self.signatures.rows)
            .chain(&self.patch_group_signature_ids)
        {
            hasher.update(&(*value as u64).to_le_bytes());
        }
        for value in self
            .patch_exposure
            .iter()
            .chain(self.y.iter())
            .chain(self.x_county.iter())
            .chain(self.x_patch.iter())
        {
            hasher.update(&value.to_le_bytes());
        }
        match &self.weights {
            Some(weights) => {
                hasher.update(&[1]);
                for value in weights {
                    hasher.update(&value.to_le_bytes());
                }
            }
            None => {
                hasher.update(&[0]);
            }
        }
        for order in &self.orders {
            hasher.update(&(order.order as u64).to_le_bytes());
            hasher.update(&(order.size as u64).to_le_bytes());
            for id in order.ids.iter().chain(order.parent_ids.iter()) {
                hasher.update(&(*id as u64).to_le_bytes());
            }
        }
        hasher.finalize().to_hex().to_string()
    }
}

#[derive(Clone)]
struct ClimateRow {
    year: i32,
    values: Vec<Option<f64>>,
}

#[derive(Clone)]
struct SoilCellRaw {
    county: String,
    acres: f64,
    patch_values: Vec<Option<f64>>,
    categories: Vec<String>,
    repetitions: usize,
}

#[derive(Clone)]
struct GroupRaw {
    county: String,
    year: i32,
    target: f64,
    county_values: Vec<Option<f64>>,
    soil_count: usize,
}

fn parquet_column_names(path: &Path) -> Result<Vec<String>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut reader = ParquetReader::new(file);
    Ok(reader
        .schema()
        .with_context(|| format!("reading schema from {}", path.display()))?
        .iter_names()
        .map(|name| name.as_str().to_owned())
        .collect())
}

fn read_parquet_columns(path: &Path, columns: &[String]) -> Result<DataFrame> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    ParquetReader::new(file)
        .with_columns(Some(columns.to_vec()))
        .finish()
        .with_context(|| format!("reading {}", path.display()))
}

#[cfg(test)]
fn read_parquet(path: &Path) -> Result<DataFrame> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    ParquetReader::new(file)
        .finish()
        .with_context(|| format!("reading {}", path.display()))
}

fn numeric_column(df: &DataFrame, name: &str) -> Result<Vec<Option<f64>>> {
    let cast = df
        .column(name)
        .with_context(|| format!("missing column {name}"))?
        .cast(&DataType::Float64)
        .with_context(|| format!("casting {name} to Float64"))?;
    Ok(cast.f64()?.iter().collect())
}

fn integer_column(df: &DataFrame, name: &str) -> Result<Vec<Option<i64>>> {
    let cast = df
        .column(name)
        .with_context(|| format!("missing column {name}"))?
        .cast(&DataType::Int64)
        .with_context(|| format!("casting {name} to Int64"))?;
    Ok(cast.i64()?.iter().collect())
}

fn string_column(df: &DataFrame, name: &str) -> Result<Vec<Option<String>>> {
    let cast = df
        .column(name)
        .with_context(|| format!("missing column {name}"))?
        .cast(&DataType::String)
        .with_context(|| format!("casting {name} to String"))?;
    Ok(cast
        .str()?
        .iter()
        .map(|value| value.map(ToOwned::to_owned))
        .collect())
}

fn normalized_fips(value: &str, width: usize) -> String {
    let trimmed = value.trim();
    if trimmed.bytes().all(|byte| byte.is_ascii_digit()) && trimmed.len() < width {
        format!("{trimmed:0>width$}")
    } else {
        trimmed.to_owned()
    }
}

fn fips_column(df: &DataFrame, name: &str, width: usize) -> Result<Vec<Option<String>>> {
    Ok(string_column(df, name)?
        .into_iter()
        .map(|value| value.map(|text| normalized_fips(&text, width)))
        .collect())
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|x| x.is_finite())
}

pub fn prepare_from_parquet(directory: &Path) -> Result<PreparedData> {
    let started = Instant::now();
    let bea_path = directory.join("bea_farm_nonfarm_emp.parquet");
    let h2a_path = directory.join("h2a_aggregated.parquet");
    let climate_path = directory.join("county_h2a_prediction_climate_basis_annual.parquet");
    let soil_path = directory.join("county_h2a_prediction_gnatsgo_soil_cells.parquet");

    let county_columns: Vec<String> = parquet_column_names(&climate_path)?
        .into_iter()
        .filter(|name| name.starts_with("normal_cb_"))
        .collect();
    ensure!(
        !county_columns.is_empty(),
        "no normal_cb_* climate columns were found"
    );
    let patch_columns: Vec<String> = PATCH_CONTINUOUS_COLUMNS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    let categorical_columns: Vec<String> = CATEGORICAL_COLUMNS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();

    let bea = read_parquet_columns(
        &bea_path,
        &["year", "county_fips", "bea_farm_emp"].map(str::to_owned),
    )?;
    let h2a = read_parquet_columns(
        &h2a_path,
        &[
            "year",
            "state_fips_code",
            "county_fips_code",
            "nbr_workers_certified_start_year",
        ]
        .map(str::to_owned),
    )?;
    let mut climate_projection = vec!["year".to_owned(), "fips".to_owned()];
    climate_projection.extend(county_columns.iter().cloned());
    let climate = read_parquet_columns(&climate_path, &climate_projection)?;
    let mut soil_projection = vec!["county_ansi".to_owned(), "total_acres".to_owned()];
    soil_projection.extend(patch_columns.iter().cloned());
    soil_projection.extend(categorical_columns.iter().cloned());
    let soil = read_parquet_columns(&soil_path, &soil_projection)?;

    let bea_year = integer_column(&bea, "year")?;
    let bea_county = fips_column(&bea, "county_fips", 5)?;
    let bea_emp = numeric_column(&bea, "bea_farm_emp")?;
    let mut employment = HashMap::new();
    for row in 0..bea.height() {
        if bea_year[row] == Some(2011)
            && let (Some(county), Some(emp)) = (&bea_county[row], finite(bea_emp[row]))
            && emp > 0.0
            && employment.insert(county.clone(), emp).is_some()
        {
            bail!("duplicate 2011 BEA row for county {county}");
        }
    }

    let h2a_year = integer_column(&h2a, "year")?;
    let h2a_state = fips_column(&h2a, "state_fips_code", 2)?;
    let h2a_county = fips_column(&h2a, "county_fips_code", 3)?;
    let h2a_workers = numeric_column(&h2a, "nbr_workers_certified_start_year")?;
    let mut targets = HashMap::new();
    for row in 0..h2a.height() {
        let Some(year) = h2a_year[row].and_then(|value| i32::try_from(value).ok()) else {
            continue;
        };
        if !(2008..=2011).contains(&year) {
            continue;
        }
        if let (Some(state), Some(county)) = (&h2a_state[row], &h2a_county[row]) {
            let key = (format!("{state}{county}"), year);
            let value = finite(h2a_workers[row]).unwrap_or(0.0);
            if targets.insert(key.clone(), value).is_some() {
                bail!("duplicate H-2A target for county {} in {}", key.0, key.1);
            }
        }
    }

    let climate_year = integer_column(&climate, "year")?;
    let climate_county = fips_column(&climate, "fips", 5)?;
    let climate_values: Vec<Vec<Option<f64>>> = county_columns
        .iter()
        .map(|name| numeric_column(&climate, name))
        .collect::<Result<_>>()?;
    let mut climate_by_county: HashMap<String, Vec<ClimateRow>> = HashMap::new();
    for row in 0..climate.height() {
        let Some(year) = climate_year[row].and_then(|value| i32::try_from(value).ok()) else {
            continue;
        };
        if !(2008..=2011).contains(&year) {
            continue;
        }
        let Some(county) = &climate_county[row] else {
            continue;
        };
        climate_by_county
            .entry(county.clone())
            .or_default()
            .push(ClimateRow {
                year,
                values: climate_values
                    .iter()
                    .map(|column| finite(column[row]))
                    .collect(),
            });
    }
    for rows in climate_by_county.values_mut() {
        rows.sort_by_key(|row| row.year);
        for pair in rows.windows(2) {
            ensure!(
                pair[0].year != pair[1].year,
                "duplicate climate county-year row"
            );
        }
    }

    let soil_county = fips_column(&soil, "county_ansi", 5)?;
    let acres = numeric_column(&soil, "total_acres")?;
    let patch_values: Vec<Vec<Option<f64>>> = patch_columns
        .iter()
        .map(|name| numeric_column(&soil, name))
        .collect::<Result<_>>()?;
    let category_values: Vec<Vec<Option<String>>> = categorical_columns
        .iter()
        .map(|name| string_column(&soil, name))
        .collect::<Result<_>>()?;

    let mut soil_cells = Vec::new();
    for soil_row in 0..soil.height() {
        let Some(county) = &soil_county[soil_row] else {
            continue;
        };
        if !employment.contains_key(county) {
            continue;
        }
        let Some(climate_rows) = climate_by_county.get(county) else {
            continue;
        };
        if climate_rows.is_empty() {
            continue;
        }
        let categories = category_values
            .iter()
            .map(|column| {
                column[soil_row]
                    .clone()
                    .unwrap_or_else(|| "MISSING".to_owned())
            })
            .collect::<Vec<_>>();
        let patch = patch_values
            .iter()
            .map(|column| finite(column[soil_row]))
            .collect::<Vec<_>>();
        let soil_acres = finite(acres[soil_row]).unwrap_or(0.0).max(0.0);
        soil_cells.push(SoilCellRaw {
            county: county.clone(),
            acres: soil_acres,
            patch_values: patch,
            categories,
            repetitions: climate_rows.len(),
        });
    }
    ensure!(
        !soil_cells.is_empty(),
        "no soil cells remain after joining soil, climate, and BEA data"
    );

    let mut soil_count_by_county: HashMap<String, usize> = HashMap::new();
    let mut acres_by_county: HashMap<String, f64> = HashMap::new();
    for cell in &soil_cells {
        *soil_count_by_county.entry(cell.county.clone()).or_default() += 1;
        *acres_by_county.entry(cell.county.clone()).or_default() += cell.acres;
    }
    ensure!(
        acres_by_county.values().all(|acres| *acres > 0.0),
        "a county has zero total soil acres"
    );

    impute_soil_columns(&mut soil_cells, patch_columns.len())?;
    let mut x_patch = soil_cells
        .iter()
        .flat_map(|cell| {
            cell.patch_values
                .iter()
                .map(|value| value.expect("imputed patch value"))
        })
        .collect::<Vec<_>>();
    let soil_weights = soil_cells
        .iter()
        .map(|cell| cell.repetitions)
        .collect::<Vec<_>>();
    standardize_weighted(
        &mut x_patch,
        soil_cells.len(),
        patch_columns.len(),
        &soil_weights,
    );
    let categories = soil_cells
        .iter()
        .map(|cell| cell.categories.clone())
        .collect::<Vec<_>>();
    let orders = build_interactions(&categories, &categorical_columns, 3)?;
    let (signatures, soil_signature_ids) = build_signature_index(&orders, soil_cells.len())?;

    let mut group_map: BTreeMap<(String, i32), GroupRaw> = BTreeMap::new();
    for county in soil_count_by_county.keys() {
        let emp = employment[county];
        for climate_row in &climate_by_county[county] {
            let certified = targets
                .get(&(county.clone(), climate_row.year))
                .copied()
                .unwrap_or(0.0);
            group_map.insert(
                (county.clone(), climate_row.year),
                GroupRaw {
                    county: county.clone(),
                    year: climate_row.year,
                    target: certified.max(0.0).min(2.0 * emp),
                    county_values: climate_row.values.clone(),
                    soil_count: soil_count_by_county[county],
                },
            );
        }
    }
    let mut groups = group_map.into_values().collect::<Vec<_>>();
    impute_group_columns(&mut groups, county_columns.len())?;
    let group_keys = groups
        .iter()
        .map(|group| GroupKey {
            county_ansi: group.county.clone(),
            year: group.year,
        })
        .collect::<Vec<_>>();
    let group_lookup = group_keys
        .iter()
        .enumerate()
        .map(|(group, key)| ((key.county_ansi.clone(), key.year), group))
        .collect::<BTreeMap<_, _>>();
    let num_groups = groups.len();
    let y = groups.iter().map(|group| group.target).collect::<Vec<_>>();
    let mut x_county = groups
        .iter()
        .flat_map(|group| {
            group
                .county_values
                .iter()
                .map(|value| value.expect("imputed county value"))
        })
        .collect::<Vec<_>>();
    standardize(&mut x_county, num_groups, county_columns.len());

    let mut group_ids = Vec::new();
    let mut soil_cell_ids = Vec::new();
    let mut patch_exposure = Vec::new();
    for (soil_cell, cell) in soil_cells.iter().enumerate() {
        for climate_row in &climate_by_county[&cell.county] {
            group_ids.push(group_lookup[&(cell.county.clone(), climate_row.year)]);
            soil_cell_ids.push(soil_cell);
            patch_exposure
                .push(cell.acres / acres_by_county[&cell.county] * employment[&cell.county]);
        }
    }
    let (group_signature_pairs, patch_group_signature_ids) =
        build_group_signatures(&group_ids, &soil_cell_ids, &soil_signature_ids);
    let (group_patch_offsets, group_patch_indices) = build_group_patch_csr(num_groups, &group_ids);

    let timings = TimingCounters::default();

    let data = PreparedData {
        num_groups,
        d_county: county_columns.len(),
        d_patch: patch_columns.len(),
        county_columns,
        patch_columns,
        categorical_columns,
        group_keys,
        group_ids,
        soil_cell_ids,
        soil_signature_ids,
        signatures,
        group_signature_pairs,
        patch_group_signature_ids,
        group_patch_offsets,
        group_patch_indices,
        patch_exposure,
        y,
        weights: None,
        x_county,
        x_patch,
        orders,
        timings: timings.clone(),
    };
    data.validate()?;
    timings.set_preprocessing(started.elapsed());
    Ok(data)
}

fn impute_soil_columns(rows: &mut [SoilCellRaw], columns: usize) -> Result<()> {
    for column in 0..columns {
        let mut sum = 0.0;
        let mut count = 0usize;
        for row in rows.iter() {
            let value = row.patch_values[column];
            if let Some(value) = value {
                sum += value * row.repetitions as f64;
                count += row.repetitions;
            }
        }
        ensure!(
            count > 0,
            "continuous column {column} contains no finite observations"
        );
        let mean = sum / count as f64;
        for row in rows.iter_mut() {
            if row.patch_values[column].is_none() {
                row.patch_values[column] = Some(mean);
            }
        }
    }
    Ok(())
}

fn impute_group_columns(groups: &mut [GroupRaw], columns: usize) -> Result<()> {
    for column in 0..columns {
        let mut sum = 0.0;
        let mut count = 0usize;
        for group in groups.iter() {
            if let Some(value) = group.county_values[column] {
                sum += value * group.soil_count as f64;
                count += group.soil_count;
            }
        }
        ensure!(
            count > 0,
            "county continuous column {column} contains no finite observations"
        );
        let mean = sum / count as f64;
        for group in groups.iter_mut() {
            if group.county_values[column].is_none() {
                group.county_values[column] = Some(mean);
            }
        }
    }
    Ok(())
}

fn standardize(values: &mut [f64], rows: usize, columns: usize) {
    for column in 0..columns {
        let mean = (0..rows)
            .map(|row| values[row * columns + column])
            .sum::<f64>()
            / rows as f64;
        let variance = (0..rows)
            .map(|row| {
                let delta = values[row * columns + column] - mean;
                delta * delta
            })
            .sum::<f64>()
            / rows as f64;
        let scale = variance.sqrt() + 1e-8;
        for row in 0..rows {
            values[row * columns + column] = (values[row * columns + column] - mean) / scale;
        }
    }
}

fn standardize_weighted(values: &mut [f64], rows: usize, columns: usize, weights: &[usize]) {
    debug_assert_eq!(weights.len(), rows);
    let total_weight = weights.iter().sum::<usize>() as f64;
    for column in 0..columns {
        let mean = (0..rows)
            .map(|row| values[row * columns + column] * weights[row] as f64)
            .sum::<f64>()
            / total_weight;
        let variance = (0..rows)
            .map(|row| {
                let delta = values[row * columns + column] - mean;
                weights[row] as f64 * delta * delta
            })
            .sum::<f64>()
            / total_weight;
        let scale = variance.sqrt() + 1e-8;
        for row in 0..rows {
            values[row * columns + column] = (values[row * columns + column] - mean) / scale;
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FeatureKey {
    order: usize,
    combo: Vec<usize>,
    values: Vec<String>,
}

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    fn visit(
        start: usize,
        n: usize,
        k: usize,
        current: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == k {
            out.push(current.clone());
            return;
        }
        let remaining = k - current.len();
        for value in start..=n - remaining {
            current.push(value);
            visit(value + 1, n, k, current, out);
            current.pop();
        }
    }
    let mut out = Vec::new();
    if k <= n {
        visit(0, n, k, &mut Vec::new(), &mut out);
    }
    out
}

fn build_interactions(
    categories: &[Vec<String>],
    category_names: &[String],
    max_order: usize,
) -> Result<Vec<OrderData>> {
    ensure!(
        !categories.is_empty(),
        "cannot build features for no patches"
    );
    let n_categories = category_names.len();
    ensure!(
        categories.iter().all(|row| row.len() == n_categories),
        "categorical shape mismatch"
    );
    let mut lookup: HashMap<FeatureKey, usize> = HashMap::new();
    let mut metadata: Vec<Vec<FeatureKey>> = Vec::new();
    let mut orders = Vec::new();

    for order in 1..=max_order.min(n_categories) {
        let combos = combinations(n_categories, order);
        let mut ids = vec![0; categories.len() * combos.len()];
        let mut names = Vec::new();
        let mut order_meta = Vec::new();
        let mut offset = 0;
        for (combo_index, combo) in combos.iter().enumerate() {
            let unique: BTreeSet<Vec<String>> = categories
                .iter()
                .map(|row| combo.iter().map(|&column| row[column].clone()).collect())
                .collect();
            let local_lookup: BTreeMap<Vec<String>, usize> = unique
                .iter()
                .cloned()
                .enumerate()
                .map(|(id, values)| (values, id))
                .collect();
            for (local_id, values) in unique.into_iter().enumerate() {
                let id = offset + local_id;
                let key = FeatureKey {
                    order,
                    combo: combo.clone(),
                    values: values.clone(),
                };
                lookup.insert(key.clone(), id);
                order_meta.push(key);
                let label = combo
                    .iter()
                    .map(|&column| category_names[column].as_str())
                    .collect::<Vec<_>>()
                    .join("|");
                names.push(format!("{label}: {}", values.join("|")));
            }
            for (patch, row) in categories.iter().enumerate() {
                let values = combo
                    .iter()
                    .map(|&column| row[column].clone())
                    .collect::<Vec<_>>();
                ids[patch * combos.len() + combo_index] = offset + local_lookup[&values];
            }
            offset += local_lookup.len();
        }
        metadata.push(order_meta);
        orders.push(OrderData {
            order,
            combos: combos.len(),
            size: offset,
            ids,
            parent_ids: Vec::new(),
            feature_names: names,
        });
    }

    for order_index in 1..orders.len() {
        let order = order_index + 1;
        let mut parents = Vec::with_capacity(orders[order_index].size * order);
        for key in &metadata[order_index] {
            for positions in combinations(order, order - 1) {
                let parent_key = FeatureKey {
                    order: order - 1,
                    combo: positions
                        .iter()
                        .map(|&position| key.combo[position])
                        .collect(),
                    values: positions
                        .iter()
                        .map(|&position| key.values[position].clone())
                        .collect(),
                };
                parents.push(*lookup.get(&parent_key).with_context(|| {
                    format!("missing heredity parent for order-{order} feature")
                })?);
            }
        }
        orders[order_index].parent_ids = parents;
    }
    Ok(orders)
}

fn build_signature_index(
    orders: &[OrderData],
    soil_cells: usize,
) -> Result<(SignatureIndex, Vec<usize>)> {
    let mut order_offsets = Vec::with_capacity(orders.len() + 1);
    order_offsets.push(0);
    for order in orders {
        order_offsets.push(order_offsets.last().copied().unwrap_or(0) + order.combos);
    }
    let terms = *order_offsets.last().unwrap_or(&0);
    ensure!(terms > 0, "cannot build empty categorical signatures");

    let keys = (0..soil_cells)
        .map(|soil| {
            orders
                .iter()
                .flat_map(|order| {
                    (0..order.combos).map(move |combo| order.ids[soil * order.combos + combo])
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let unique = keys.iter().cloned().collect::<BTreeSet<_>>();
    let lookup = unique
        .iter()
        .cloned()
        .enumerate()
        .map(|(signature, key)| (key, signature))
        .collect::<BTreeMap<_, _>>();
    let soil_signature_ids = keys.iter().map(|key| lookup[key]).collect::<Vec<_>>();
    let rows = unique.into_iter().flatten().collect::<Vec<_>>();
    ensure!(
        rows.len() == lookup.len() * terms,
        "signature construction produced an invalid shape"
    );
    Ok((
        SignatureIndex {
            order_offsets,
            rows,
        },
        soil_signature_ids,
    ))
}

fn build_group_signatures(
    group_ids: &[usize],
    soil_cell_ids: &[usize],
    soil_signature_ids: &[usize],
) -> (Vec<GroupSignaturePair>, Vec<usize>) {
    let mut lookup = BTreeMap::new();
    for (&group, &soil) in group_ids.iter().zip(soil_cell_ids) {
        let signature = soil_signature_ids[soil];
        let next = lookup.len();
        lookup.entry((group, signature)).or_insert(next);
    }
    let mut pairs = vec![
        GroupSignaturePair {
            group: 0,
            signature: 0
        };
        lookup.len()
    ];
    for (&(group, signature), &pair) in &lookup {
        pairs[pair] = GroupSignaturePair { group, signature };
    }
    let patch_pairs = group_ids
        .iter()
        .zip(soil_cell_ids)
        .map(|(&group, &soil)| lookup[&(group, soil_signature_ids[soil])])
        .collect();
    (pairs, patch_pairs)
}

fn build_group_patch_csr(num_groups: usize, group_ids: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut offsets = vec![0usize; num_groups + 1];
    for &group in group_ids {
        offsets[group + 1] += 1;
    }
    for group in 0..num_groups {
        offsets[group + 1] += offsets[group];
    }
    let mut cursor = offsets[..num_groups].to_vec();
    let mut indices = vec![0usize; group_ids.len()];
    for (patch, &group) in group_ids.iter().enumerate() {
        indices[cursor[group]] = patch;
        cursor[group] += 1;
    }
    (offsets, indices)
}

pub fn write_predictions_parquet(
    path: &Path,
    data: &PreparedData,
    predictions: &[f64],
) -> Result<()> {
    ensure!(
        predictions.len() == data.num_groups,
        "prediction length mismatch"
    );
    let mut aggregate: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for (group, key) in data.group_keys.iter().enumerate() {
        let entry = aggregate.entry(key.county_ansi.clone()).or_default();
        entry.0 += predictions[group];
        entry.1 += 1;
    }
    let counties = aggregate.keys().cloned().collect::<Vec<_>>();
    let means = aggregate
        .values()
        .map(|(sum, count)| sum / *count as f64)
        .collect::<Vec<_>>();
    let mut frame = df!(
        "county_ansi" => counties,
        "predicted_h2a_count" => means,
    )?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    ParquetWriter::new(file)
        .finish(&mut frame)
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

pub fn synthetic_data() -> PreparedData {
    let categories = vec![
        vec!["A", "X", "I"],
        vec!["A", "Y", "I"],
        vec!["B", "X", "N"],
        vec!["B", "Y", "N"],
    ]
    .into_iter()
    .map(|row| row.into_iter().map(ToOwned::to_owned).collect::<Vec<_>>())
    .collect::<Vec<_>>();
    let category_names = CATEGORICAL_COLUMNS
        .iter()
        .map(|value| (*value).to_owned())
        .collect::<Vec<_>>();
    let orders = build_interactions(&categories, &category_names, 3).unwrap();
    let soil_cell_ids = vec![0, 1, 0, 1, 2, 3];
    let group_ids = vec![0, 0, 1, 1, 2, 2];
    let (signatures, soil_signature_ids) =
        build_signature_index(&orders, categories.len()).unwrap();
    let (group_signature_pairs, patch_group_signature_ids) =
        build_group_signatures(&group_ids, &soil_cell_ids, &soil_signature_ids);
    let (group_patch_offsets, group_patch_indices) = build_group_patch_csr(3, &group_ids);
    let data = PreparedData {
        num_groups: 3,
        d_county: 1,
        d_patch: 1,
        county_columns: vec!["normal_cb_0".to_owned()],
        patch_columns: vec!["slope_r".to_owned()],
        categorical_columns: category_names,
        group_keys: vec![
            GroupKey {
                county_ansi: "01001".to_owned(),
                year: 2008,
            },
            GroupKey {
                county_ansi: "01001".to_owned(),
                year: 2009,
            },
            GroupKey {
                county_ansi: "01003".to_owned(),
                year: 2008,
            },
        ],
        group_ids,
        soil_cell_ids,
        soil_signature_ids,
        signatures,
        group_signature_pairs,
        patch_group_signature_ids,
        group_patch_offsets,
        group_patch_indices,
        patch_exposure: vec![60.0, 40.0, 55.0, 45.0, 80.0, 20.0],
        y: vec![18.0, 35.0, 8.0],
        weights: None,
        x_county: vec![-1.0, 0.0, 1.0],
        x_patch: vec![-1.2, 0.8, -0.7, 0.4],
        orders,
        timings: TimingCounters::default(),
    };
    data.validate().unwrap();
    data
}

/// Repeat the deterministic fixture into disconnected county-year blocks.
/// This keeps the same categorical signatures while scaling patches, soil
/// cells, and groups, which makes it useful for parallel kernel benchmarks.
pub fn synthetic_data_repeated(repetitions: usize) -> PreparedData {
    assert!(repetitions > 0, "repetitions must be positive");
    let base = synthetic_data();
    let patches = base.n_patches();
    let soils = base.n_soil_cells();
    let groups = base.num_groups;
    let pairs = base.group_signature_pairs.len();

    let mut group_ids = Vec::with_capacity(patches * repetitions);
    let mut soil_cell_ids = Vec::with_capacity(patches * repetitions);
    let mut patch_group_signature_ids = Vec::with_capacity(patches * repetitions);
    let mut group_patch_indices = Vec::with_capacity(patches * repetitions);
    let mut group_keys = Vec::with_capacity(groups * repetitions);
    let mut group_signature_pairs = Vec::with_capacity(pairs * repetitions);
    for repetition in 0..repetitions {
        group_ids.extend(
            base.group_ids
                .iter()
                .map(|&value| value + repetition * groups),
        );
        soil_cell_ids.extend(
            base.soil_cell_ids
                .iter()
                .map(|&value| value + repetition * soils),
        );
        patch_group_signature_ids.extend(
            base.patch_group_signature_ids
                .iter()
                .map(|&value| value + repetition * pairs),
        );
        group_patch_indices.extend(
            base.group_patch_indices
                .iter()
                .map(|&value| value + repetition * patches),
        );
        group_keys.extend(base.group_keys.iter().map(|key| GroupKey {
            county_ansi: format!("{}-{repetition}", key.county_ansi),
            year: key.year,
        }));
        group_signature_pairs.extend(base.group_signature_pairs.iter().map(|pair| {
            GroupSignaturePair {
                group: pair.group + repetition * groups,
                signature: pair.signature,
            }
        }));
    }
    let mut group_patch_offsets = Vec::with_capacity(groups * repetitions + 1);
    group_patch_offsets.push(0);
    for repetition in 0..repetitions {
        group_patch_offsets.extend(
            base.group_patch_offsets
                .iter()
                .skip(1)
                .map(|&value| value + repetition * patches),
        );
    }
    let mut orders = base.orders.clone();
    for order in &mut orders {
        order.ids = order.ids.repeat(repetitions);
    }
    let data = PreparedData {
        num_groups: groups * repetitions,
        d_county: base.d_county,
        d_patch: base.d_patch,
        county_columns: base.county_columns,
        patch_columns: base.patch_columns,
        categorical_columns: base.categorical_columns,
        group_keys,
        group_ids,
        soil_cell_ids,
        soil_signature_ids: base.soil_signature_ids.repeat(repetitions),
        signatures: base.signatures,
        group_signature_pairs,
        patch_group_signature_ids,
        group_patch_offsets,
        group_patch_indices,
        patch_exposure: base.patch_exposure.repeat(repetitions),
        y: base.y.repeat(repetitions),
        weights: base
            .weights
            .as_ref()
            .map(|weights| weights.repeat(repetitions)),
        x_county: base.x_county.repeat(repetitions),
        x_patch: base.x_patch.repeat(repetitions),
        orders,
        timings: TimingCounters::default(),
    };
    data.validate().unwrap();
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn interactions_have_exact_parent_maps() {
        let data = synthetic_data();
        assert_eq!(data.orders.len(), 3);
        assert_eq!(data.orders[0].combos, 3);
        assert_eq!(data.orders[1].combos, 3);
        assert_eq!(data.orders[2].combos, 1);
        data.validate().unwrap();
    }

    #[test]
    fn repeated_fixture_preserves_signature_collapse() {
        let data = synthetic_data_repeated(8);
        assert_eq!(data.n_patches(), 48);
        assert_eq!(data.n_soil_cells(), 32);
        assert_eq!(data.num_groups, 24);
        assert_eq!(data.n_signatures(), synthetic_data().n_signatures());
        data.validate().unwrap();
    }

    #[test]
    fn fingerprint_is_stable_and_sensitive() {
        let data = synthetic_data();
        let first = data.fingerprint();
        assert_eq!(first, data.fingerprint());
        let mut changed = data.clone();
        changed.y[0] += 1.0;
        assert_ne!(first, changed.fingerprint());
    }

    fn write_frame(path: &Path, mut frame: DataFrame) -> Result<()> {
        ParquetWriter::new(File::create(path)?).finish(&mut frame)?;
        Ok(())
    }

    #[test]
    fn parquet_preprocessing_and_output_round_trip() -> Result<()> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "h2a-ppml-parquet-test-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&directory)?;

        let bea = df!(
            "year" => [2011i32, 2011],
            "county_fips" => ["01001", "01003"],
            "bea_farm_emp" => [100.0f64, 80.0],
            "bea_nonfarm_emp" => [1_000.0f64, 900.0],
        )?;
        write_frame(&directory.join("bea_farm_nonfarm_emp.parquet"), bea)?;

        let h2a = df!(
            "year" => [2008i32, 2009, 2008, 2009],
            "state_fips_code" => ["01", "01", "01", "01"],
            "county_fips_code" => ["001", "001", "003", "003"],
            "nbr_workers_certified_start_year" => [10.0f64, 20.0, 5.0, 8.0],
        )?;
        write_frame(&directory.join("h2a_aggregated.parquet"), h2a)?;

        let climate = df!(
            "year" => [2008i32, 2009, 2008, 2009],
            "fips" => ["01001", "01001", "01003", "01003"],
            "normal_cb_0" => [1.0f64, 2.0, 3.0, 4.0],
            "normal_cb_1" => [4.0f64, 3.0, 2.0, 1.0],
        )?;
        write_frame(
            &directory.join("county_h2a_prediction_climate_basis_annual.parquet"),
            climate,
        )?;

        let mut soil = df!(
            "county_ansi" => ["01001", "01001", "01003", "01003"],
            "total_acres" => [60.0f64, 40.0, 30.0, 70.0],
            "taxgrtgroup" => ["A", "B", "A", "B"],
            "drainagecl" => ["X", "Y", "X", "Y"],
            "nirrcapcl" => ["I", "I", "N", "N"],
        )?;
        for (index, name) in PATCH_CONTINUOUS_COLUMNS.iter().enumerate() {
            soil.with_column(
                Series::new(
                    (*name).into(),
                    [
                        index as f64,
                        index as f64 + 1.0,
                        index as f64 + 2.0,
                        index as f64 + 3.0,
                    ],
                )
                .into(),
            )?;
        }
        write_frame(
            &directory.join("county_h2a_prediction_gnatsgo_soil_cells.parquet"),
            soil,
        )?;

        let data = prepare_from_parquet(&directory)?;
        assert_eq!(data.num_groups, 4);
        assert_eq!(data.n_patches(), 8);
        assert_eq!(data.d_county, 2);
        assert_eq!(data.d_patch, 22);
        for group in 0..data.num_groups {
            let exposure: f64 = data
                .patch_exposure
                .iter()
                .enumerate()
                .filter(|(patch, _)| data.group_ids[*patch] == group)
                .map(|(_, value)| value)
                .sum();
            let expected = if data.group_keys[group].county_ansi == "01001" {
                100.0
            } else {
                80.0
            };
            assert!((exposure - expected).abs() < 1e-10);
        }

        let output = directory.join("predictions.parquet");
        write_predictions_parquet(&output, &data, &[1.0, 3.0, 5.0, 7.0])?;
        let predictions = read_parquet(&output)?;
        assert_eq!(predictions.height(), 2);
        assert!(predictions.column("county_ansi").is_ok());
        assert!(predictions.column("predicted_h2a_count").is_ok());

        fs::remove_dir_all(directory)?;
        Ok(())
    }
}
