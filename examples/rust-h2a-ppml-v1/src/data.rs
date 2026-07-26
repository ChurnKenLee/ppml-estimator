use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use polars::prelude::*;
use serde::{Deserialize, Serialize};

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
    /// Row-major `[patch, combination]` categorical row IDs.
    pub ids: Vec<usize>,
    /// Row-major `[feature row, order]` IDs in the previous order. Empty for order one.
    pub parent_ids: Vec<usize>,
    pub feature_names: Vec<String>,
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
    pub patch_exposure: Vec<f64>,
    pub y: Vec<f64>,
    /// Row-major `[group, county variable]` standardized design.
    pub x_county: Vec<f64>,
    /// Row-major `[patch, patch variable]` standardized design.
    pub x_patch: Vec<f64>,
    pub orders: Vec<OrderData>,
}

impl PreparedData {
    pub fn n_patches(&self) -> usize {
        self.group_ids.len()
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_groups > 0, "data contains no county-year groups");
        ensure!(self.n_patches() > 0, "data contains no soil patches");
        ensure!(
            self.group_keys.len() == self.num_groups,
            "group-key length mismatch"
        );
        ensure!(self.y.len() == self.num_groups, "target length mismatch");
        ensure!(
            self.x_county.len() == self.num_groups * self.d_county,
            "county design shape mismatch"
        );
        ensure!(
            self.x_patch.len() == self.n_patches() * self.d_patch,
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
                order.ids.len() == self.n_patches() * order.combos,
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
            .patch_exposure
            .iter()
            .chain(self.y.iter())
            .chain(self.x_county.iter())
            .chain(self.x_patch.iter())
        {
            hasher.update(&value.to_le_bytes());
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
struct RawRow {
    county: String,
    year: i32,
    employment: f64,
    target: f64,
    acres: f64,
    county_values: Vec<Option<f64>>,
    patch_values: Vec<Option<f64>>,
    categories: Vec<String>,
}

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
    let bea = read_parquet(&directory.join("bea_farm_nonfarm_emp.parquet"))?;
    let h2a = read_parquet(&directory.join("h2a_aggregated.parquet"))?;
    let climate =
        read_parquet(&directory.join("county_h2a_prediction_climate_basis_annual.parquet"))?;
    let soil = read_parquet(&directory.join("county_h2a_prediction_gnatsgo_soil_cells.parquet"))?;

    let county_columns: Vec<String> = climate
        .get_column_names()
        .into_iter()
        .map(|name| name.as_str())
        .filter(|name| name.starts_with("normal_cb_"))
        .map(ToOwned::to_owned)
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

    let mut raw = Vec::new();
    for soil_row in 0..soil.height() {
        let Some(county) = &soil_county[soil_row] else {
            continue;
        };
        let Some(&emp) = employment.get(county) else {
            continue;
        };
        let Some(climate_rows) = climate_by_county.get(county) else {
            continue;
        };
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
        for climate_row in climate_rows {
            let certified = targets
                .get(&(county.clone(), climate_row.year))
                .copied()
                .unwrap_or(0.0);
            let target = certified.max(0.0).min(2.0 * emp);
            raw.push(RawRow {
                county: county.clone(),
                year: climate_row.year,
                employment: emp,
                target,
                acres: soil_acres,
                county_values: climate_row.values.clone(),
                patch_values: patch.clone(),
                categories: categories.clone(),
            });
        }
    }
    ensure!(
        !raw.is_empty(),
        "no rows remain after joining soil, climate, H-2A, and BEA data"
    );

    impute_columns(&mut raw, county_columns.len(), true)?;
    impute_columns(&mut raw, patch_columns.len(), false)?;

    let unique_groups: BTreeSet<(String, i32)> = raw
        .iter()
        .map(|row| (row.county.clone(), row.year))
        .collect();
    let group_lookup: BTreeMap<(String, i32), usize> = unique_groups
        .iter()
        .cloned()
        .enumerate()
        .map(|(id, key)| (key, id))
        .collect();
    let group_keys = unique_groups
        .into_iter()
        .map(|(county_ansi, year)| GroupKey { county_ansi, year })
        .collect::<Vec<_>>();
    let num_groups = group_keys.len();
    let group_ids = raw
        .iter()
        .map(|row| group_lookup[&(row.county.clone(), row.year)])
        .collect::<Vec<_>>();

    let mut group_acres = vec![0.0; num_groups];
    let mut group_employment = vec![None; num_groups];
    let mut y = vec![None; num_groups];
    let mut x_county = vec![0.0; num_groups * county_columns.len()];
    let mut county_seen = vec![false; num_groups];
    for (patch, row) in raw.iter().enumerate() {
        let group = group_ids[patch];
        group_acres[group] += row.acres;
        set_consistent(
            &mut group_employment[group],
            row.employment,
            "employment",
            group,
        )?;
        set_consistent(&mut y[group], row.target, "target", group)?;
        if !county_seen[group] {
            for column in 0..county_columns.len() {
                x_county[group * county_columns.len() + column] =
                    row.county_values[column].expect("imputed county value");
            }
            county_seen[group] = true;
        }
    }
    ensure!(
        group_acres.iter().all(|x| *x > 0.0),
        "a county-year group has zero total acres"
    );
    let patch_exposure = raw
        .iter()
        .enumerate()
        .map(|(patch, row)| {
            let group = group_ids[patch];
            row.acres / group_acres[group] * group_employment[group].expect("group employment")
        })
        .collect::<Vec<_>>();
    let y = y
        .into_iter()
        .map(|value| value.expect("group target"))
        .collect();

    let mut x_patch = raw
        .iter()
        .flat_map(|row| {
            row.patch_values
                .iter()
                .map(|value| value.expect("imputed patch value"))
        })
        .collect::<Vec<_>>();
    standardize(&mut x_county, num_groups, county_columns.len());
    standardize(&mut x_patch, raw.len(), patch_columns.len());
    let categories = raw
        .into_iter()
        .map(|row| row.categories)
        .collect::<Vec<_>>();
    let orders = build_interactions(&categories, &categorical_columns, 3)?;

    let data = PreparedData {
        num_groups,
        d_county: county_columns.len(),
        d_patch: patch_columns.len(),
        county_columns,
        patch_columns,
        categorical_columns,
        group_keys,
        group_ids,
        patch_exposure,
        y,
        x_county,
        x_patch,
        orders,
    };
    data.validate()?;
    Ok(data)
}

fn set_consistent(slot: &mut Option<f64>, value: f64, label: &str, group: usize) -> Result<()> {
    if let Some(previous) = *slot {
        ensure!(
            (previous - value).abs() <= 1e-9 * (1.0 + previous.abs()),
            "inconsistent {label} within group {group}"
        );
    } else {
        *slot = Some(value);
    }
    Ok(())
}

fn impute_columns(rows: &mut [RawRow], columns: usize, county: bool) -> Result<()> {
    for column in 0..columns {
        let mut sum = 0.0;
        let mut count = 0usize;
        for row in rows.iter() {
            let value = if county {
                row.county_values[column]
            } else {
                row.patch_values[column]
            };
            if let Some(value) = value {
                sum += value;
                count += 1;
            }
        }
        ensure!(
            count > 0,
            "continuous column {column} contains no finite observations"
        );
        let mean = sum / count as f64;
        for row in rows.iter_mut() {
            let value = if county {
                &mut row.county_values[column]
            } else {
                &mut row.patch_values[column]
            };
            if value.is_none() {
                *value = Some(mean);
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
        vec!["A", "X", "N"],
        vec!["B", "Y", "I"],
    ]
    .into_iter()
    .map(|row| row.into_iter().map(ToOwned::to_owned).collect::<Vec<_>>())
    .collect::<Vec<_>>();
    let category_names = CATEGORICAL_COLUMNS
        .iter()
        .map(|value| (*value).to_owned())
        .collect::<Vec<_>>();
    let orders = build_interactions(&categories, &category_names, 3).unwrap();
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
        group_ids: vec![0, 0, 1, 1, 2, 2],
        patch_exposure: vec![60.0, 40.0, 55.0, 45.0, 80.0, 20.0],
        y: vec![18.0, 35.0, 8.0],
        x_county: vec![-1.0, 0.0, 1.0],
        x_patch: vec![-1.2, 0.8, -0.4, 1.1, -0.7, 0.4],
        orders,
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
