use anyhow::{Result, bail, ensure};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::data::PreparedData;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OrderLayout {
    pub order: usize,
    pub rows: usize,
    pub combos: usize,
    pub offset: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParameterLayout {
    pub columns_per_row: usize,
    pub d_county: usize,
    pub d_patch: usize,
    pub orders: Vec<OrderLayout>,
    pub total: usize,
}

impl ParameterLayout {
    pub fn new(data: &PreparedData) -> Result<Self> {
        ensure!(
            !data.orders.is_empty(),
            "at least one interaction order is required"
        );
        let columns_per_row = 1 + data.d_county + data.d_patch;
        let mut offset = 1;
        let mut orders = Vec::with_capacity(data.orders.len());
        for (index, order) in data.orders.iter().enumerate() {
            ensure!(
                order.order == index + 1,
                "orders must be contiguous and start at one"
            );
            orders.push(OrderLayout {
                order: order.order,
                rows: order.size,
                combos: order.combos,
                offset,
            });
            offset = offset
                .checked_add(order.size.checked_mul(columns_per_row).ok_or_else(|| {
                    anyhow::anyhow!("parameter count overflow in order {}", order.order)
                })?)
                .ok_or_else(|| anyhow::anyhow!("total parameter count overflow"))?;
        }
        Ok(Self {
            columns_per_row,
            d_county: data.d_county,
            d_patch: data.d_patch,
            orders,
            total: offset,
        })
    }

    #[inline]
    pub fn row_offset(&self, order_index: usize, row: usize) -> usize {
        self.orders[order_index].offset + row * self.columns_per_row
    }

    pub fn order_for_parameter(&self, parameter: usize) -> Option<usize> {
        self.orders.iter().position(|order| {
            parameter >= order.offset
                && parameter < order.offset + order.rows * self.columns_per_row
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub params: Vec<f64>,
    pub layout: ParameterLayout,
}

#[derive(Clone, Debug)]
pub struct ForwardState {
    pub eta: Vec<f64>,
    pub unclipped: Vec<bool>,
    pub workers: Vec<f64>,
    pub mu: Vec<f64>,
}

impl Model {
    pub fn zeros(layout: ParameterLayout) -> Self {
        Self {
            params: vec![0.0; layout.total],
            layout,
        }
    }

    pub fn random(layout: ParameterLayout, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let normal = Normal::new(0.0, 0.01).expect("positive standard deviation");
        let mut params = vec![0.0; layout.total];
        for value in &mut params[1..] {
            *value = normal.sample(&mut rng);
        }
        Self { params, layout }
    }

    pub fn from_params(layout: ParameterLayout, params: Vec<f64>) -> Result<Self> {
        ensure!(
            params.len() == layout.total,
            "parameter vector has length {}, expected {}",
            params.len(),
            layout.total
        );
        ensure!(
            params.iter().all(|x| x.is_finite()),
            "parameters contain NaN or infinity"
        );
        Ok(Self { params, layout })
    }

    #[inline]
    pub fn patch_linear_predictor(&self, data: &PreparedData, patch: usize) -> f64 {
        patch_dot(&self.layout, &self.params, data, patch)
    }

    pub fn forward(&self, data: &PreparedData) -> Result<ForwardState> {
        data.validate()?;
        ensure!(
            self.layout == ParameterLayout::new(data)?,
            "model layout does not match data"
        );

        let mut eta = Vec::with_capacity(data.n_patches());
        let mut unclipped = Vec::with_capacity(data.n_patches());
        let mut workers = Vec::with_capacity(data.n_patches());
        let mut mu = vec![0.0; data.num_groups];

        for patch in 0..data.n_patches() {
            let raw = self.patch_linear_predictor(data, patch);
            if !raw.is_finite() {
                bail!("non-finite linear predictor at patch {patch}");
            }
            let active = raw < 15.0;
            let clipped = raw.min(15.0);
            let worker = data.patch_exposure[patch] * clipped.exp();
            if !worker.is_finite() {
                bail!("non-finite predicted worker count at patch {patch}");
            }
            eta.push(clipped);
            unclipped.push(active);
            workers.push(worker);
            mu[data.group_ids[patch]] += worker;
        }

        ensure!(
            mu.iter().all(|x| x.is_finite()),
            "group predictions contain NaN or infinity"
        );
        Ok(ForwardState {
            eta,
            unclipped,
            workers,
            mu,
        })
    }

    pub fn predictions(&self, data: &PreparedData) -> Result<Vec<f64>> {
        Ok(self.forward(data)?.mu)
    }
}

#[inline]
pub fn patch_dot(
    layout: &ParameterLayout,
    vector: &[f64],
    data: &PreparedData,
    patch: usize,
) -> f64 {
    let group = data.group_ids[patch];
    let county_start = group * data.d_county;
    let patch_start = patch * data.d_patch;
    let mut value = vector[0];

    for (order_index, order_data) in data.orders.iter().enumerate() {
        for combo in 0..order_data.combos {
            let row = order_data.ids[patch * order_data.combos + combo];
            let base = layout.row_offset(order_index, row);
            value += vector[base];
            for column in 0..data.d_county {
                value += vector[base + 1 + column] * data.x_county[county_start + column];
            }
            for column in 0..data.d_patch {
                value +=
                    vector[base + 1 + data.d_county + column] * data.x_patch[patch_start + column];
            }
        }
    }
    value
}

#[inline]
pub fn accumulate_patch(
    layout: &ParameterLayout,
    target: &mut [f64],
    data: &PreparedData,
    patch: usize,
    coefficient: f64,
) {
    target[0] += coefficient;
    let group = data.group_ids[patch];
    let county_start = group * data.d_county;
    let patch_start = patch * data.d_patch;
    for (order_index, order_data) in data.orders.iter().enumerate() {
        for combo in 0..order_data.combos {
            let row = order_data.ids[patch * order_data.combos + combo];
            let base = layout.row_offset(order_index, row);
            target[base] += coefficient;
            for column in 0..data.d_county {
                target[base + 1 + column] += coefficient * data.x_county[county_start + column];
            }
            for column in 0..data.d_patch {
                target[base + 1 + data.d_county + column] +=
                    coefficient * data.x_patch[patch_start + column];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::synthetic_data;

    #[test]
    fn zero_model_aggregates_exposure() {
        let data = synthetic_data();
        let model = Model::zeros(ParameterLayout::new(&data).unwrap());
        let state = model.forward(&data).unwrap();
        for group in 0..data.num_groups {
            let expected: f64 = data
                .patch_exposure
                .iter()
                .enumerate()
                .filter(|(patch, _)| data.group_ids[*patch] == group)
                .map(|(_, value)| value)
                .sum();
            assert!((state.mu[group] - expected).abs() < 1e-12);
        }
    }
}
