use anyhow::{Result, ensure};
use blake3::Hasher;
use serde::{Deserialize, Serialize};

/// Sparse, membership-level representation of a normalized factorized PPML data set.
///
/// Rows are stored in group order. `group_offsets` is therefore both the group-membership
/// CSR and the segmented-reduction index used by forward and derivative kernels. Formula
/// expansion happens in Python; only non-zero design entries cross the stable Python ABI.
#[derive(Clone, Debug)]
pub struct PreparedData {
    pub num_groups: usize,
    pub num_components: usize,
    pub num_signatures: usize,
    pub num_group_signature_pairs: usize,
    pub num_component_signature_pairs: usize,
    pub group_offsets: Vec<usize>,
    pub membership_groups: Vec<usize>,
    pub component_indices: Vec<usize>,
    pub exposure: Vec<f64>,
    pub outcomes: Vec<f64>,
    pub weights: Vec<f64>,
    pub offsets: Vec<f64>,
    pub row_offsets: Vec<usize>,
    pub feature_indices: Vec<usize>,
    pub feature_values: Vec<f64>,
    pub feature_orders: Vec<i8>,
    pub parent_offsets: Vec<usize>,
    pub parents: Vec<usize>,
    pub reverse_offsets: Vec<usize>,
    pub reverse_memberships: Vec<usize>,
    pub reverse_values: Vec<f64>,
    pub predictor_clip: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Dimensions {
    pub groups: usize,
    pub components: usize,
    pub memberships: usize,
    pub features: usize,
    pub nonzero_design_entries: usize,
    pub membership_signatures: usize,
    pub group_signature_pairs: usize,
    pub component_signature_pairs: usize,
}

#[allow(clippy::too_many_arguments)]
impl PreparedData {
    pub fn new(
        num_groups: usize,
        num_components: usize,
        num_signatures: usize,
        num_group_signature_pairs: usize,
        num_component_signature_pairs: usize,
        group_offsets: Vec<usize>,
        component_indices: Vec<usize>,
        exposure: Vec<f64>,
        outcomes: Vec<f64>,
        weights: Vec<f64>,
        offsets: Vec<f64>,
        row_offsets: Vec<usize>,
        feature_indices: Vec<usize>,
        feature_values: Vec<f64>,
        feature_orders: Vec<i8>,
        parent_offsets: Vec<usize>,
        parents: Vec<usize>,
        predictor_clip: f64,
    ) -> Result<Self> {
        let memberships = exposure.len();
        let mut membership_groups = vec![0; memberships];
        if group_offsets.len() == num_groups + 1 {
            for group in 0..num_groups {
                let start = group_offsets[group].min(memberships);
                let end = group_offsets[group + 1].min(memberships);
                membership_groups[start..end].fill(group);
            }
        }

        let features = feature_orders.len();
        let mut counts = vec![0usize; features];
        for &feature in &feature_indices {
            if feature < features {
                counts[feature] += 1;
            }
        }
        let mut reverse_offsets = vec![0usize; features + 1];
        for feature in 0..features {
            reverse_offsets[feature + 1] = reverse_offsets[feature] + counts[feature];
        }
        let mut cursors = reverse_offsets[..features].to_vec();
        let mut reverse_memberships = vec![0usize; feature_indices.len()];
        let mut reverse_values = vec![0.0; feature_values.len()];
        if row_offsets.len() == memberships + 1 {
            for membership in 0..memberships {
                let start = row_offsets[membership].min(feature_indices.len());
                let end = row_offsets[membership + 1].min(feature_indices.len());
                for entry in start..end {
                    let feature = feature_indices[entry];
                    if feature < features {
                        let target = cursors[feature];
                        reverse_memberships[target] = membership;
                        reverse_values[target] = feature_values[entry];
                        cursors[feature] += 1;
                    }
                }
            }
        }

        let data = Self {
            num_groups,
            num_components,
            num_signatures,
            num_group_signature_pairs,
            num_component_signature_pairs,
            group_offsets,
            membership_groups,
            component_indices,
            exposure,
            outcomes,
            weights,
            offsets,
            row_offsets,
            feature_indices,
            feature_values,
            feature_orders,
            parent_offsets,
            parents,
            reverse_offsets,
            reverse_memberships,
            reverse_values,
            predictor_clip,
        };
        data.validate()?;
        Ok(data)
    }

    pub fn memberships(&self) -> usize {
        self.exposure.len()
    }

    pub fn features(&self) -> usize {
        self.feature_orders.len()
    }

    pub fn weight_sum(&self) -> f64 {
        self.weights.iter().sum()
    }

    pub fn dimensions(&self) -> Dimensions {
        Dimensions {
            groups: self.num_groups,
            components: self.num_components,
            memberships: self.memberships(),
            features: self.features(),
            nonzero_design_entries: self.feature_indices.len(),
            membership_signatures: self.num_signatures,
            group_signature_pairs: self.num_group_signature_pairs,
            component_signature_pairs: self.num_component_signature_pairs,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let memberships = self.memberships();
        let features = self.features();
        ensure!(self.num_groups > 0, "data contains no groups");
        ensure!(self.num_components > 0, "data contains no components");
        ensure!(memberships > 0, "data contains no memberships");
        ensure!(features > 0, "formula produces no features");
        ensure!(
            self.predictor_clip.is_finite(),
            "upper predictor clip must be finite"
        );
        ensure!(
            self.group_offsets.len() == self.num_groups + 1
                && self.group_offsets.first() == Some(&0)
                && self.group_offsets.last() == Some(&memberships)
                && self
                    .group_offsets
                    .windows(2)
                    .all(|window| window[0] <= window[1]),
            "invalid group-membership CSR"
        );
        ensure!(
            self.membership_groups.len() == memberships,
            "membership-group index length mismatch"
        );
        ensure!(
            self.component_indices.len() == memberships
                && self
                    .component_indices
                    .iter()
                    .all(|&component| component < self.num_components),
            "invalid membership component index"
        );
        ensure!(
            self.exposure
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0),
            "exposures must be finite and nonnegative"
        );
        for group in 0..self.num_groups {
            let total = self.exposure[self.group_offsets[group]..self.group_offsets[group + 1]]
                .iter()
                .sum::<f64>();
            ensure!(
                total.is_finite() && total > 0.0,
                "group {group} has no positive exposure"
            );
        }
        ensure!(
            self.outcomes.len() == self.num_groups
                && self
                    .outcomes
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0),
            "outcomes must be finite and nonnegative"
        );
        ensure!(
            self.outcomes.iter().any(|value| *value > 0.0),
            "all outcomes are zero"
        );
        ensure!(
            self.weights.len() == self.num_groups
                && self
                    .weights
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0)
                && self.weights.iter().any(|value| *value > 0.0),
            "weights must be finite, nonnegative, and contain a positive value"
        );
        ensure!(
            self.offsets.len() == self.num_groups
                && self.offsets.iter().all(|value| value.is_finite()),
            "offsets must be finite"
        );
        ensure!(
            self.row_offsets.len() == memberships + 1
                && self.row_offsets.first() == Some(&0)
                && self.row_offsets.last() == Some(&self.feature_indices.len())
                && self
                    .row_offsets
                    .windows(2)
                    .all(|window| window[0] <= window[1]),
            "invalid membership-design CSR"
        );
        ensure!(
            self.feature_indices.len() == self.feature_values.len()
                && self
                    .feature_indices
                    .iter()
                    .all(|&feature| feature < features)
                && self.feature_values.iter().all(|value| value.is_finite()),
            "invalid sparse design entries"
        );
        for membership in 0..memberships {
            let indices = &self.feature_indices
                [self.row_offsets[membership]..self.row_offsets[membership + 1]];
            ensure!(
                indices.windows(2).all(|window| window[0] < window[1]),
                "design columns must be strictly increasing within each membership"
            );
        }
        ensure!(
            self.feature_orders
                .iter()
                .all(|order| (-1..=3).contains(order)),
            "feature orders must be intercept (-1), numeric (0), or categorical order 1..3"
        );
        ensure!(
            self.feature_orders
                .iter()
                .filter(|&&order| order == -1)
                .count()
                <= 1,
            "formula contains more than one intercept"
        );
        ensure!(
            self.parent_offsets.len() == features + 1
                && self.parent_offsets.first() == Some(&0)
                && self.parent_offsets.last() == Some(&self.parents.len())
                && self
                    .parent_offsets
                    .windows(2)
                    .all(|window| window[0] <= window[1]),
            "invalid heredity parent CSR"
        );
        for feature in 0..features {
            ensure!(
                self.parents[self.parent_offsets[feature]..self.parent_offsets[feature + 1]]
                    .iter()
                    .all(|&parent| parent < feature),
                "heredity parents must precede their child"
            );
        }
        ensure!(
            self.reverse_offsets.len() == features + 1
                && self.reverse_memberships.len() == self.feature_indices.len()
                && self.reverse_values.len() == self.feature_values.len(),
            "invalid segmented-gradient index"
        );
        Ok(())
    }

    pub fn fingerprint(&self) -> String {
        let mut hasher = Hasher::new();
        hash_usize(&mut hasher, self.num_groups);
        hash_usize(&mut hasher, self.num_components);
        hash_usize(&mut hasher, self.num_signatures);
        hash_usize(&mut hasher, self.num_group_signature_pairs);
        hash_usize(&mut hasher, self.num_component_signature_pairs);
        for &value in &self.group_offsets {
            hash_usize(&mut hasher, value);
        }
        for &value in &self.component_indices {
            hash_usize(&mut hasher, value);
        }
        for values in [
            &self.exposure,
            &self.outcomes,
            &self.weights,
            &self.offsets,
            &self.feature_values,
        ] {
            for &value in values {
                hasher.update(&value.to_le_bytes());
            }
        }
        for &value in &self.row_offsets {
            hash_usize(&mut hasher, value);
        }
        for &value in &self.feature_indices {
            hash_usize(&mut hasher, value);
        }
        for &value in &self.feature_orders {
            hasher.update(&value.to_le_bytes());
        }
        for &value in &self.parent_offsets {
            hash_usize(&mut hasher, value);
        }
        for &value in &self.parents {
            hash_usize(&mut hasher, value);
        }
        hasher.update(&self.predictor_clip.to_le_bytes());
        hasher.finalize().to_hex().to_string()
    }
}

fn hash_usize(hasher: &mut Hasher, value: usize) {
    hasher.update(&(value as u64).to_le_bytes());
}

#[cfg(test)]
pub fn tiny_data() -> PreparedData {
    PreparedData::new(
        3,
        2,
        2,
        3,
        2,
        vec![0, 2, 3, 5],
        vec![0, 1, 0, 0, 1],
        vec![1.0, 0.5, 2.0, 1.0, 1.0],
        vec![2.0, 1.0, 4.0],
        vec![1.0; 3],
        vec![0.0; 3],
        vec![0, 2, 4, 6, 8, 10],
        vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        vec![1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0],
        vec![-1, 0],
        vec![0, 0, 0],
        vec![],
        15.0,
    )
    .expect("valid fixture")
}
