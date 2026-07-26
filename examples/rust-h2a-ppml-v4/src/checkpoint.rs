use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdamState {
    pub first_moment: Vec<f64>,
    pub second_moment: Vec<f64>,
    pub step: usize,
}

impl AdamState {
    pub fn zeros(size: usize) -> Self {
        Self {
            first_moment: vec![0.0; size],
            second_moment: vec![0.0; size],
            step: 0,
        }
    }

    pub fn validate(&self, size: usize) -> Result<()> {
        ensure!(
            self.first_moment.len() == size,
            "Adam first-moment length mismatch"
        );
        ensure!(
            self.second_moment.len() == size,
            "Adam second-moment length mismatch"
        );
        ensure!(
            self.first_moment
                .iter()
                .chain(&self.second_moment)
                .all(|value| value.is_finite()),
            "Adam state contains NaN or infinity"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Checkpoint {
    pub format_version: u32,
    pub iteration: usize,
    pub data_fingerprint: String,
    pub parameter_count: usize,
    pub raw_l1: Vec<f64>,
    pub raw_l2: Vec<f64>,
    pub best_raw_l1: Vec<f64>,
    pub best_raw_l2: Vec<f64>,
    pub best_alo: f64,
    pub wait: usize,
    pub adam: AdamState,
    pub inner_params: Vec<f64>,
    #[serde(default = "default_lipschitz")]
    pub inner_lipschitz: f64,
}

impl Checkpoint {
    pub const FORMAT_VERSION: u32 = 2;

    pub fn validate(&self, fingerprint: &str, parameter_count: usize, orders: usize) -> Result<()> {
        ensure!(
            self.format_version == 1 || self.format_version == Self::FORMAT_VERSION,
            "unsupported checkpoint format"
        );
        ensure!(
            self.data_fingerprint == fingerprint,
            "checkpoint belongs to different input data"
        );
        ensure!(
            self.parameter_count == parameter_count,
            "checkpoint parameter shape mismatch"
        );
        ensure!(
            self.inner_params.len() == parameter_count,
            "checkpoint model length mismatch"
        );
        ensure!(self.raw_l1.len() == orders, "checkpoint L1 length mismatch");
        ensure!(self.raw_l2.len() == orders, "checkpoint L2 length mismatch");
        ensure!(
            self.best_raw_l1.len() == orders,
            "checkpoint best-L1 length mismatch"
        );
        ensure!(
            self.best_raw_l2.len() == orders,
            "checkpoint best-L2 length mismatch"
        );
        ensure!(
            self.inner_params
                .iter()
                .chain(&self.raw_l1)
                .chain(&self.raw_l2)
                .chain(&self.best_raw_l1)
                .chain(&self.best_raw_l2)
                .all(|value| value.is_finite()),
            "checkpoint contains NaN or infinity"
        );
        ensure!(
            self.best_alo.is_finite() || self.best_alo == f64::INFINITY,
            "invalid best ALO"
        );
        ensure!(
            self.inner_lipschitz.is_finite() && self.inner_lipschitz > 0.0,
            "invalid checkpoint Lipschitz estimate"
        );
        self.adam.validate(orders * 2)?;
        Ok(())
    }
}

fn default_lipschitz() -> f64 {
    1.0
}

pub fn load_checkpoint(path: &Path) -> Result<Checkpoint> {
    let file =
        File::open(path).with_context(|| format!("opening checkpoint {}", path.display()))?;
    serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("reading checkpoint {}", path.display()))
}

pub fn save_checkpoint(path: &Path, checkpoint: &Checkpoint) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension(
        path.extension()
            .map(|extension| format!("{}.tmp", extension.to_string_lossy()))
            .unwrap_or_else(|| "tmp".to_owned()),
    );
    {
        let file = File::create(&temporary)
            .with_context(|| format!("creating checkpoint {}", temporary.display()))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, checkpoint)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
    }
    fs::rename(&temporary, path)
        .with_context(|| format!("publishing checkpoint {}", path.display()))?;
    Ok(())
}
