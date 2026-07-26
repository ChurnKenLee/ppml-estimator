use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DataDimensions {
    pub patches: usize,
    pub signatures: usize,
    pub soil_cells: usize,
    pub group_signature_pairs: usize,
    pub county_year_groups: usize,
    pub parameters: usize,
    pub active_parameters: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TimingSnapshot {
    pub preprocessing_ms: f64,
    pub forward_calls: u64,
    pub forward_ms: f64,
    pub gradient_calls: u64,
    pub gradient_ms: f64,
    pub hvp_calls: u64,
    pub hvp_ms: f64,
    pub fista_calls: u64,
    pub fista_ms: f64,
    pub alo_calls: u64,
    pub alo_ms: f64,
}

#[derive(Debug, Default)]
struct TimingInner {
    preprocessing_ns: AtomicU64,
    forward_calls: AtomicU64,
    forward_ns: AtomicU64,
    gradient_calls: AtomicU64,
    gradient_ns: AtomicU64,
    hvp_calls: AtomicU64,
    hvp_ns: AtomicU64,
    fista_calls: AtomicU64,
    fista_ns: AtomicU64,
    alo_calls: AtomicU64,
    alo_ns: AtomicU64,
}

#[derive(Clone, Debug, Default)]
pub struct TimingCounters(Arc<TimingInner>);

#[derive(Clone, Copy, Debug)]
pub enum TimedOperation {
    Forward,
    Gradient,
    HessianVectorProduct,
    Fista,
    Alo,
}

impl TimingCounters {
    pub fn set_preprocessing(&self, elapsed: Duration) {
        self.0
            .preprocessing_ns
            .store(duration_ns(elapsed), Ordering::Relaxed);
    }

    pub fn record(&self, operation: TimedOperation, elapsed: Duration) {
        let nanoseconds = duration_ns(elapsed);
        let (calls, total) = match operation {
            TimedOperation::Forward => (&self.0.forward_calls, &self.0.forward_ns),
            TimedOperation::Gradient => (&self.0.gradient_calls, &self.0.gradient_ns),
            TimedOperation::HessianVectorProduct => (&self.0.hvp_calls, &self.0.hvp_ns),
            TimedOperation::Fista => (&self.0.fista_calls, &self.0.fista_ns),
            TimedOperation::Alo => (&self.0.alo_calls, &self.0.alo_ns),
        };
        calls.fetch_add(1, Ordering::Relaxed);
        total.fetch_add(nanoseconds, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> TimingSnapshot {
        TimingSnapshot {
            preprocessing_ms: ns_ms(self.0.preprocessing_ns.load(Ordering::Relaxed)),
            forward_calls: self.0.forward_calls.load(Ordering::Relaxed),
            forward_ms: ns_ms(self.0.forward_ns.load(Ordering::Relaxed)),
            gradient_calls: self.0.gradient_calls.load(Ordering::Relaxed),
            gradient_ms: ns_ms(self.0.gradient_ns.load(Ordering::Relaxed)),
            hvp_calls: self.0.hvp_calls.load(Ordering::Relaxed),
            hvp_ms: ns_ms(self.0.hvp_ns.load(Ordering::Relaxed)),
            fista_calls: self.0.fista_calls.load(Ordering::Relaxed),
            fista_ms: ns_ms(self.0.fista_ns.load(Ordering::Relaxed)),
            alo_calls: self.0.alo_calls.load(Ordering::Relaxed),
            alo_ms: ns_ms(self.0.alo_ns.load(Ordering::Relaxed)),
        }
    }
}

fn duration_ns(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

fn ns_ms(value: u64) -> f64 {
    value as f64 / 1_000_000.0
}
