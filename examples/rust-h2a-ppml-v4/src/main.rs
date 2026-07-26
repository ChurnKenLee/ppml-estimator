use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Args, Parser, Subcommand, ValueEnum};
use h2a_ppml::{
    AloConfig, BilevelConfig, FistaConfig, HessianMode, KrylovMethod, PreparedData,
    prepare_from_parquet, run_bilevel_optimization, synthetic_data, write_predictions_parquet,
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum HessianArg {
    Fisher,
    Observed,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum KrylovArg {
    Pcg,
    Minres,
}

#[derive(Debug, Parser)]
#[command(version, about = "Compositional H-2A PPML elastic net in Rust")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Fit the four-Parquet production dataset and write county predictions.
    Fit(Box<FitArgs>),
    /// Run the complete optimizer on a deterministic in-memory dataset.
    Smoke(SmokeArgs),
}

#[derive(Clone, Debug, Args)]
struct OptimizationArgs {
    #[arg(long, default_value_t = 0)]
    threads: usize,
    #[arg(long, default_value_t = 1_000)]
    outer_iterations: usize,
    #[arg(long, default_value_t = 50)]
    patience: usize,
    #[arg(long, default_value_t = 1e-3)]
    outer_tolerance: f64,
    #[arg(long, default_value_t = 0.01)]
    meta_learning_rate: f64,
    #[arg(long, default_value_t = 1.0)]
    meta_clip_norm: f64,
    #[arg(long, default_value_t = 3)]
    outer_backtracking_steps: usize,
    #[arg(long, default_value_t = 0.5)]
    outer_step_shrink: f64,
    #[arg(long, default_value_t = 500)]
    inner_iterations: usize,
    #[arg(long, default_value_t = 1e-4)]
    inner_tolerance: f64,
    #[arg(long, default_value_t = 1_000)]
    final_iterations: usize,
    #[arg(long, default_value_t = 1e-6)]
    final_tolerance: f64,
    #[arg(long, default_value_t = 50)]
    inner_log_every: usize,
    #[arg(long, default_value_t = 2)]
    alo_samples: usize,
    #[arg(long, default_value_t = 5e-2)]
    cg_rtol: f64,
    #[arg(long, default_value_t = 5e-2)]
    cg_atol: f64,
    #[arg(long, default_value_t = 50)]
    cg_max_steps: usize,
    #[arg(long, default_value_t = 0.1)]
    hessian_damping: f64,
    #[arg(long, default_value_t = 1e-6)]
    active_threshold: f64,
    #[arg(long, value_enum, default_value_t = HessianArg::Fisher)]
    hessian: HessianArg,
    #[arg(long, value_enum, default_value_t = KrylovArg::Pcg)]
    krylov: KrylovArg,
    #[arg(long)]
    no_preconditioner: bool,
}

impl OptimizationArgs {
    fn config(&self) -> BilevelConfig {
        BilevelConfig {
            outer_iterations: self.outer_iterations,
            outer_tolerance: self.outer_tolerance,
            patience: self.patience,
            meta_learning_rate: self.meta_learning_rate,
            meta_clip_norm: self.meta_clip_norm,
            outer_backtracking_steps: self.outer_backtracking_steps,
            outer_step_shrink: self.outer_step_shrink,
            threads: self.threads,
            inner: FistaConfig {
                max_iterations: self.inner_iterations,
                tolerance: self.inner_tolerance,
                log_every: self.inner_log_every,
                ..Default::default()
            },
            final_fit: FistaConfig {
                max_iterations: self.final_iterations,
                tolerance: self.final_tolerance,
                log_every: self.inner_log_every,
                ..Default::default()
            },
            alo: AloConfig {
                hutchinson_samples: self.alo_samples,
                cg_rtol: self.cg_rtol,
                cg_atol: self.cg_atol,
                cg_max_steps: self.cg_max_steps,
                damping: self.hessian_damping,
                active_threshold: self.active_threshold,
                hessian_mode: match self.hessian {
                    HessianArg::Fisher => HessianMode::Fisher,
                    HessianArg::Observed => HessianMode::Observed,
                },
                krylov_method: match self.krylov {
                    KrylovArg::Pcg => KrylovMethod::Pcg,
                    KrylovArg::Minres => KrylovMethod::Minres,
                },
                use_preconditioner: !self.no_preconditioner,
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

#[derive(Debug, Args)]
struct FitArgs {
    /// Directory containing the notebook's four input Parquet files.
    #[arg(long)]
    data: PathBuf,
    #[arg(
        long,
        default_value = "h2a_prediction_using_elastic_net_continuous_basis.parquet"
    )]
    output: PathBuf,
    #[arg(long, default_value = "meta_ppml_opt_checkpoint.json")]
    checkpoint: PathBuf,
    #[arg(long, default_value = "meta_ppml_opt_log.csv")]
    history: PathBuf,
    /// Ignore a compatible checkpoint and start again.
    #[arg(long)]
    reset: bool,
    #[command(flatten)]
    optimization: OptimizationArgs,
}

#[derive(Debug, Args)]
struct SmokeArgs {
    #[arg(long, default_value = "smoke-output")]
    work_dir: PathBuf,
    #[arg(long, default_value_t = 2)]
    outer_iterations: usize,
    #[arg(long)]
    reset: bool,
}

fn print_data_summary(data: &PreparedData) {
    let parameter_rows: usize = data.orders.iter().map(|order| order.size).sum();
    let columns_per_row = 1 + data.d_county + data.d_patch;
    let parameter_count = 1 + parameter_rows * columns_per_row;
    eprintln!(
        "-> Prepared P={} patches, S={} signatures, U={} soil cells, Q={} group-signature pairs, G={} county-years, county D={}, patch D={}, order sizes={:?}, parameters={}",
        data.n_patches(),
        data.n_signatures(),
        data.n_soil_cells(),
        data.group_signature_pairs.len(),
        data.num_groups,
        data.d_county,
        data.d_patch,
        data.orders
            .iter()
            .map(|order| order.size)
            .collect::<Vec<_>>(),
        parameter_count,
    );
}

fn run(
    data: PreparedData,
    output: &Path,
    checkpoint: &Path,
    history: &Path,
    config: BilevelConfig,
    reset: bool,
) -> Result<()> {
    print_data_summary(&data);
    let result = run_bilevel_optimization(&data, checkpoint, history, config, reset)?;
    let predictions = result.final_fit.model.predictions(&data)?;
    write_predictions_parquet(output, &data, &predictions)?;
    eprintln!("\nOptimal regularization penalties:");
    eprintln!("  L1: {:?}", result.best_l1);
    eprintln!("  L2: {:?}", result.best_l2);
    eprintln!("  best ALO: {:.6}", result.best_alo);
    eprintln!(
        "  final FISTA: {} iterations, objective {:.6}, converged={}",
        result.final_fit.iterations, result.final_fit.full_objective, result.final_fit.converged,
    );
    eprintln!("  dimensions: {:?}", result.dimensions);
    eprintln!("  timings: {:?}", result.timings);
    eprintln!("-> Wrote {}", output.display());
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Fit(args) => {
            eprintln!("-> Loading and preprocessing Parquet inputs");
            let data = prepare_from_parquet(&args.data)?;
            run(
                data,
                &args.output,
                &args.checkpoint,
                &args.history,
                args.optimization.config(),
                args.reset,
            )
        }
        Command::Smoke(args) => {
            std::fs::create_dir_all(&args.work_dir)?;
            let config = BilevelConfig {
                outer_iterations: args.outer_iterations,
                patience: args.outer_iterations + 2,
                inner: FistaConfig {
                    max_iterations: 60,
                    tolerance: 1e-5,
                    log_every: 0,
                    ..Default::default()
                },
                final_fit: FistaConfig {
                    max_iterations: 100,
                    tolerance: 1e-6,
                    log_every: 0,
                    ..Default::default()
                },
                alo: AloConfig {
                    hutchinson_samples: 2,
                    cg_rtol: 1e-3,
                    cg_atol: 1e-3,
                    cg_max_steps: 100,
                    ..Default::default()
                },
                ..Default::default()
            };
            run(
                synthetic_data(),
                &args.work_dir.join("predictions.parquet"),
                &args.work_dir.join("checkpoint.json"),
                &args.work_dir.join("history.csv"),
                config,
                args.reset,
            )
        }
    }
}
