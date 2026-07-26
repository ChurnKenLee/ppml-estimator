use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use h2a_ppml::data::synthetic_data_repeated;
use h2a_ppml::model::{Model, ParameterLayout, legacy_forward_reference};

fn signature_kernels(criterion: &mut Criterion) {
    let repetitions = 4_096;
    let mut data = synthetic_data_repeated(repetitions);
    let county_seed = data.x_county.clone();
    let patch_seed = data.x_patch.clone();
    data.d_county = 20;
    data.d_patch = 22;
    data.county_columns = (0..data.d_county)
        .map(|index| format!("normal_cb_{index}"))
        .collect();
    data.patch_columns = (0..data.d_patch)
        .map(|index| format!("soil_{index}"))
        .collect();
    data.x_county = county_seed
        .into_iter()
        .flat_map(|seed| (0..data.d_county).map(move |column| seed * (1.0 + column as f64 / 40.0)))
        .collect();
    data.x_patch = patch_seed
        .into_iter()
        .flat_map(|seed| (0..data.d_patch).map(move |column| seed * (1.0 - column as f64 / 50.0)))
        .collect();
    data.validate().unwrap();
    let model = Model::random(ParameterLayout::new(&data).unwrap(), 42);
    let mut group = criterion.benchmark_group("signature-forward");
    group.bench_with_input(
        BenchmarkId::new("collapsed-rayon", data.n_patches()),
        &model,
        |bench, model| {
            bench.iter(|| model.forward(&data).unwrap());
        },
    );
    group.bench_with_input(
        BenchmarkId::new("legacy-gather", data.n_patches()),
        &model,
        |bench, model| {
            bench.iter(|| legacy_forward_reference(model, &data).unwrap());
        },
    );
    group.finish();
}

criterion_group!(benches, signature_kernels);
criterion_main!(benches);
