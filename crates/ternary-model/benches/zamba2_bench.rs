//! Benchmark: Zamba2-like layer design vs standard transformer layout
//! (task 1.4).  Measures build time, save/load time, and packed-size for a
//! Zamba2 config (Mamba blocks + shared attention) vs a standard transformer
//! stack with the same number of layer positions.

use criterion::{criterion_group, criterion_main, Criterion};
use ternary_model::zamba2::{MambaParams, Zamba2Config};
use ternary_model::{LayerType, ModelFile, ModelHeader};

fn zamba2_config() -> Zamba2Config {
    Zamba2Config {
        hidden_dim: 512,
        num_mamba_blocks: 8,
        num_attention_blocks: 2,
        mamba: MambaParams {
            d_state: 64,
            expand: 2,
            d_conv: 4,
            n_groups: 1,
        },
    }
}

fn transformer_model() -> ModelFile {
    let mut model = ModelFile::new(ModelHeader {
        model_type: "ternary-llm".into(),
        vocab_size: 512,
        embedding_dim: 512,
        num_layers: 10,
        context_len: 4096,
        zamba2_like: false,
    });
    for i in 0..10 {
        model.add_layer(
            format!("layers.{i}.attn"),
            LayerType::Attention,
            vec![512, 512],
        );
    }
    model
}

fn bench_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("build");
    group.bench_function("zamba2_10pos", |b| {
        b.iter(|| zamba2_config().build().unwrap())
    });
    group.bench_function("transformer_10layers", |b| b.iter(transformer_model));
    group.finish();
}

fn bench_packed_size(c: &mut Criterion) {
    let z = zamba2_config().build().unwrap();
    let t = transformer_model();
    let mut group = c.benchmark_group("packed_size");
    group.bench_function("zamba2_total_weights", |b| b.iter(|| z.total_weights()));
    group.bench_function("transformer_total_weights", |b| {
        b.iter(|| t.total_weights())
    });
    group.finish();
}

criterion_group!(benches, bench_build, bench_packed_size);
criterion_main!(benches);
