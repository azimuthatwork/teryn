//! Inspect a Ternary Engine model file (loads it with `ModelFile::load`).
//!
//! ```text
//! cargo run -p ternary-model --example inspect_model -- path/to/model.ternary.bin
//! ```

use std::path::Path;
use ternary_model::ModelFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: inspect_model <model.ternary.bin>")?;
    let model = ModelFile::load(Path::new(&path))?;

    println!("model_type : {}", model.header.model_type);
    println!(
        "vocab={} dim={} layers={} ctx={} zamba2={}",
        model.header.vocab_size,
        model.header.embedding_dim,
        model.header.num_layers,
        model.header.context_len,
        model.header.zamba2_like
    );
    println!(
        "weight tensors: {}  total weights: {}  packed bytes: {}",
        model.layers.len(),
        model.total_weights(),
        model.packed_size_bytes()
    );
    for (i, l) in model.layers.iter().enumerate().take(5) {
        println!(
            "  [{}] {} {:?} shape={:?} count={} offset={} shared={}",
            i, l.name, l.layer_type, l.shape, l.count, l.offset, l.shared
        );
    }
    if let Some(w) = model.weight_at(0, 0) {
        println!("sample weight [0][0] = {:?}", w);
    }
    Ok(())
}
