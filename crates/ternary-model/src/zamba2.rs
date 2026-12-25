//! Zamba2-like layer design (task 1.4).
//!
//! Defines the Zamba2 architecture as a `ModelFile` with Mamba blocks and
//! *shared* attention blocks, following the Zamba2 design (Zyphra): mostly
//! Mamba2 SSM blocks interleaved with shared attention blocks
//! (num_mem_blocks=2), where attention weights are shared across positions
//! to reduce parameter cost.

use crate::{LayerMetadata, LayerType, ModelFile, ModelHeader};
use serde::{Deserialize, Serialize};

/// Parameters for a Mamba2 block: state size, expand factor, conv kernel size,
/// and number of groups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MambaParams {
    pub d_state: usize,
    pub expand: usize,
    pub d_conv: usize,
    pub n_groups: usize,
}

/// Global configuration for a Zamba2 model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Zamba2Config {
    pub hidden_dim: usize,
    pub num_mamba_blocks: usize,
    pub num_attention_blocks: usize,
    pub mamba: MambaParams,
}

impl Zamba2Config {
    /// Build a `ModelFile` representing the Zamba2-like layer stack.
    ///
    /// Layout:
    /// - One real attention layer (the first of `num_attention_blocks`); all
    ///   attention-layer metadata entries beyond the first reuse its weight
    ///   offset and are flagged `shared: true`.
    /// - One Mamba layer per `num_mamba_blocks`.
    ///
    /// This models the Zamba2 design where attention weights are shared
    /// (num_mem_blocks=2 in the Zamba2-2.7B config, configurable here).
    pub fn build(&self) -> Result<ModelFile, String> {
        if self.num_mamba_blocks == 0 && self.num_attention_blocks == 0 {
            return Err("Zamba2Config must have at least one block".into());
        }

        let mut model = ModelFile::new(ModelHeader {
            model_type: "ternary-zamba2-llm".into(),
            vocab_size: self.hidden_dim as u32,
            embedding_dim: self.hidden_dim as u32,
            num_layers: (self.num_mamba_blocks + self.num_attention_blocks) as u32,
            context_len: 4096,
            zamba2_like: true,
        });

        // 1) Mamba layers: one real weight blob each.
        for i in 0..self.num_mamba_blocks {
            // Prototype shape: a [hidden_dim x hidden_dim] ternary matrix.
            model.add_layer(
                format!("layers.{}.mamba", i),
                LayerType::Mamba,
                vec![self.hidden_dim as u32, self.hidden_dim as u32],
            );
        }

        // 2) Attention layers: if num_attention_blocks > 0, add one real
        //    attention layer and flag any further entries shared=true.
        if self.num_attention_blocks > 0 {
            let attn_shape = vec![1u32];
            let attn_idx =
                model.add_layer("layers.0.attn".into(), LayerType::Attention, attn_shape);
            let shared_offset = model.layers[attn_idx].offset;

            for i in 1..self.num_attention_blocks {
                let layer = LayerMetadata {
                    name: format!("layers.{}.attn", i),
                    layer_type: LayerType::Attention,
                    shape: vec![1u32],
                    offset: shared_offset,
                    count: 1,
                    shared: true,
                };
                model.layers.push(layer);
            }
        }

        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> Zamba2Config {
        Zamba2Config {
            hidden_dim: 64,
            num_mamba_blocks: 6,
            num_attention_blocks: 2,
            mamba: MambaParams {
                d_state: 16,
                expand: 2,
                d_conv: 2,
                n_groups: 1,
            },
        }
    }

    #[test]
    fn build_creates_expected_layer_count() {
        let cfg = sample_config();
        let model = cfg.build().unwrap();
        assert_eq!(model.header.num_layers, 8); // 6 mamba + 2 attention
        assert!(model.header.zamba2_like);
        assert_eq!(model.layers.len(), 8);
    }

    #[test]
    fn shared_attention_layers_share_offset() {
        let cfg = sample_config();
        let model = cfg.build().unwrap();
        let attn: Vec<&LayerMetadata> = model
            .layers
            .iter()
            .filter(|l| l.layer_type == LayerType::Attention)
            .collect();
        assert_eq!(attn.len(), 2);
        assert_eq!(attn[0].offset, attn[1].offset);
        assert!(attn[1].shared);
        assert!(!attn[0].shared);
    }

    #[test]
    fn mamba_layers_have_own_offsets() {
        let cfg = sample_config();
        let model = cfg.build().unwrap();
        let mamba: Vec<&LayerMetadata> = model
            .layers
            .iter()
            .filter(|l| l.layer_type == LayerType::Mamba)
            .collect();
        assert_eq!(mamba.len(), 6);
        for (i, l) in mamba.iter().enumerate() {
            assert!(!l.shared);
            assert_eq!(l.name, format!("layers.{}.mamba", i));
        }
    }

    #[test]
    fn zero_blocks_fails() {
        let cfg = Zamba2Config {
            hidden_dim: 64,
            num_mamba_blocks: 0,
            num_attention_blocks: 0,
            mamba: MambaParams {
                d_state: 16,
                expand: 1,
                d_conv: 1,
                n_groups: 1,
            },
        };
        assert!(cfg.build().is_err());
    }

    #[test]
    fn all_attention_no_mamba() {
        let cfg = Zamba2Config {
            hidden_dim: 64,
            num_mamba_blocks: 0,
            num_attention_blocks: 2,
            mamba: MambaParams {
                d_state: 16,
                expand: 1,
                d_conv: 1,
                n_groups: 1,
            },
        };
        let model = cfg.build().unwrap();
        assert_eq!(model.layers.len(), 2);
        assert_eq!(model.header.num_layers, 2);
    }

    #[test]
    fn all_mamba_no_attention() {
        let cfg = Zamba2Config {
            hidden_dim: 64,
            num_mamba_blocks: 3,
            num_attention_blocks: 0,
            mamba: MambaParams {
                d_state: 16,
                expand: 1,
                d_conv: 1,
                n_groups: 1,
            },
        };
        let model = cfg.build().unwrap();
        assert_eq!(model.layers.len(), 3);
        assert!(model.layers.iter().all(|l| !l.shared));
    }

    #[test]
    fn model_file_save_load_round_trips() {
        let cfg = sample_config();
        let model = cfg.build().unwrap();
        let path = std::env::temp_dir().join("ternary_zamba2_test.bin");
        model.save(&path).unwrap();
        let loaded = ModelFile::load(&path).unwrap();
        assert_eq!(loaded.header.model_type, "ternary-zamba2-llm");
        assert!(loaded.header.zamba2_like);
        assert_eq!(loaded.layers.len(), model.layers.len());
        // Shared flag survives serialization.
        let shared_count = loaded.layers.iter().filter(|l| l.shared).count();
        assert_eq!(shared_count, 1); // only the 2nd attention layer is shared
        let _ = std::fs::remove_file(&path);
    }
}
