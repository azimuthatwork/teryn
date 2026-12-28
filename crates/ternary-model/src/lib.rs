//! Component A - Ternary Weight model definition.
//!
//! This crate holds the model-side artifacts of the Ternary Engine project:
//! the ternary weight encoding (`{-1, 0, +1}`), the model file format (task
//! 1.1), and the Zamba-2-like layer designs (task 1.4).  See `PLAN.md` for
//! the phase plan and target properties.

use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};

pub mod zamba2;

/// Magic bytes identifying a Ternary Engine model file.
pub const MODEL_MAGIC: &[u8; 4] = b"TERN";

/// Format version of the model file.
pub const MODEL_VERSION: u32 = 1;

/// A single ternary weight: one of `-1`, `0`, or `+1`.
///
/// This is the core quantization unit of the project (see `README.md`
/// "Definitions").  Ternary weights pack densely on disk (2 bits per weight)
/// and keep the whole model inside the 8 GB memory budget of the target
/// machine (see `PLAN.md` "Memory Budget").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i8)]
pub enum TernaryWeight {
    /// The `-1` weight (packed as `00`).
    MinusOne = -1,
    /// The `0` weight (packed as `01`).
    Zero = 0,
    /// The `+1` weight (packed as `10`).
    PlusOne = 1,
}

impl TernaryWeight {
    /// Builds a ternary weight from an `i8`, saturating anything outside
    /// `{-1, 0, +1}` to the closest valid value.
    ///
    /// The saturation rule follows the ternary quantization sign convention:
    /// negative values map to `-1`, positive values map to `+1`.
    pub fn from_i8(value: i8) -> Self {
        match value {
            i8::MIN..=-1 => Self::MinusOne,
            0 => Self::Zero,
            1..=i8::MAX => Self::PlusOne,
        }
    }

    /// Returns the numeric value of this weight (`-1`, `0`, or `+1`).
    pub fn as_i8(self) -> i8 {
        self as i8
    }

    /// Returns the 2-bit packed representation of this weight.
    ///
    /// Mapping: `MinusOne -> 0b00`, `Zero -> 0b01`, `PlusOne -> 0b10`.
    pub fn as_packed_bits(self) -> u8 {
        match self {
            Self::MinusOne => 0b00,
            Self::Zero => 0b01,
            Self::PlusOne => 0b10,
        }
    }

    /// Decodes a single weight from its 2-bit packed representation.
    ///
    /// Returns `None` for the reserved pattern `0b11`.
    pub fn from_packed_bits(bits: u8) -> Option<Self> {
        match bits {
            0b00 => Some(Self::MinusOne),
            0b01 => Some(Self::Zero),
            0b10 => Some(Self::PlusOne),
            _ => None,
        }
    }

    /// Packs a slice of ternary weights into bytes, 4 weights per byte.
    /// Weights beyond a multiple of 4 are padded with `Zero`.
    pub fn pack(weights: &[Self]) -> Vec<u8> {
        let len = weights.len().div_ceil(4) * 4;
        let mut out = Vec::with_capacity(len / 4);
        for chunk in weights
            .iter()
            .chain(std::iter::repeat(&Self::Zero))
            .take(len)
            .collect::<Vec<_>>()
            .chunks(4)
        {
            let byte = chunk[0].as_packed_bits()
                | (chunk[1].as_packed_bits() << 2)
                | (chunk[2].as_packed_bits() << 4)
                | (chunk[3].as_packed_bits() << 6);
            out.push(byte);
        }
        out
    }

    /// Unpacks bytes into ternary weights, returning exactly `count` weights.
    /// Padding `Zero` weights are returned if the buffer is shorter than
    /// needed; trailing padding beyond `count` is ignored.
    pub fn unpack(data: &[u8], count: usize) -> Vec<Self> {
        let mut out = Vec::with_capacity(count);
        for &byte in data.iter() {
            if out.len() >= count {
                break;
            }
            for shift in (0..8).step_by(2) {
                if out.len() >= count {
                    break;
                }
                let bits = (byte >> shift) & 0b11;
                if let Some(w) = Self::from_packed_bits(bits) {
                    out.push(w);
                } else {
                    out.push(Self::Zero); // reserved pattern -> Zero
                }
            }
        }
        while out.len() < count {
            out.push(Self::Zero);
        }
        out
    }
}

/// Kind of a layer in the model graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerType {
    /// Token embedding table.
    Embedding,
    /// Query projection (attention).
    AttentionQ,
    /// Key projection (attention).
    AttentionK,
    /// Value projection (attention).
    AttentionV,
    /// Output projection (attention).
    AttentionO,
    /// Up-projection (feed-forward / MoE).
    FeedForwardUp,
    /// Down-projection (feed-forward / MoE).
    FeedForwardDown,
    /// MoE router / gate.
    MoEGate,
    /// MoE expert weights.
    MoEExpert,
    /// Layer normalization parameters.
    LayerNorm,
    /// Other / unspecified layer.
    Other,
    /// Mamba (SSM) block (Mamba2-style).
    Mamba,
    /// Standard attention block (shared in Zamba2-like designs).
    Attention,
}

/// Metadata describing one layer's ternary weight blob in the model file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerMetadata {
    /// Human-readable layer name (e.g. `"layers.0.attn_q"`).
    pub name: String,
    /// Layer type.
    pub layer_type: LayerType,
    /// Tensor dimensions (e.g. `[out_features, in_features]`).
    pub shape: Vec<u32>,
    /// Byte offset into the weight data section where this layer's packed
    /// ternary weights begin.
    pub offset: u64,
    /// Number of ternary weights stored for this layer.
    pub count: u32,
    /// Whether this layer shares weights with another layer (Zamba2 shared
    /// attention blocks share the same weight blob).
    #[serde(default)]
    pub shared: bool,
}

impl LayerMetadata {
    /// Total number of scalar weights implied by `shape`.
    pub fn weight_count(&self) -> u32 {
        self.shape.iter().product()
    }

    /// Packed byte size needed for this layer's weights.
    pub fn packed_byte_size(&self) -> usize {
        (self.count as usize).div_ceil(4)
    }
}

/// Static model header describing architecture hyperparameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelHeader {
    /// Model family / type string (e.g. `"ternary-thai-llm"`).
    pub model_type: String,
    /// Vocabulary size.
    pub vocab_size: u32,
    /// Embedding / hidden dimension.
    pub embedding_dim: u32,
    /// Number of transformer / zamba2-like layers.
    pub num_layers: u32,
    /// Maximum context length in tokens.
    pub context_len: u32,
    /// Whether the model uses Zamba-2-like layers.
    pub zamba2_like: bool,
}

/// A complete ternary model file, ready to be saved to or loaded from disk.
///
/// The on-disk layout is:
///
/// ```text
/// [4 bytes magic "TERN"][4 bytes version u32 LE]
/// [4 bytes header_size u32 LE][header_size bytes JSON header]
/// [4 bytes num_layers u32 LE][num_layers x LayerMetadata JSON]
/// [packed ternary weight data, 4 weights per byte]
/// ```
///
/// See `PLAN.md` task 1.1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    pub header: ModelHeader,
    pub layers: Vec<LayerMetadata>,
    /// Packed ternary weight data (concatenation of each layer's packed blob).
    pub weights: Vec<u8>,
}

impl ModelFile {
    /// Creates a new empty model file with the given header.
    pub fn new(header: ModelHeader) -> Self {
        Self {
            header,
            layers: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Appends a layer and reserves space for its packed weights.
    pub fn add_layer(&mut self, name: String, layer_type: LayerType, shape: Vec<u32>) -> usize {
        let count = shape.iter().product::<u32>();
        let layer = LayerMetadata {
            name,
            layer_type,
            shape: shape.clone(),
            offset: self.weights.len() as u64,
            count,
            shared: false,
        };
        self.layers.push(layer);
        self.weights
            .resize(self.weights.len() + (count as usize).div_ceil(4), 0);
        self.layers.len() - 1
    }

    /// Returns the index of the layer named `name`, if present.
    pub fn layer_index(&self, name: &str) -> Option<usize> {
        self.layers.iter().position(|l| l.name == name)
    }

    /// Returns a reference to the layer named `name`, if present.
    pub fn layer(&self, name: &str) -> Option<&LayerMetadata> {
        self.layer_index(name).map(|i| &self.layers[i])
    }

    /// Returns a mutable reference to the layer named `name`, if present.
    pub fn layer_mut(&mut self, name: &str) -> Option<&mut LayerMetadata> {
        let idx = self.layer_index(name)?;
        self.layers.get_mut(idx)
    }

    /// Reads a single ternary weight from layer `layer_idx` at position
    /// `weight_idx`.  Returns `None` if the indices are out of range.
    pub fn weight_at(&self, layer_idx: usize, weight_idx: usize) -> Option<TernaryWeight> {
        let layer = self.layers.get(layer_idx)?;
        if weight_idx >= layer.count as usize {
            return None;
        }
        let byte_offset = layer.offset as usize + weight_idx / 4;
        let byte = *self.weights.get(byte_offset)?;
        let shift = ((weight_idx % 4) * 2) as u32;
        let bits = (byte >> shift) & 0b11;
        TernaryWeight::from_packed_bits(bits)
    }

    /// Writes a single ternary weight into layer `layer_idx` at position
    /// `weight_idx`.  Returns `false` if the indices are out of range.
    pub fn set_weight(
        &mut self,
        layer_idx: usize,
        weight_idx: usize,
        value: TernaryWeight,
    ) -> bool {
        let layer = match self.layers.get_mut(layer_idx) {
            Some(l) => l,
            None => return false,
        };
        if weight_idx >= layer.count as usize {
            return false;
        }
        let byte_offset = layer.offset as usize + weight_idx / 4;
        let shift = ((weight_idx % 4) * 2) as u32;
        if let Some(byte) = self.weights.get_mut(byte_offset) {
            *byte &= !(0b11 << shift);
            *byte |= value.as_packed_bits() << shift;
            true
        } else {
            false
        }
    }

    /// Serializes and writes this model file to `path`.
    pub fn save(&self, path: &std::path::Path) -> Result<(), ModelFileError> {
        let mut file = fs::File::create(path).map_err(ModelFileError::Io)?;
        file.write_all(MODEL_MAGIC).map_err(ModelFileError::Io)?;
        file.write_all(&MODEL_VERSION.to_le_bytes())
            .map_err(ModelFileError::Io)?;
        let header_json = serde_json::to_vec(&self.header).map_err(ModelFileError::Serde)?;
        file.write_all(&(header_json.len() as u32).to_le_bytes())
            .map_err(ModelFileError::Io)?;
        file.write_all(&header_json).map_err(ModelFileError::Io)?;
        let layers_json = serde_json::to_vec(&self.layers).map_err(ModelFileError::Serde)?;
        file.write_all(&(layers_json.len() as u32).to_le_bytes())
            .map_err(ModelFileError::Io)?;
        file.write_all(&layers_json).map_err(ModelFileError::Io)?;
        file.write_all(&self.weights).map_err(ModelFileError::Io)?;
        Ok(())
    }

    /// Reads a model file from `path`.
    pub fn load(path: &std::path::Path) -> Result<Self, ModelFileError> {
        let mut file = fs::File::open(path).map_err(ModelFileError::Io)?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic).map_err(ModelFileError::Io)?;
        if &magic != MODEL_MAGIC {
            return Err(ModelFileError::BadMagic);
        }
        let mut version = [0u8; 4];
        file.read_exact(&mut version).map_err(ModelFileError::Io)?;
        let version = u32::from_le_bytes(version);
        if version != MODEL_VERSION {
            return Err(ModelFileError::UnsupportedVersion(version));
        }
        let mut header_size = [0u8; 4];
        file.read_exact(&mut header_size)
            .map_err(ModelFileError::Io)?;
        let header_size = u32::from_le_bytes(header_size) as usize;
        let mut header_json = vec![0u8; header_size];
        file.read_exact(&mut header_json)
            .map_err(ModelFileError::Io)?;
        let header: ModelHeader =
            serde_json::from_slice(&header_json).map_err(ModelFileError::Serde)?;
        let mut layers_size = [0u8; 4];
        file.read_exact(&mut layers_size)
            .map_err(ModelFileError::Io)?;
        let layers_size = u32::from_le_bytes(layers_size) as usize;
        let mut layers_json = vec![0u8; layers_size];
        file.read_exact(&mut layers_json)
            .map_err(ModelFileError::Io)?;
        let layers: Vec<LayerMetadata> =
            serde_json::from_slice(&layers_json).map_err(ModelFileError::Serde)?;
        let mut weights = Vec::new();
        file.read_to_end(&mut weights).map_err(ModelFileError::Io)?;
        Ok(Self {
            header,
            layers,
            weights,
        })
    }

    /// Returns the total number of ternary weights across all layers.
    pub fn total_weights(&self) -> u32 {
        self.layers.iter().map(|l| l.count).sum()
    }

    /// Returns the model size in bytes (packed weights only).
    pub fn packed_size_bytes(&self) -> usize {
        self.weights.len()
    }
}

/// Errors produced by `ModelFile`.
#[derive(Debug, thiserror::Error)]
pub enum ModelFileError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("bad model file magic bytes")]
    BadMagic,
    #[error("unsupported model file version: {0}")]
    UnsupportedVersion(u32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary_weight_round_trips() {
        for w in [
            TernaryWeight::MinusOne,
            TernaryWeight::Zero,
            TernaryWeight::PlusOne,
        ] {
            let bits = w.as_packed_bits();
            assert_eq!(TernaryWeight::from_packed_bits(bits), Some(w));
        }
        assert_eq!(TernaryWeight::from_packed_bits(0b11), None);
    }

    #[test]
    fn pack_unpack_round_trips() {
        let weights = vec![
            TernaryWeight::MinusOne,
            TernaryWeight::Zero,
            TernaryWeight::PlusOne,
            TernaryWeight::MinusOne,
            TernaryWeight::PlusOne,
            TernaryWeight::Zero,
        ];
        let packed = TernaryWeight::pack(&weights);
        assert_eq!(packed.len(), 2); // 6 weights -> 2 bytes
        let unpacked = TernaryWeight::unpack(&packed, weights.len());
        assert_eq!(unpacked, weights);
    }

    #[test]
    fn pack_pads_to_multiple_of_four() {
        let weights = vec![TernaryWeight::PlusOne, TernaryWeight::MinusOne];
        let packed = TernaryWeight::pack(&weights);
        assert_eq!(packed.len(), 1);
        let unpacked = TernaryWeight::unpack(&packed, 2);
        assert_eq!(unpacked, weights);
    }

    #[test]
    fn model_file_save_load_round_trips() {
        let header = ModelHeader {
            model_type: "ternary-thai-llm".into(),
            vocab_size: 32_000,
            embedding_dim: 512,
            num_layers: 6,
            context_len: 2048,
            zamba2_like: true,
        };
        let mut model = ModelFile::new(header);
        let emb_idx = model.add_layer("embedding".into(), LayerType::Embedding, vec![32_000, 512]);
        let attn_idx = model.add_layer(
            "layers.0.attn_q".into(),
            LayerType::AttentionQ,
            vec![512, 512],
        );

        // Write some weights
        assert!(model.set_weight(emb_idx, 0, TernaryWeight::PlusOne));
        assert!(model.set_weight(emb_idx, 1, TernaryWeight::MinusOne));
        assert!(model.set_weight(attn_idx, 0, TernaryWeight::Zero));
        assert!(model.set_weight(attn_idx, 5, TernaryWeight::PlusOne));

        let path = std::env::temp_dir().join("ternary_test_model.bin");
        model.save(&path).unwrap();

        let loaded = ModelFile::load(&path).unwrap();
        assert_eq!(loaded.header.model_type, "ternary-thai-llm");
        assert_eq!(loaded.header.num_layers, 6);
        assert_eq!(loaded.total_weights(), 32_000 * 512 + 512 * 512);
        assert_eq!(loaded.weight_at(emb_idx, 0), Some(TernaryWeight::PlusOne));
        assert_eq!(loaded.weight_at(emb_idx, 1), Some(TernaryWeight::MinusOne));
        assert_eq!(loaded.weight_at(attn_idx, 0), Some(TernaryWeight::Zero));
        assert_eq!(loaded.weight_at(attn_idx, 5), Some(TernaryWeight::PlusOne));
        assert_eq!(
            loaded.layer("embedding").unwrap().layer_type,
            LayerType::Embedding
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn bad_magic_is_rejected() {
        let path = std::env::temp_dir().join("ternary_bad.bin");
        fs::write(&path, b"XXXX").unwrap();
        assert!(ModelFile::load(&path).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn set_weight_out_of_range_returns_false() {
        let header = ModelHeader {
            model_type: "t".into(),
            vocab_size: 10,
            embedding_dim: 4,
            num_layers: 1,
            context_len: 16,
            zamba2_like: false,
        };
        let mut model = ModelFile::new(header);
        model.add_layer("l".into(), LayerType::Other, vec![2]);
        assert!(!model.set_weight(0, 5, TernaryWeight::PlusOne));
        assert!(!model.set_weight(9, 0, TernaryWeight::PlusOne));
    }

    #[test]
    fn weight_at_out_of_range_returns_none() {
        let header = ModelHeader {
            model_type: "t".into(),
            vocab_size: 10,
            embedding_dim: 4,
            num_layers: 1,
            context_len: 16,
            zamba2_like: false,
        };
        let mut model = ModelFile::new(header);
        model.add_layer("l".into(), LayerType::Other, vec![2]);
        assert!(model.weight_at(0, 5).is_none());
        assert!(model.weight_at(9, 0).is_none());
    }
}

// 1-bit quantization: pack/unpack ternary weights into bytes, 1 weight per bit
// 1-bit can represent {-1, +1} (2 values), useful for binary / extreme quantization

/// Packs ternary weights into bytes, 1 weight per bit (1-bit quantization).
/// Weights of `Zero` are encoded as `MinusOne` (-1) in this packing scheme.
pub fn pack_1bit(weights: &[Self]) -> Vec<u8> {
    let mut out = Vec::with_capacity((weights.len() + 7) / 8);
    let _t: TernaryWeight = TernaryWeight::MinusOne;
    let mut byte: u8 = 0; let _t: TernaryWeight = TernaryWeight::MinusOne;
    let mut bit_count: u32 = 0;

    for w in weights.iter() {
        // Convert weight to bit: MinusOne=0, PlusOne=1, Zero=0
        let bit: u8 = match w {
            Self::MinusOne => 0,
            Self::PlusOne => 1,
            Self::Zero => 0,
        };
        byte |= bit << (7 - bit_count);
        bit_count += 1;
        if bit_count == 8 {
            out.push(byte);
            byte = 0;
            bit_count = 0;
        }
    }
    // Pad remaining bits with MinusOne (0)
    if bit_count > 0 {
        out.push(byte);
    }
    out
}

/// Unpacks 1-bit ternary weights from bytes.
/// 1-bit weights: 0 = -1 (MinusOne), 1 = +1 (PlusOne).
pub fn unpack_1bit(data: &[u8], count: usize) -> Vec<Self> {
    let mut out = Vec::with_capacity(count);

    for byte in data.iter() {
        if out.len() >= count { break; }
        for i in 0..8 {
            if out.len() >= count { break; }
            let bit = (byte >> (7 - i)) & 1;
            match bit {
                0 => out.push(Self::MinusOne),
                1 => out.push(Self::PlusOne),
                _ => out.push(Self::MinusOne),
            }
        }
    }
    // If fewer bits than count, pad with MinusOne
    while out.len() < count {
        out.push(Self::MinusOne);
    }
    out
}
