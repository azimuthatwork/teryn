//! Component B - inference runtime core.
//!
//! Phase 2 implements the memory-mapped model loader (task 2.1), the forward
//! pass over zamba2-like layers (task 2.2), the KV cache (task 2.2) and
//! sampling (task 2.3).  This skeleton wires those pieces together with a
//! deterministic end-to-end entry point.

use std::fmt;

use ternary_model::TernaryWeight;
use tokenizer::Tokenizer;

/// Generation parameters used by `generate`.
#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 32,
            temperature: 1.0,
            top_k: None,
            top_p: None,
        }
    }
}

/// A loaded model, ready for inference.
///
/// Phase 2 replaces this stub (task 2.1) with the real memory-mapped ternary
/// weight loader and layer graph from `crates/ternary-model`.
pub struct Model {
    /// Human-readable model name / id.
    pub name: String,
}

/// Deterministic placeholder forward pass.
///
/// Phase 2 implements the real forward pass over zamba2-like layers with KV
/// cache and sampling.  Until then, this function returns the prompt tokens
/// decoded back, echoing the input so the whole path
/// `encode -> generate -> decode` is exercised end-to-end (task 2.4).
pub fn generate<T: Tokenizer>(
    _model: &Model,
    tokenizer: &T,
    prompt: &str,
    params: &GenerationParams,
) -> Result<String, GenerateError<T::Error>> {
    // Phase 2 does the real work here: run the forward pass over
    // zamba2-like layers, sample tokens one by one with KV cache,
    // stop at `max_tokens` or stop tokens.
    let input_ids = tokenizer.encode(prompt).map_err(GenerateError::Tokenizer)?;

    // Keep the ternary weight crate linked into this path; Phase 2 replaces
    // this with the real forward pass over the loaded weights.
    let _ = TernaryWeight::Zero;

    let out_ids = input_ids
        .into_iter()
        .take(params.max_tokens)
        .collect::<Vec<_>>();
    tokenizer.decode(&out_ids).map_err(GenerateError::Tokenizer)
}

/// Errors returned by `generate`.
#[derive(Debug)]
pub enum GenerateError<T> {
    /// An error from the tokenizer.
    Tokenizer(T),
    /// Internal runtime error.  Reserved for Phase 2 (sampling, KV cache).
    Internal(String),
}

impl<T: fmt::Display> fmt::Display for GenerateError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tokenizer(e) => write!(f, "tokenizer: {e}"),
            Self::Internal(e) => write!(f, "internal: {e}"),
        }
    }
}

impl<T: std::error::Error + 'static> std::error::Error for GenerateError<T> {}

#[allow(dead_code)]
struct CharTokenizer;

impl Tokenizer for CharTokenizer {
    type Error = std::convert::Infallible;

    fn encode(&self, text: &str) -> Result<Vec<u32>, Self::Error> {
        Ok(text.chars().map(|c| c as u32).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, Self::Error> {
        Ok(tokens.iter().filter_map(|&t| char::from_u32(t)).collect())
    }

    fn vocab_size(&self) -> usize {
        0x11_0000
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_echoes_prompt_through_char_tokenizer() {
        let model = Model {
            name: "stub".into(),
        };
        let params = GenerationParams {
            max_tokens: 4,
            ..Default::default()
        };
        let text = "ternary engine";
        let out = generate(&model, &CharTokenizer, text, &params).unwrap();
        // The placeholder echoes the prompt, capped at `max_tokens` (4 here).
        assert_eq!(out, "tern");
    }
}
