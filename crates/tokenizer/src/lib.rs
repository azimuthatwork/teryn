//! Tokenizer for the Ternary Engine.
//!
//! Phase 1 trains a Thai-capable tokenizer here (task 1.3).  Thai script has
//! no inter-word spaces, so segmentation matters — see `PLAN.md`, Component A.
//! This skeleton seeds the public surface the runtime will consume.

/// A tokenizer: encodes text into token ids and decodes them back.
///
/// Implementations may be byte-level, BPE/SentencePiece-style, or
/// Thai-specific; the runtime only depends on this trait.
pub trait Tokenizer {
    /// Error type produced by encoding/decoding.
    type Error;

    /// Encodes `text` into a sequence of token ids.
    fn encode(&self, text: &str) -> Result<Vec<u32>, Self::Error>;

    /// Decodes token ids back into text.
    fn decode(&self, tokens: &[u32]) -> Result<String, Self::Error>;

    /// Returns the vocabulary size (number of distinct token ids).
    fn vocab_size(&self) -> usize;
}

/// Placeholder identity tokenizer used until the Phase 1 Thai tokenizer lands
/// (task 1.3).  Produces one token per Unicode character.
///
/// This exists so the runtime (task 2.4) can be built and tested against a
/// working `Tokenizer` before the real one is ready.
#[allow(dead_code)]
pub struct CharTokenizer;

impl Tokenizer for CharTokenizer {
    type Error = std::convert::Infallible;

    fn encode(&self, text: &str) -> Result<Vec<u32>, Self::Error> {
        Ok(text.chars().map(|c| c as u32).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, Self::Error> {
        Ok(tokens.iter().filter_map(|&t| char::from_u32(t)).collect())
    }

    fn vocab_size(&self) -> usize {
        0x11_0000 // full Unicode code point range
    }
}

/// Returns true if `c` is a Thai script character.
///
/// Thai script occupies Unicode block U+0E00–U+0E7F:
/// - U+0E01–U+0E2E: Thai consonants (เสียงพยัญชนะ)
/// - U+0E2F: PAIYANNOI (ฯ)
/// - U+0E30–U+0E3A: Thai vowels and tone marks (สระและวรรณยุกต์)
/// - U+0E3F: Thai currency symbol (฿)
/// - U+0E40–U+0E44: Thai vowels (สระ)
/// - U+0E45: LAKKHANGYAO (ๅ)
/// - U+0E46: MAIYAMOK (ๆ)
/// - U+0E47–U+0E4E: Thai tone/punctuation marks
/// - U+0E4F: FONGMAN (๏)
/// - U+0E50–U+0E59: Thai digits (๐-๙)
pub fn is_thai_char(c: char) -> bool {
    matches!(c, '\u{0E01}'..='\u{0E5B}')
}

/// Returns true if `c` is a Thai combining mark (vowel or tone mark that
/// attaches to a preceding consonant).
///
/// These characters should never start a new "word" during segmentation;
/// they always belong to the preceding syllable.
pub fn is_thai_combining_mark(c: char) -> bool {
    matches!(c, '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}')
}

/// Splits `text` into segments, grouping Thai characters into words using a
/// simple heuristic: a new word starts at a Thai consonant (non-combining
/// character), while combining marks stay attached to the previous segment.
/// Non-Thai characters (spaces, punctuation, Latin) are each their own
/// segment unless adjacent to each other.
///
/// This is a placeholder heuristic for the Phase 1 tokenizer skeleton
/// (task 1.3).  A real Thai tokenizer trained on Thai corpora (BPE or
/// SentencePiece with Thai-aware pre-tokenization) replaces this.
pub fn segment_thai(text: &str) -> Vec<String> {
    let mut segments: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_is_thai = false;
    let mut current_is_space = false;

    for c in text.chars() {
        let is_thai = is_thai_char(c);
        let is_combining = is_thai_combining_mark(c);
        let is_space = c.is_whitespace();

        let should_break = if current.is_empty() {
            false
        } else if is_combining {
            // Combining marks always stay attached to the previous segment.
            false
        } else if current_is_thai && is_thai && !is_combining {
            // New Thai consonant starts a new segment.
            true
        } else if current_is_space != is_space {
            // Transition between space and non-space.
            true
        } else if !current_is_thai && is_thai {
            // Transition from non-Thai to Thai.
            true
        } else if current_is_thai && !is_thai && !is_space {
            // Transition from Thai to non-Thai.
            true
        } else {
            // Continuation of the current segment type.
            false
        };

        if should_break {
            segments.push(std::mem::take(&mut current));
        }
        current.push(c);
        current_is_thai = is_thai;
        current_is_space = is_space;
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

/// A Thai-aware word-segmenting tokenizer skeleton.
///
/// Uses `segment_thai` to split text into word-like segments, then assigns
/// each distinct segment a token id from a fixed-size vocabulary.  This is a
/// placeholder for task 1.3; the real tokenizer will be trained on Thai
/// corpora.
#[derive(Debug, Clone)]
pub struct ThaiTokenizer {
    /// Maximum vocabulary size (reserved token id space).
    pub max_vocab_size: u32,
}

impl Default for ThaiTokenizer {
    fn default() -> Self {
        Self {
            max_vocab_size: 32_000,
        }
    }
}

impl ThaiTokenizer {
    /// Creates a new `ThaiTokenizer` with the given maximum vocabulary size.
    pub fn new(max_vocab_size: u32) -> Self {
        Self { max_vocab_size }
    }

    /// Hashes a segment into a stable token id in `[0, max_vocab_size)`.
    ///
    /// This is a placeholder mapping; the trained tokenizer (task 1.3) will
    /// use a learned vocabulary instead of a hash.
    fn token_for_segment(&self, segment: &str) -> u32 {
        let mut hash: u32 = 5381;
        for b in segment.as_bytes() {
            hash = hash.wrapping_mul(33).wrapping_add(*b as u32);
        }
        hash % self.max_vocab_size
    }
}

impl Tokenizer for ThaiTokenizer {
    type Error = std::convert::Infallible;

    fn encode(&self, text: &str) -> Result<Vec<u32>, Self::Error> {
        Ok(segment_thai(text)
            .iter()
            .map(|seg| self.token_for_segment(seg))
            .collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, Self::Error> {
        // The hash-based placeholder cannot invert; return token count as a
        // stand-in until the trained vocabulary (task 1.3) replaces this.
        Ok(tokens
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(" "))
    }

    fn vocab_size(&self) -> usize {
        self.max_vocab_size as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_tokenizer_round_trips() {
        let text = "hello world";
        let tokens = CharTokenizer.encode(text).unwrap();
        assert_eq!(CharTokenizer.decode(&tokens).unwrap(), text);
    }

    #[test]
    fn is_thai_char_detects_thai_range() {
        assert!(is_thai_char('ก')); // U+0E01
        assert!(is_thai_char('ำ')); // U+0E33
        assert!(is_thai_char('๙')); // U+0E59
        assert!(!is_thai_char('a'));
        assert!(!is_thai_char(' '));
    }

    #[test]
    fn is_thai_combining_mark_detects_marks() {
        assert!(is_thai_combining_mark('\u{0E31}')); // MAI HAN-AKAT
        assert!(is_thai_combining_mark('\u{0E48}')); // MAI EK (tone)
        assert!(!is_thai_combining_mark('ก'));
    }

    #[test]
    fn segment_thai_splits_on_consonant_boundaries() {
        // "สวัสดี" should produce at least two segments (สะ-วัด-ดี pattern).
        let segments = segment_thai("สวัสดี");
        assert!(!segments.is_empty());
        // Each segment should be non-empty and contain Thai characters only.
        for seg in &segments {
            assert!(!seg.is_empty());
            assert!(
                seg.chars().all(is_thai_char),
                "segment {seg:?} is not all Thai"
            );
        }
    }

    #[test]
    fn segment_thai_separates_thai_from_latin() {
        let segments = segment_thai("สวัสดีhello");
        assert!(segments.len() >= 2);
        assert!(segments.iter().any(|s| s.chars().all(is_thai_char)));
        assert!(segments.iter().any(|s| s.chars().any(|c| c.is_ascii())));
    }

    #[test]
    fn segment_thai_handles_mixed_text_with_spaces() {
        let segments = segment_thai("สวัสดี ครับ hello");
        assert!(segments.len() >= 4); // at least: Thai words + spaces + latin
    }

    #[test]
    fn thai_tokenizer_encodes_to_valid_range() {
        let tok = ThaiTokenizer::new(1000);
        let tokens = tok.encode("สวัสดีครับ").unwrap();
        assert!(!tokens.is_empty());
        for t in &tokens {
            assert!(*t < 1000);
        }
        assert_eq!(tok.vocab_size(), 1000);
    }

    #[test]
    fn thai_tokenizer_is_deterministic() {
        let tok = ThaiTokenizer::new(500);
        let a = tok.encode("ทดสอบ").unwrap();
        let b = tok.encode("ทดสอบ").unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn thai_tokenizer_different_segments_differ() {
        // Two very different segments should almost surely map to different
        // token ids with a large vocabulary.
        let tok = ThaiTokenizer::default();
        let a = tok.encode("ทดสอบ").unwrap();
        let b = tok.encode("hello").unwrap();
        assert_ne!(a, b);
    }
}
