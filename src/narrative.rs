//! Multi-objective `ArmoRM` preference reward heads, literary dialogue speaker attribution,
//! emotion/prosody cue tagging, and psycholinguistic readability scoring.

use jero_core::{
    CalibratedPreferenceScore, K3Error, MetricDirection, ModelWeights, PerceptualMetricKind,
    QoeScorecard,
};

use crate::kernels_compat::{sigmoid_f32_stable, softmax_checked_inplace};
use crate::weights::project_named_head_logits;

/// Canonical rubric axes evaluated by [`RewardModelHead`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RewardObjective {
    /// Logical and narrative coherence.
    Coherence = 0,
    /// Stylistic and literary voice fidelity.
    LiteraryVoice = 1,
    /// Conciseness / verbosity penalty (higher calibrated score means less bloat).
    Verbosity = 2,
    /// Task helpfulness and completeness.
    Helpfulness = 3,
}

impl RewardObjective {
    /// All four canonical reward axes in fixed order.
    pub const ALL: [Self; 4] = [
        Self::Coherence,
        Self::LiteraryVoice,
        Self::Verbosity,
        Self::Helpfulness,
    ];

    /// Returns the snake-case axis identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Coherence => "coherence",
            Self::LiteraryVoice => "literary_voice",
            Self::Verbosity => "verbosity",
            Self::Helpfulness => "helpfulness",
        }
    }
}

/// Output produced by [`RewardModelHead::score_hidden`].
#[derive(Debug, Clone, PartialEq)]
pub struct RewardEvaluation {
    /// Composite gated preference score in `[0.0, 1.0]`.
    pub composite_score: f32,
    /// Raw linear objective logits `[coherence, literary_voice, verbosity, helpfulness]`.
    pub raw_objectives: [f32; 4],
    /// Normalized Mixture-of-Rewards gating weights summing to `1.0`.
    pub gate_weights: [f32; 4],
    /// Calibrated per-objective scores in `[0.0, 1.0]`.
    pub calibrated_objectives: [f32; 4],
    /// Validated [`jero_core::QoeScorecard`] containing composite and per-axis entries.
    pub scorecard: QoeScorecard,
}

/// Result of a pairwise preference comparison (`chosen` vs `rejected`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairwisePreferenceResult {
    /// Composite score of the chosen candidate.
    pub chosen_score: f32,
    /// Composite score of the rejected candidate.
    pub rejected_score: f32,
    /// Signed margin (`chosen_score - rejected_score`).
    pub margin: f32,
    /// `true` when `chosen_score > rejected_score`.
    pub chosen_preferred: bool,
}

/// `ArmoRM` / `Skywork-Reward`-compatible multi-objective gated preference scoring head.
#[derive(Debug, Clone, PartialEq)]
pub struct RewardModelHead {
    /// Input pooled encoder hidden dimension.
    pub hidden_dim: usize,
    /// 64-character hexadecimal SHA-256 digest of the reward model artifact.
    pub model_digest: String,
    /// Explicit calibration schema version identifier.
    pub calibration_version: String,
    /// Pass/fail threshold in `[0.0, 1.0]` written to [`QoeScorecard`].
    pub threshold: f32,
}

impl RewardModelHead {
    /// Creates a new [`RewardModelHead`] for the 4 canonical rubric objectives.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `hidden_dim == 0`, `model_digest` is not a
    /// 64-character hex SHA-256 digest, `calibration_version` is empty, or `threshold` is outside
    /// `[0.0, 1.0]`.
    pub fn new(
        hidden_dim: usize,
        model_digest: impl Into<String>,
        calibration_version: impl Into<String>,
        threshold: f32,
    ) -> Result<Self, K3Error> {
        let digest = model_digest.into();
        let version = calibration_version.into();
        if hidden_dim == 0 {
            return Err(narrative_err("reward_model", "hidden_dim must be > 0"));
        }
        if !jero_core::is_valid_sha256_hex(&digest) {
            return Err(narrative_err(
                "reward_model",
                "model_digest must be a 64-character hexadecimal SHA-256 digest",
            ));
        }
        if version.is_empty() {
            return Err(narrative_err(
                "reward_model",
                "calibration_version must not be empty",
            ));
        }
        if !(threshold.is_finite() && (0.0..=1.0).contains(&threshold)) {
            return Err(narrative_err(
                "reward_model",
                format!("threshold ({threshold}) must be finite in [0.0, 1.0]"),
            ));
        }
        Ok(Self {
            hidden_dim,
            model_digest: digest,
            calibration_version: version,
            threshold,
        })
    }

    /// Evaluates a pooled hidden state through `reward_objectives.weight`/`bias` (`[hidden_dim, 4]`)
    /// and `reward_gate.weight`/`bias` (`[hidden_dim, 4]`), emitting a validated [`QoeScorecard`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on dimension mismatch, missing/corrupted weights, or invalid scorecard
    /// invariants.
    pub fn score_hidden(
        &self,
        pooled_hidden: &[f32],
        subject_id: &str,
        weights: &dyn ModelWeights,
    ) -> Result<RewardEvaluation, K3Error> {
        if pooled_hidden.len() != self.hidden_dim {
            return Err(narrative_err(
                "reward_model",
                format!(
                    "pooled_hidden length {} != hidden_dim {}",
                    pooled_hidden.len(),
                    self.hidden_dim
                ),
            ));
        }
        let obj_logits = project_named_head_logits(
            weights,
            pooled_hidden,
            &[
                "reward_objectives.weight".to_owned(),
                "score.weight".to_owned(),
            ],
            &["reward_objectives.bias".to_owned(), "score.bias".to_owned()],
            "reward_objectives.weight",
            Some(4),
        )?;
        let mut gate_logits = project_named_head_logits(
            weights,
            pooled_hidden,
            &["reward_gate.weight".to_owned(), "gate.weight".to_owned()],
            &["reward_gate.bias".to_owned(), "gate.bias".to_owned()],
            "reward_gate.weight",
            Some(4),
        )?;
        softmax_checked_inplace(&mut gate_logits, "reward_gate")?;

        let raw_objectives = [obj_logits[0], obj_logits[1], obj_logits[2], obj_logits[3]];
        let gate_weights = [
            gate_logits[0],
            gate_logits[1],
            gate_logits[2],
            gate_logits[3],
        ];
        // For verbosity, negate the raw bloat logit so higher calibrated score = better quality.
        let calibrated_objectives = [
            sigmoid_f32_stable(raw_objectives[0]),
            sigmoid_f32_stable(raw_objectives[1]),
            sigmoid_f32_stable(-raw_objectives[2]),
            sigmoid_f32_stable(raw_objectives[3]),
        ];

        let mut composite = 0.0_f64;
        let mut scores = Vec::with_capacity(4);
        for (idx, obj) in RewardObjective::ALL.iter().enumerate() {
            composite += f64::from(gate_weights[idx]) * f64::from(calibrated_objectives[idx]);
            scores.push(CalibratedPreferenceScore {
                axis: obj.as_str().to_owned(),
                metric: PerceptualMetricKind::ArmoRm,
                direction: MetricDirection::HigherIsBetter,
                raw_value: raw_objectives[idx],
                calibrated_score: calibrated_objectives[idx],
                model_digest: self.model_digest.clone(),
            });
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "convex combination of [0, 1] values lies in [0, 1]"
        )]
        let composite_score = composite.clamp(0.0, 1.0) as f32;
        let scorecard = QoeScorecard {
            subject_id: subject_id.to_owned(),
            scores,
            aggregate_score: composite_score,
            threshold: self.threshold,
            calibration_version: self.calibration_version.clone(),
            passed: composite_score >= self.threshold,
        };
        scorecard.validate()?;

        Ok(RewardEvaluation {
            composite_score,
            raw_objectives,
            gate_weights,
            calibrated_objectives,
            scorecard,
        })
    }

    /// Evaluates a pairwise preference comparison between `chosen_hidden` and `rejected_hidden`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if either forward evaluation fails.
    pub fn rank_pair(
        &self,
        chosen_hidden: &[f32],
        rejected_hidden: &[f32],
        weights: &dyn ModelWeights,
    ) -> Result<PairwisePreferenceResult, K3Error> {
        let chosen = self.score_hidden(chosen_hidden, "chosen", weights)?;
        let rejected = self.score_hidden(rejected_hidden, "rejected", weights)?;
        let margin = chosen.composite_score - rejected.composite_score;
        Ok(PairwisePreferenceResult {
            chosen_score: chosen.composite_score,
            rejected_score: rejected.composite_score,
            margin,
            chosen_preferred: margin > 0.0,
        })
    }

    /// Evaluates a batch of `(chosen, rejected)` pooled embedding pairs deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if any pair fails evaluation.
    pub fn rank_batch(
        &self,
        pairs: &[(&[f32], &[f32])],
        weights: &dyn ModelWeights,
    ) -> Result<Vec<PairwisePreferenceResult>, K3Error> {
        let mut results = Vec::with_capacity(pairs.len());
        for &(chosen, rejected) in pairs {
            results.push(self.rank_pair(chosen, rejected, weights)?);
        }
        Ok(results)
    }
}

/// UTF-8-anchored narrative or quoted dialogue span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DialogueSpan {
    /// Inclusive UTF-8 character offset.
    pub char_start: u32,
    /// Exclusive UTF-8 character offset.
    pub char_end: u32,
    /// Inclusive UTF-8 byte offset.
    pub byte_start: u32,
    /// Exclusive UTF-8 byte offset.
    pub byte_end: u32,
    /// Nesting depth (`0` = narration, `>= 1` = inside quotes).
    pub quote_depth: u32,
    /// `true` when this span contains quoted dialogue.
    pub is_dialogue: bool,
}

/// Segments narrative text into narrator and quoted dialogue spans (supporting straight `"`, curly
/// `“...”`, and nested quotes) with exact UTF-8 byte and character offsets.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if byte/char offsets overflow `u32`.
#[expect(
    clippy::too_many_lines,
    reason = "dialogue span segmentation handles straight, curly, and nested quotes with exact UTF-8 byte/char offsets"
)]
pub fn segment_dialogue_spans(text: &str) -> Result<Vec<DialogueSpan>, K3Error> {
    let mut spans = Vec::new();
    let mut depth = 0_u32;
    let mut in_straight_double = false;
    let mut cur_byte_start = 0_usize;
    let mut cur_char_start = 0_usize;
    let mut char_idx = 0_usize;

    let push_span = |out: &mut Vec<DialogueSpan>,
                     b_start: usize,
                     b_end: usize,
                     c_start: usize,
                     c_end: usize,
                     d: u32|
     -> Result<(), K3Error> {
        if b_start == b_end {
            return Ok(());
        }
        out.push(DialogueSpan {
            char_start: u32::try_from(c_start)
                .map_err(|_| narrative_err("dialogue_span", "char_start overflows u32"))?,
            char_end: u32::try_from(c_end)
                .map_err(|_| narrative_err("dialogue_span", "char_end overflows u32"))?,
            byte_start: u32::try_from(b_start)
                .map_err(|_| narrative_err("dialogue_span", "byte_start overflows u32"))?,
            byte_end: u32::try_from(b_end)
                .map_err(|_| narrative_err("dialogue_span", "byte_end overflows u32"))?,
            quote_depth: d,
            is_dialogue: d > 0,
        });
        Ok(())
    };

    for (byte_idx, ch) in text.char_indices() {
        let next_byte = byte_idx + ch.len_utf8();
        match ch {
            '"' => {
                if in_straight_double {
                    push_span(
                        &mut spans,
                        cur_byte_start,
                        next_byte,
                        cur_char_start,
                        char_idx + 1,
                        depth,
                    )?;
                    in_straight_double = false;
                    depth = depth.saturating_sub(1);
                    cur_byte_start = next_byte;
                    cur_char_start = char_idx + 1;
                } else {
                    push_span(
                        &mut spans,
                        cur_byte_start,
                        byte_idx,
                        cur_char_start,
                        char_idx,
                        depth,
                    )?;
                    in_straight_double = true;
                    depth = depth.saturating_add(1);
                    cur_byte_start = byte_idx;
                    cur_char_start = char_idx;
                }
            }
            '\u{201C}' | '\u{2018}' => {
                push_span(
                    &mut spans,
                    cur_byte_start,
                    byte_idx,
                    cur_char_start,
                    char_idx,
                    depth,
                )?;
                depth = depth.saturating_add(1);
                cur_byte_start = byte_idx;
                cur_char_start = char_idx;
            }
            '\u{201D}' | '\u{2019}' if depth > 0 => {
                push_span(
                    &mut spans,
                    cur_byte_start,
                    next_byte,
                    cur_char_start,
                    char_idx + 1,
                    depth,
                )?;
                depth = depth.saturating_sub(1);
                cur_byte_start = next_byte;
                cur_char_start = char_idx + 1;
            }
            _ => {}
        }
        char_idx += 1;
    }

    push_span(
        &mut spans,
        cur_byte_start,
        text.len(),
        cur_char_start,
        char_idx,
        depth,
    )?;
    Ok(spans)
}

/// Speaker attribution result for a single [`DialogueSpan`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerAttribution {
    /// Source UTF-8 dialogue or narrator span.
    pub span: DialogueSpan,
    /// Assigned cast character ID (or `narrator_id` on fallback).
    pub speaker_id: u32,
    /// `true` when narration or low confidence triggered the explicit narrator fallback.
    pub is_narrator_fallback: bool,
    /// Winning class confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Full calibrated softmax probability vector over cast IDs.
    pub probabilities: Vec<f32>,
}

/// Literary dialogue speaker-attribution classifier with explicit narrator confidence fallback.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerAttributionHead {
    /// Pooled span hidden dimension.
    pub hidden_dim: usize,
    /// Number of candidate cast speakers (including narrator).
    pub num_speakers: usize,
    /// Canonical narrator speaker ID (`< num_speakers`).
    pub narrator_id: u32,
    /// Minimum attribution confidence required before falling back to `narrator_id`.
    pub min_confidence: f32,
}

impl SpeakerAttributionHead {
    /// Constructs a validated [`SpeakerAttributionHead`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, narrator ID, or threshold.
    pub fn new(
        hidden_dim: usize,
        num_speakers: usize,
        narrator_id: u32,
        min_confidence: f32,
    ) -> Result<Self, K3Error> {
        if hidden_dim == 0 || num_speakers == 0 {
            return Err(narrative_err(
                "speaker_attribution",
                "hidden_dim and num_speakers must be > 0",
            ));
        }
        if (narrator_id as usize) >= num_speakers {
            return Err(narrative_err(
                "speaker_attribution",
                format!("narrator_id {narrator_id} >= num_speakers {num_speakers}"),
            ));
        }
        if !(min_confidence.is_finite() && (0.0..=1.0).contains(&min_confidence)) {
            return Err(narrative_err(
                "speaker_attribution",
                "min_confidence must be finite in [0.0, 1.0]",
            ));
        }
        Ok(Self {
            hidden_dim,
            num_speakers,
            narrator_id,
            min_confidence,
        })
    }

    /// Attributes `span` using `span_hidden` projected through `speaker_classifier.weight`/`bias`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on missing/mismatched tensors or non-finite logits.
    pub fn attribute_span(
        &self,
        span: DialogueSpan,
        span_hidden: &[f32],
        weights: &dyn ModelWeights,
    ) -> Result<SpeakerAttribution, K3Error> {
        if !span.is_dialogue {
            let mut probs = vec![0.0_f32; self.num_speakers];
            probs[self.narrator_id as usize] = 1.0;
            return Ok(SpeakerAttribution {
                span,
                speaker_id: self.narrator_id,
                is_narrator_fallback: true,
                confidence: 1.0,
                probabilities: probs,
            });
        }
        let mut probs = project_named_head_logits(
            weights,
            span_hidden,
            &["speaker_classifier.weight".to_owned()],
            &["speaker_classifier.bias".to_owned()],
            "speaker_classifier.weight",
            Some(self.num_speakers),
        )?;
        softmax_checked_inplace(&mut probs, "speaker_classifier")?;
        let mut best_id = 0_u32;
        let mut best_prob = probs[0];
        for (idx, &p) in probs.iter().enumerate().skip(1) {
            if p > best_prob {
                best_prob = p;
                best_id = u32::try_from(idx).map_err(|_| {
                    narrative_err("speaker_attribution", "speaker ID overflows u32")
                })?;
            }
        }
        let fallback = best_prob < self.min_confidence;
        Ok(SpeakerAttribution {
            span,
            speaker_id: if fallback { self.narrator_id } else { best_id },
            is_narrator_fallback: fallback,
            confidence: best_prob,
            probabilities: probs,
        })
    }
}

/// Canonical emotion and pacing prosody cues for expressive audiobook synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ProsodyCueKind {
    /// Neutral narration.
    Neutral = 0,
    /// Calm, measured delivery.
    Calm = 1,
    /// Tense, heightened delivery.
    Tense = 2,
    /// Joyful, bright tone.
    Joyful = 3,
    /// Sorrowful, restrained tone.
    Sorrowful = 4,
    /// Whispered / hushed delivery.
    Whispered = 5,
    /// Urgent, brisk pacing.
    Urgent = 6,
    /// Exclaimed / emphatic delivery.
    Exclaimed = 7,
}

impl ProsodyCueKind {
    /// All 8 canonical prosody cue classes.
    pub const ALL: [Self; 8] = [
        Self::Neutral,
        Self::Calm,
        Self::Tense,
        Self::Joyful,
        Self::Sorrowful,
        Self::Whispered,
        Self::Urgent,
        Self::Exclaimed,
    ];

    /// Suggested speaking rate multiplier associated with this cue.
    #[must_use]
    pub const fn default_pace_multiplier(self) -> f32 {
        match self {
            Self::Neutral => 1.0,
            Self::Calm | Self::Whispered => 0.92,
            Self::Sorrowful => 0.85,
            Self::Tense | Self::Joyful => 1.05,
            Self::Exclaimed => 1.10,
            Self::Urgent => 1.20,
        }
    }
}

/// Emotion/prosody cue anchored to exact UTF-8 byte offsets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProsodyCueSpan {
    /// Inclusive UTF-8 byte offset.
    pub byte_start: u32,
    /// Exclusive UTF-8 byte offset.
    pub byte_end: u32,
    /// Predicted emotion/prosody cue.
    pub cue: ProsodyCueKind,
    /// Softmax confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Speaking rate multiplier derived from `cue`.
    pub pace_multiplier: f32,
}

/// Emotion and pacing prosody cue tagger backed by `prosody_classifier.weight`/`bias` (`[hidden, 8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmotionProsodyTagger {
    /// Input span hidden dimension.
    pub hidden_dim: usize,
}

impl EmotionProsodyTagger {
    /// Predicts an emotion/prosody cue aligned to `[byte_start..byte_end)`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid byte range, missing/mismatched tensors, or non-finite logits.
    pub fn tag_span(
        &self,
        byte_start: u32,
        byte_end: u32,
        span_hidden: &[f32],
        weights: &dyn ModelWeights,
    ) -> Result<ProsodyCueSpan, K3Error> {
        if byte_start > byte_end {
            return Err(narrative_err(
                "prosody_tagger",
                format!("byte_start {byte_start} > byte_end {byte_end}"),
            ));
        }
        if span_hidden.len() != self.hidden_dim {
            return Err(narrative_err(
                "prosody_tagger",
                format!(
                    "span_hidden len {} != hidden_dim {}",
                    span_hidden.len(),
                    self.hidden_dim
                ),
            ));
        }
        let mut probs = project_named_head_logits(
            weights,
            span_hidden,
            &["prosody_classifier.weight".to_owned()],
            &["prosody_classifier.bias".to_owned()],
            "prosody_classifier.weight",
            Some(ProsodyCueKind::ALL.len()),
        )?;
        softmax_checked_inplace(&mut probs, "prosody_classifier")?;
        let mut best_idx = 0_usize;
        let mut best_prob = probs[0];
        for (idx, &p) in probs.iter().enumerate().skip(1) {
            if p > best_prob {
                best_prob = p;
                best_idx = idx;
            }
        }
        let cue = ProsodyCueKind::ALL[best_idx];
        Ok(ProsodyCueSpan {
            byte_start,
            byte_end,
            cue,
            confidence: best_prob,
            pace_multiplier: cue.default_pace_multiplier(),
        })
    }
}

/// Psycholinguistic reading-level band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadabilityBand {
    /// Grade level `< 6.0`.
    Elementary,
    /// Grade level `6.0..9.0`.
    MiddleSchool,
    /// Grade level `9.0..12.0`.
    HighSchool,
    /// Grade level `12.0..16.0`.
    Collegiate,
    /// Grade level `>= 16.0`.
    Advanced,
}

/// Psycholinguistic readability score output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadabilityScore {
    /// Flesch-Kincaid-style reading grade level (`>= 0.0`).
    pub grade_level: f32,
    /// Ratio of lexical content words (`>= 4` chars) to total words in `[0.0, 1.0]`.
    pub lexical_density: f32,
    /// Mean words per sentence.
    pub avg_sentence_words: f32,
    /// Mean estimated syllables per word.
    pub avg_word_syllables: f32,
    /// Discrete complexity grade band.
    pub complexity_band: ReadabilityBand,
    /// Optional neural calibration score from `readability_head.weight`.
    pub neural_score: Option<f32>,
}

/// Computes a deterministic, monotonic psycholinguistic readability score for `text`.
///
/// Optionally applies a learned scalar head `readability_head.weight` (`[hidden_dim, 1]`) when
/// both `pooled_hidden` and `weights` are supplied.
///
/// # Errors
///
/// Returns [`K3Error`] if `text` contains no alphanumeric words or if an optional neural head
/// fails strict shape/finiteness validation.
pub fn score_readability(
    text: &str,
    pooled_hidden: Option<&[f32]>,
    weights: Option<&dyn ModelWeights>,
) -> Result<ReadabilityScore, K3Error> {
    let words: Vec<&str> = text
        .split_whitespace()
        .filter(|w| w.chars().any(char::is_alphanumeric))
        .collect();
    if words.is_empty() {
        return Err(narrative_err(
            "readability",
            "text must contain at least one alphanumeric word",
        ));
    }
    let sentence_count = text
        .chars()
        .filter(|&c| matches!(c, '.' | '!' | '?'))
        .count()
        .max(1);
    let mut total_syllables = 0_usize;
    let mut content_words = 0_usize;
    for w in &words {
        let alpha_len = w.chars().filter(|c| c.is_alphabetic()).count();
        if alpha_len >= 4 {
            content_words += 1;
        }
        total_syllables += estimate_syllables(w);
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "document word and syllable counts fit cleanly in f32"
    )]
    let (word_count_f, sent_count_f, syll_f, content_f) = (
        words.len() as f32,
        sentence_count as f32,
        total_syllables as f32,
        content_words as f32,
    );
    let avg_sentence_words = word_count_f / sent_count_f;
    let avg_word_syllables = syll_f / word_count_f;
    let lexical_density = (content_f / word_count_f).clamp(0.0, 1.0);
    let grade_level =
        (0.39_f32 * avg_sentence_words + 11.8_f32 * avg_word_syllables - 15.59_f32).max(0.0);
    let complexity_band = if grade_level < 6.0 {
        ReadabilityBand::Elementary
    } else if grade_level < 9.0 {
        ReadabilityBand::MiddleSchool
    } else if grade_level < 12.0 {
        ReadabilityBand::HighSchool
    } else if grade_level < 16.0 {
        ReadabilityBand::Collegiate
    } else {
        ReadabilityBand::Advanced
    };

    let neural_score = match (pooled_hidden, weights) {
        (Some(hidden), Some(w)) => {
            let out = project_named_head_logits(
                w,
                hidden,
                &["readability_head.weight".to_owned()],
                &["readability_head.bias".to_owned()],
                "readability_head.weight",
                Some(1),
            )?;
            Some(out[0])
        }
        _ => None,
    };

    Ok(ReadabilityScore {
        grade_level,
        lexical_density,
        avg_sentence_words,
        avg_word_syllables,
        complexity_band,
        neural_score,
    })
}

fn estimate_syllables(word: &str) -> usize {
    let mut count = 0_usize;
    let mut prev_vowel = false;
    for ch in word.chars() {
        let lower = ch.to_ascii_lowercase();
        let is_vowel = matches!(lower, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
        if is_vowel && !prev_vowel {
            count += 1;
        }
        prev_vowel = is_vowel;
    }
    let trimmed = word.trim_end_matches(|c: char| !c.is_alphabetic());
    if count > 1 && trimmed.ends_with('e') {
        count -= 1;
    }
    count.max(1)
}

fn narrative_err(name: &str, reason: impl Into<String>) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: name.to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.into(),
    }
}
