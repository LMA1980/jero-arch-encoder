//! Token-level BIO classification (NER/PII) and extractive question-answering span recipes.
//!
//! Exposes [`EncoderBackbone`] for reusing unpooled `[seq_len, hidden_dim]` hidden states across
//! `BERT`, `ModernBERT`, `Nomic-BERT`, `BGE`, `Jina-BERT`, and `DeBERTa-v3` without altering
//! pooled embedding or classification APIs.

use core::ops::Range;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, ModelMetadata, ModelWeights, QuantType,
    SafeTensorsFile, TokenClassLogits,
};

use crate::deberta::{DEBERTA_NORM_EPS, DebertaV3Recipe};
use crate::kernels_compat::softmax_checked_inplace;
use crate::modernbert::ModernBertRecipe;
use crate::weights::{
    classifier_bias_candidates, classifier_head_candidates, project_sequence_head_logits,
    qa_bias_candidates, qa_head_candidates,
};

/// Unified zero-KV encoder backbone supporting unpooled sequence state extraction.
#[derive(Debug, Clone, PartialEq)]
pub enum EncoderBackbone {
    /// `BERT` / `ModernBERT` / `Nomic-BERT` / `BGE` / `Jina-BERT` encoder backbone.
    ModernBert(ModernBertRecipe),
    /// `DeBERTa-v3` disentangled-attention encoder backbone.
    DebertaV3(DebertaV3Recipe),
}

impl EncoderBackbone {
    /// Resolves an [`EncoderBackbone`] from `arch` and optional [`ModelMetadata`].
    #[must_use]
    pub fn from_metadata(arch: &str, metadata: Option<&ModelMetadata>) -> Option<Self> {
        match arch {
            "deberta-v3" => Some(Self::DebertaV3(DebertaV3Recipe::from_metadata(metadata))),
            _ => ModernBertRecipe::from_metadata(arch, metadata).map(Self::ModernBert),
        }
    }

    /// Returns the canonical backbone architecture identifier.
    #[must_use]
    pub const fn architecture_id(&self) -> &'static str {
        match self {
            Self::ModernBert(r) => r.architecture,
            Self::DebertaV3(_) => "deberta-v3",
        }
    }

    /// Returns the backbone hidden dimension.
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        match self {
            Self::ModernBert(r) => r.hidden_dim,
            Self::DebertaV3(r) => r.hidden_dim,
        }
    }

    /// Returns the backbone normalization epsilon.
    #[must_use]
    pub const fn norm_eps(&self) -> f32 {
        match self {
            Self::ModernBert(r) => r.norm_eps,
            Self::DebertaV3(_) => DEBERTA_NORM_EPS,
        }
    }

    /// Returns `true` when this backbone uses `DeBERTa-v3` `GELU` context pooling.
    #[must_use]
    pub const fn is_deberta(&self) -> bool {
        matches!(self, Self::DebertaV3(_))
    }

    /// Returns whether the underlying backbone supports `quant`.
    #[must_use]
    pub fn supports_quant(&self, quant: QuantType) -> bool {
        match self {
            Self::ModernBert(r) => r.supports_quant(quant),
            Self::DebertaV3(r) => r.supports_quant(quant),
        }
    }

    /// Encodes `tokens` into unpooled `[tokens.len() * hidden_dim]` hidden states.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on empty input, context overflow, missing/corrupted tensors, or shape
    /// mismatches.
    pub fn encode_sequence(
        &self,
        tokens: &[u32],
        segment_ids: Option<&[u32]>,
        n_ctx: usize,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        match self {
            Self::ModernBert(r) => r.encode_sequence(tokens, segment_ids, n_ctx, weights),
            Self::DebertaV3(r) => r.encode_sequence(tokens, segment_ids, n_ctx, weights),
        }
    }
}

/// UTF-8 character offset metadata for a single tokenizer subword token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan {
    /// Inclusive UTF-8 character offset in the source text.
    pub char_start: u32,
    /// Exclusive UTF-8 character offset in the source text.
    pub char_end: u32,
    /// `true` when the token is a WordPiece/subword continuation of the previous token.
    pub is_continuation: bool,
    /// `true` for special boundary or padding tokens (`[CLS]`, `[SEP]`, `[PAD]`).
    pub is_special: bool,
}

/// Merged contiguous BIO entity or PII span anchored to UTF-8 character and byte offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct EntitySpan {
    /// Entity type name with the `B-` / `I-` prefix stripped (e.g. `"PER"`, `"EMAIL"`).
    pub entity_type: String,
    /// Inclusive starting UTF-8 character offset.
    pub char_start: u32,
    /// Exclusive ending UTF-8 character offset.
    pub char_end: u32,
    /// Inclusive starting UTF-8 byte offset.
    pub byte_start: u32,
    /// Exclusive ending UTF-8 byte offset.
    pub byte_end: u32,
    /// Extracted UTF-8 surface text slice.
    pub text: String,
    /// Label ID of the span's opening token.
    pub label_id: u32,
    /// Mean softmax confidence across constituent tokens in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Output produced by [`TokenClassificationRecipe::classify_tokens`].
#[derive(Debug, Clone, PartialEq)]
pub struct TokenClassificationOutput {
    /// Number of input tokens (`seq_len`).
    pub token_count: u32,
    /// Number of classification labels per token.
    pub num_labels: u32,
    /// Flattened `[token_count, num_labels]` raw logits.
    pub logits: Vec<f32>,
    /// Flattened `[token_count, num_labels]` calibrated softmax probabilities.
    pub probabilities: Vec<f32>,
    /// Per-token argmax label IDs (`len == token_count`).
    pub predicted_label_ids: Vec<u32>,
    /// Merged contiguous BIO entity spans.
    pub entities: Vec<EntitySpan>,
}

impl TokenClassificationOutput {
    /// Exposes the raw logits as a validated [`jero_core::TokenClassLogits`] view.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions or logits fail validation.
    pub fn as_token_class_logits(&self) -> Result<TokenClassLogits<'_>, K3Error> {
        TokenClassLogits::new(self.token_count, self.num_labels, &self.logits)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BioTag<'a> {
    Outside,
    Begin(&'a str),
    Inside(&'a str),
}

fn parse_bio_tag(label: &str) -> BioTag<'_> {
    if let Some(rest) = label.strip_prefix("B-")
        && !rest.is_empty()
    {
        return BioTag::Begin(rest);
    }
    if let Some(rest) = label.strip_prefix("I-")
        && !rest.is_empty()
    {
        return BioTag::Inside(rest);
    }
    BioTag::Outside
}

fn char_to_byte_table(text: &str) -> Vec<usize> {
    let mut table = Vec::with_capacity(text.chars().count() + 1);
    for (byte_idx, _) in text.char_indices() {
        table.push(byte_idx);
    }
    table.push(text.len());
    table
}

fn bounds_err(name: &str, reason: impl Into<String>) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: name.to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.into(),
    }
}

struct ActiveSpan<'a> {
    entity_type: &'a str,
    char_start: usize,
    char_end: usize,
    label_id: u32,
    prob_sum: f64,
    count: usize,
}

/// Merges per-token BIO label predictions and subword spans into contiguous UTF-8 [`EntitySpan`]s.
///
/// Special tokens (`is_special == true`) are skipped. WordPiece/subword continuation tokens
/// (`is_continuation == true`) extend the active entity span rather than starting a split entity.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slice lengths mismatch, any `label_id` is out of
/// bounds, or any non-special token has inverted or out-of-range UTF-8 character offsets.
#[expect(
    clippy::too_many_lines,
    reason = "BIO span merging handles special tokens, subword continuations, B-/I-/O transitions, and UTF-8 bounds checking"
)]
pub fn merge_bio_entities(
    text: &str,
    token_spans: &[TokenSpan],
    label_ids: &[u32],
    probabilities: &[f32],
    id_to_label: &[String],
) -> Result<Vec<EntitySpan>, K3Error> {
    let seq_len = token_spans.len();
    let num_labels = id_to_label.len();
    if num_labels == 0 {
        return Err(bounds_err("id_to_label", "label table must not be empty"));
    }
    if label_ids.len() != seq_len || probabilities.len() != seq_len * num_labels {
        return Err(bounds_err(
            "bio_merge",
            format!(
                "mismatched BIO merge inputs: spans={seq_len}, labels={}, probs={} (expected {})",
                label_ids.len(),
                probabilities.len(),
                seq_len * num_labels
            ),
        ));
    }

    let char_bytes = char_to_byte_table(text);
    let max_chars = char_bytes.len() - 1;

    let flush = |active: ActiveSpan<'_>, out: &mut Vec<EntitySpan>| -> Result<(), K3Error> {
        let byte_start = char_bytes[active.char_start];
        let byte_end = char_bytes[active.char_end];
        let slice = text
            .get(byte_start..byte_end)
            .ok_or_else(|| bounds_err("bio_merge", "entity byte range broke UTF-8 boundary"))?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "bounded token span count fits cleanly in f64"
        )]
        let mean_conf = (active.prob_sum / (active.count.max(1) as f64)).clamp(0.0, 1.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "confidence is bounded in [0.0, 1.0]"
        )]
        let confidence = mean_conf as f32;
        out.push(EntitySpan {
            entity_type: active.entity_type.to_owned(),
            char_start: u32::try_from(active.char_start)
                .map_err(|_| bounds_err("bio_merge", "char_start overflows u32"))?,
            char_end: u32::try_from(active.char_end)
                .map_err(|_| bounds_err("bio_merge", "char_end overflows u32"))?,
            byte_start: u32::try_from(byte_start)
                .map_err(|_| bounds_err("bio_merge", "byte_start overflows u32"))?,
            byte_end: u32::try_from(byte_end)
                .map_err(|_| bounds_err("bio_merge", "byte_end overflows u32"))?,
            text: slice.to_owned(),
            label_id: active.label_id,
            confidence,
        });
        Ok(())
    };

    let mut entities = Vec::new();
    let mut active: Option<ActiveSpan<'_>> = None;

    for (pos, span) in token_spans.iter().enumerate() {
        if span.is_special {
            if let Some(prev) = active.take() {
                flush(prev, &mut entities)?;
            }
            continue;
        }
        let c_start = span.char_start as usize;
        let c_end = span.char_end as usize;
        if c_start > c_end || c_end > max_chars {
            return Err(bounds_err(
                "token_span",
                format!(
                    "token {pos} char span [{c_start}..{c_end}) out of range for text len {max_chars}"
                ),
            ));
        }

        let label_id = label_ids[pos];
        let class_idx = label_id as usize;
        if class_idx >= num_labels {
            return Err(bounds_err(
                "label_id",
                format!("token {pos} label_id {label_id} >= num_labels {num_labels}"),
            ));
        }
        let prob = probabilities[pos * num_labels + class_idx];
        if !prob.is_finite() {
            return Err(bounds_err(
                "token_probabilities",
                format!("non-finite probability {prob} at pos={pos}, label={label_id}"),
            ));
        }

        if span.is_continuation {
            if let Some(cur) = active.as_mut() {
                if c_end > cur.char_end {
                    cur.char_end = c_end;
                }
                cur.prob_sum += f64::from(prob);
                cur.count += 1;
            }
            continue;
        }

        match parse_bio_tag(&id_to_label[class_idx]) {
            BioTag::Outside => {
                if let Some(prev) = active.take() {
                    flush(prev, &mut entities)?;
                }
            }
            BioTag::Begin(ety) => {
                if let Some(prev) = active.take() {
                    flush(prev, &mut entities)?;
                }
                active = Some(ActiveSpan {
                    entity_type: ety,
                    char_start: c_start,
                    char_end: c_end,
                    label_id,
                    prob_sum: f64::from(prob),
                    count: 1,
                });
            }
            BioTag::Inside(ety) => match active.as_mut() {
                Some(cur) if cur.entity_type == ety => {
                    if c_end > cur.char_end {
                        cur.char_end = c_end;
                    }
                    cur.prob_sum += f64::from(prob);
                    cur.count += 1;
                }
                _ => {
                    if let Some(prev) = active.take() {
                        flush(prev, &mut entities)?;
                    }
                    active = Some(ActiveSpan {
                        entity_type: ety,
                        char_start: c_start,
                        char_end: c_end,
                        label_id,
                        prob_sum: f64::from(prob),
                        count: 1,
                    });
                }
            },
        }
    }

    if let Some(prev) = active.take() {
        flush(prev, &mut entities)?;
    }

    Ok(entities)
}

/// Zero-KV per-token BIO sequence labeling recipe (NER / PII) over `BERT`, `ModernBERT`, and
/// `DeBERTa-v3` backbones.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenClassificationRecipe {
    /// Underlying bidirectional encoder backbone.
    pub backbone: EncoderBackbone,
    /// Number of token-level labels (`num_labels > 0`).
    pub num_labels: usize,
    /// Ordered label names indexed by `u32` label ID (`len == num_labels`).
    pub id_to_label: Vec<String>,
}

impl TokenClassificationRecipe {
    /// Creates a [`TokenClassificationRecipe`] wrapping `backbone` and ordered `labels`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `labels` is empty.
    pub fn new(backbone: EncoderBackbone, labels: Vec<String>) -> Result<Self, K3Error> {
        if labels.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "token-classifier".to_owned(),
                reason: "token classification labels must not be empty".to_owned(),
            });
        }
        let num_labels = labels.len();
        Ok(Self {
            backbone,
            num_labels,
            id_to_label: labels,
        })
    }

    /// Hydrates a [`TokenClassificationRecipe`] from `backbone_arch` and optional [`ModelMetadata`].
    #[must_use]
    pub fn from_metadata(backbone_arch: &str, metadata: Option<&ModelMetadata>) -> Option<Self> {
        let backbone = EncoderBackbone::from_metadata(backbone_arch, metadata)?;
        let num_labels = match &backbone {
            EncoderBackbone::ModernBert(r) => r.num_labels.max(1),
            EncoderBackbone::DebertaV3(r) => r.num_labels.max(1),
        };
        let id_to_label = (0..num_labels).map(|i| format!("LABEL_{i}")).collect();
        Some(Self {
            backbone,
            num_labels,
            id_to_label,
        })
    }

    /// Hydrates a [`TokenClassificationRecipe`] from a parsed [`GgufFile`], reading `label2id`
    /// metadata if present.
    #[must_use]
    pub fn from_gguf(backbone_arch: &str, gguf: &GgufFile<'_>) -> Option<Self> {
        Self::from_metadata(backbone_arch, Some(gguf.metadata()))
    }

    /// Hydrates a [`TokenClassificationRecipe`] from a parsed [`SafeTensorsFile`].
    #[must_use]
    pub fn from_safetensors(backbone_arch: &str, st: &SafeTensorsFile<'_>) -> Option<Self> {
        Self::from_metadata(backbone_arch, Some(st.metadata()))
    }

    /// Configures explicit ordered label names and updates `num_labels`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `labels` is empty.
    pub fn with_labels(mut self, labels: Vec<String>) -> Result<Self, K3Error> {
        if labels.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "token-classifier".to_owned(),
                reason: "token classification labels must not be empty".to_owned(),
            });
        }
        self.num_labels = labels.len();
        self.id_to_label = labels;
        Ok(self)
    }

    /// Runs unpooled encoding, projects `[seq_len, hidden_dim]` states through `classifier.weight`
    /// / `classifier.bias`, computes per-token softmax probabilities, and optionally merges BIO
    /// entity spans when `source_text` and `token_spans` are supplied.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on missing/mismatched heads, non-finite logits, or invalid UTF-8 spans.
    pub fn classify_tokens(
        &self,
        tokens: &[u32],
        segment_ids: Option<&[u32]>,
        token_spans: Option<&[TokenSpan]>,
        source_text: Option<&str>,
        n_ctx: usize,
        weights: &dyn ModelWeights,
    ) -> Result<TokenClassificationOutput, K3Error> {
        if self.num_labels == 0 || self.id_to_label.len() != self.num_labels {
            return Err(bounds_err(
                "id_to_label",
                format!(
                    "num_labels ({}) does not match id_to_label length ({})",
                    self.num_labels,
                    self.id_to_label.len()
                ),
            ));
        }
        let seq_len = tokens.len();
        let hidden_dim = self.backbone.hidden_dim();
        let seq_hidden = self
            .backbone
            .encode_sequence(tokens, segment_ids, n_ctx, weights)?;

        let (out_labels, logits) = project_sequence_head_logits(
            weights,
            &seq_hidden,
            seq_len,
            hidden_dim,
            &classifier_head_candidates(),
            &classifier_bias_candidates(),
            "classifier.weight",
            Some(self.num_labels),
        )?;

        let mut probabilities = logits.clone();
        let mut predicted_label_ids = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let row = &mut probabilities[pos * out_labels..(pos + 1) * out_labels];
            softmax_checked_inplace(row, "token_class_logits")?;
            let mut best_id = 0_u32;
            let mut best_prob = row[0];
            for (idx, &p) in row.iter().enumerate().skip(1) {
                if p > best_prob {
                    best_prob = p;
                    best_id = u32::try_from(idx)
                        .map_err(|_| bounds_err("label_id", "label index overflows u32"))?;
                }
            }
            predicted_label_ids.push(best_id);
        }

        let entities = match (source_text, token_spans) {
            (Some(text), Some(spans)) => merge_bio_entities(
                text,
                spans,
                &predicted_label_ids,
                &probabilities,
                &self.id_to_label,
            )?,
            _ => Vec::new(),
        };

        let token_count = u32::try_from(seq_len)
            .map_err(|_| bounds_err("token_count", "seq_len overflows u32"))?;
        let num_labels_u32 = u32::try_from(out_labels)
            .map_err(|_| bounds_err("num_labels", "num_labels overflows u32"))?;

        Ok(TokenClassificationOutput {
            token_count,
            num_labels: num_labels_u32,
            logits,
            probabilities,
            predicted_label_ids,
            entities,
        })
    }
}

impl ArchRecipe for TokenClassificationRecipe {
    fn architecture_id(&self) -> &'static str {
        "token-classifier"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        self.backbone.supports_quant(quant)
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let prompt = ctx.prompt_tokens().to_vec();
        let output = self.classify_tokens(&prompt, None, None, None, ctx.n_ctx(), weights)?;
        let required = output.logits.len();
        let available = ctx.logits().len();
        if available < required {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "token_class_logits".to_owned(),
                offset: 0,
                byte_len: required.saturating_mul(size_of::<f32>()),
                buffer_len: available.saturating_mul(size_of::<f32>()),
                reason: format!(
                    "token classification logits buffer len {available} < required {required}"
                ),
            });
        }
        let out_buf = ctx.logits_mut();
        out_buf.fill(0.0);
        out_buf[..required].copy_from_slice(&output.logits);
        if ctx.position() == 0 {
            ctx.advance_position(prompt.len())?;
        }
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.forward_classify(ctx, weights)
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: "token-classifier".to_owned(),
            reason: "token-classifier is a zero-KV encoder and does not support decode_step"
                .to_owned(),
        })
    }
}

/// Output produced by [`ExtractiveQaSpanRecipe::predict_span`].
#[derive(Debug, Clone, PartialEq)]
pub struct QaSpanPrediction {
    /// Selected inclusive start token index within the full sequence.
    pub start_token: u32,
    /// Selected inclusive end token index (`start_token <= end_token`).
    pub end_token: u32,
    /// Joint span score (`start_logits[start] + end_logits[end]`).
    pub score: f32,
    /// Null-answer baseline score (`start_logits[cls_index] + end_logits[cls_index]`).
    pub null_score: f32,
    /// `true` when `(null_score - score) > null_score_diff_threshold`.
    pub is_impossible: bool,
    /// Raw start logits across all sequence positions.
    pub start_logits: Vec<f32>,
    /// Raw end logits across all sequence positions.
    pub end_logits: Vec<f32>,
    /// Optional UTF-8 character span `(char_start, char_end)` when token offsets were supplied.
    pub char_span: Option<(u32, u32)>,
}

/// Zero-KV extractive question-answering span recipe (`qa_outputs.weight` / `qa_outputs.bias`)
/// supporting impossible-answer null-span calibration.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractiveQaSpanRecipe {
    /// Underlying bidirectional encoder backbone.
    pub backbone: EncoderBackbone,
    /// Maximum inclusive index distance `end - start` (`start <= end <= start + max_answer_len`).
    pub max_answer_len: usize,
    /// Threshold controlling impossible-answer abstention:
    /// abstains when `(null_score - best_span_score) > null_score_diff_threshold`.
    pub null_score_diff_threshold: f32,
    /// Sequence position of `[CLS]` used as the null-answer baseline (`0` by default).
    pub cls_index: usize,
}

impl ExtractiveQaSpanRecipe {
    /// Creates an [`ExtractiveQaSpanRecipe`] wrapping `backbone`.
    #[must_use]
    pub const fn new(backbone: EncoderBackbone) -> Self {
        Self {
            backbone,
            max_answer_len: 30,
            null_score_diff_threshold: 0.0,
            cls_index: 0,
        }
    }

    /// Hydrates an [`ExtractiveQaSpanRecipe`] from `backbone_arch` and optional [`ModelMetadata`].
    #[must_use]
    pub fn from_metadata(backbone_arch: &str, metadata: Option<&ModelMetadata>) -> Option<Self> {
        EncoderBackbone::from_metadata(backbone_arch, metadata).map(Self::new)
    }

    /// Configures maximum inclusive span delta (`start <= end <= start + max_answer_len`).
    #[must_use]
    pub const fn with_max_answer_len(mut self, max_answer_len: usize) -> Self {
        self.max_answer_len = max_answer_len;
        self
    }

    /// Configures impossible-answer abstention threshold.
    #[must_use]
    pub const fn with_null_score_diff_threshold(mut self, threshold: f32) -> Self {
        self.null_score_diff_threshold = threshold;
        self
    }

    /// Predicts the highest-scoring context-bounded answer span over `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid `context_range`, `cls_index`, threshold, missing/corrupted
    /// `qa_outputs` head, or non-finite logits.
    pub fn predict_span(
        &self,
        tokens: &[u32],
        segment_ids: Option<&[u32]>,
        context_range: Range<usize>,
        token_char_offsets: Option<&[(u32, u32)]>,
        n_ctx: usize,
        weights: &dyn ModelWeights,
    ) -> Result<QaSpanPrediction, K3Error> {
        let seq_len = tokens.len();
        if !self.null_score_diff_threshold.is_finite() {
            return Err(bounds_err(
                "null_score_diff_threshold",
                "null_score_diff_threshold must be finite",
            ));
        }
        if context_range.start >= context_range.end || context_range.end > seq_len {
            return Err(bounds_err(
                "context_range",
                format!("invalid context_range {context_range:?} for sequence length {seq_len}"),
            ));
        }
        if self.cls_index >= seq_len {
            return Err(bounds_err(
                "cls_index",
                format!("cls_index {} >= sequence length {seq_len}", self.cls_index),
            ));
        }
        if let Some(offsets) = token_char_offsets
            && offsets.len() != seq_len
        {
            return Err(bounds_err(
                "token_char_offsets",
                format!("offsets length {} != seq_len {seq_len}", offsets.len()),
            ));
        }

        let hidden_dim = self.backbone.hidden_dim();
        let seq_hidden = self
            .backbone
            .encode_sequence(tokens, segment_ids, n_ctx, weights)?;

        let (_out_dim, flat) = project_sequence_head_logits(
            weights,
            &seq_hidden,
            seq_len,
            hidden_dim,
            &qa_head_candidates(),
            &qa_bias_candidates(),
            "qa_outputs.weight",
            Some(2),
        )?;

        let mut start_logits = Vec::with_capacity(seq_len);
        let mut end_logits = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            start_logits.push(flat[pos * 2]);
            end_logits.push(flat[pos * 2 + 1]);
        }

        let null_score = start_logits[self.cls_index] + end_logits[self.cls_index];
        if !null_score.is_finite() {
            return Err(bounds_err("qa_null_score", "non-finite null-answer score"));
        }

        let mut best_start = context_range.start;
        let mut best_end = context_range.start;
        let mut best_score = f32::NEG_INFINITY;

        for (start, &s_logit) in start_logits
            .iter()
            .enumerate()
            .take(context_range.end)
            .skip(context_range.start)
        {
            let max_end = start
                .saturating_add(self.max_answer_len)
                .min(context_range.end - 1);
            for (end, &e_logit) in end_logits.iter().enumerate().take(max_end + 1).skip(start) {
                let candidate = s_logit + e_logit;
                if candidate > best_score {
                    best_score = candidate;
                    best_start = start;
                    best_end = end;
                }
            }
        }

        if !best_score.is_finite() {
            return Err(bounds_err("qa_span_score", "non-finite best span score"));
        }

        let is_impossible = (null_score - best_score) > self.null_score_diff_threshold;
        let char_span = if is_impossible {
            None
        } else {
            token_char_offsets.and_then(|offsets| {
                let s = offsets[best_start].0;
                let e = offsets[best_end].1;
                (s <= e).then_some((s, e))
            })
        };

        Ok(QaSpanPrediction {
            start_token: u32::try_from(best_start)
                .map_err(|_| bounds_err("qa_start_token", "start_token overflows u32"))?,
            end_token: u32::try_from(best_end)
                .map_err(|_| bounds_err("qa_end_token", "end_token overflows u32"))?,
            score: best_score,
            null_score,
            is_impossible,
            start_logits,
            end_logits,
            char_span,
        })
    }
}

impl ArchRecipe for ExtractiveQaSpanRecipe {
    fn architecture_id(&self) -> &'static str {
        "qa-span"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        self.backbone.supports_quant(quant)
    }

    /// Writes `[start_logits (seq_len), end_logits (seq_len)]` into `ctx.logits_mut()`.
    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let prompt = ctx.prompt_tokens().to_vec();
        let seq_len = prompt.len();
        let seq_hidden = self
            .backbone
            .encode_sequence(&prompt, None, ctx.n_ctx(), weights)?;
        let (_out_dim, flat) = project_sequence_head_logits(
            weights,
            &seq_hidden,
            seq_len,
            self.backbone.hidden_dim(),
            &qa_head_candidates(),
            &qa_bias_candidates(),
            "qa_outputs.weight",
            Some(2),
        )?;
        let required = seq_len * 2;
        let available = ctx.logits().len();
        if available < required {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qa_logits".to_owned(),
                offset: 0,
                byte_len: required.saturating_mul(size_of::<f32>()),
                buffer_len: available.saturating_mul(size_of::<f32>()),
                reason: format!("QA logits buffer len {available} < required {required}"),
            });
        }
        let out_buf = ctx.logits_mut();
        out_buf.fill(0.0);
        for pos in 0..seq_len {
            out_buf[pos] = flat[pos * 2];
            out_buf[seq_len + pos] = flat[pos * 2 + 1];
        }
        if ctx.position() == 0 {
            ctx.advance_position(seq_len)?;
        }
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.forward_classify(ctx, weights)
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: "qa-span".to_owned(),
            reason: "qa-span is a zero-KV encoder and does not support decode_step".to_owned(),
        })
    }
}
