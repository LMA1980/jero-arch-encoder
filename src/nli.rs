//! Zero-shot Natural Language Inference (`NLI`) classification recipe supporting arbitrary
//! checkpoint `label2id` index orderings, single-label softmax-over-hypotheses, and independent
//! multi-label entailment-vs-contradiction normalization across `GGUF` and `SafeTensors`.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, ModelMetadata, ModelWeights,
    QuantType, SafeTensorsFile,
};

use crate::kernels_compat::{pool_sequence_compat, softmax_checked_inplace};
use crate::token_qa::EncoderBackbone;
use crate::weights::project_classifier_logits_with_options;

/// Explicit 3-way NLI label index mapping (`contradiction`, `neutral`, `entailment`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NliLabelMapping {
    /// Index of the `"contradiction"` logit in `0..3`.
    pub contradiction_idx: u32,
    /// Index of the `"neutral"` logit in `0..3`.
    pub neutral_idx: u32,
    /// Index of the `"entailment"` logit in `0..3`.
    pub entailment_idx: u32,
}

impl NliLabelMapping {
    /// Validates and constructs an explicit 3-way [`NliLabelMapping`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if any index is outside `0..3` or duplicated.
    pub fn new(
        contradiction_idx: u32,
        neutral_idx: u32,
        entailment_idx: u32,
    ) -> Result<Self, K3Error> {
        let indices = [contradiction_idx, neutral_idx, entailment_idx];
        for idx in indices {
            if idx >= 3 {
                return Err(nli_err(format!(
                    "NLI label index {idx} out of bounds for 3-way classification (expected 0..3)"
                )));
            }
        }
        if contradiction_idx == neutral_idx
            || contradiction_idx == entailment_idx
            || neutral_idx == entailment_idx
        {
            return Err(nli_err(format!(
                "ambiguous duplicate NLI label indices: contradiction={contradiction_idx}, neutral={neutral_idx}, entailment={entailment_idx}"
            )));
        }
        Ok(Self {
            contradiction_idx,
            neutral_idx,
            entailment_idx,
        })
    }

    /// Parses a strict `label2id` JSON object string (e.g. `{"entailment":0,"neutral":1,"contradiction":2}`).
    ///
    /// Fails closed if the map does not contain exactly 3 unique entries covering
    /// `contradiction`, `neutral`, and `entailment` (case-insensitive) mapped to `0..3`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on malformed JSON, duplicate keys, missing labels,
    /// wrong label count, or ambiguous indices.
    pub fn from_label2id_json(json: &str) -> Result<Self, K3Error> {
        let pairs = parse_json_str_u32_map(json)?;
        if pairs.len() != 3 {
            return Err(nli_err(format!(
                "NLI label2id must contain exactly 3 entries, found {}",
                pairs.len()
            )));
        }
        let mut contradiction = None;
        let mut neutral = None;
        let mut entailment = None;
        for (key, val) in pairs {
            match key.to_ascii_lowercase().as_str() {
                "contradiction" => {
                    if contradiction.replace(val).is_some() {
                        return Err(nli_err("duplicate 'contradiction' key in NLI label2id"));
                    }
                }
                "neutral" => {
                    if neutral.replace(val).is_some() {
                        return Err(nli_err("duplicate 'neutral' key in NLI label2id"));
                    }
                }
                "entailment" => {
                    if entailment.replace(val).is_some() {
                        return Err(nli_err("duplicate 'entailment' key in NLI label2id"));
                    }
                }
                other => {
                    return Err(nli_err(format!(
                        "unexpected NLI label key '{other}' in label2id (expected contradiction, neutral, entailment)"
                    )));
                }
            }
        }
        let (Some(c), Some(n), Some(e)) = (contradiction, neutral, entailment) else {
            return Err(nli_err(
                "NLI label2id must explicitly specify contradiction, neutral, and entailment",
            ));
        };
        Self::new(c, n, e)
    }

    /// Extracts [`NliLabelMapping`] strictly from [`SafeTensorsFile`] metadata.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if no valid `label2id` metadata is present or if
    /// it fails strict 3-way validation.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        for key in ["label2id", "nli.label2id", "config.label2id"] {
            if let Some(raw) = st.metadata_value(key) {
                return Self::from_label2id_json(raw);
            }
        }
        Err(nli_err(
            "SafeTensors NLI checkpoint missing required 'label2id' metadata",
        ))
    }

    /// Extracts [`NliLabelMapping`] strictly from [`GgufFile`] metadata.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if no valid `label2id` metadata is present or if
    /// it fails strict 3-way validation.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        let candidates = [
            "nli.label2id".to_owned(),
            "tokenizer.label2id".to_owned(),
            "general.label2id".to_owned(),
            "config.label2id".to_owned(),
            format!("{arch}.label2id"),
        ];
        for key in &candidates {
            if let Some(GgufValue::String(raw)) = gguf.metadata_value(key) {
                return Self::from_label2id_json(raw);
            }
        }
        Err(nli_err(
            "GGUF NLI checkpoint missing required 'label2id' metadata",
        ))
    }

    /// Canonicalizes raw checkpoint logits `[l0, l1, l2]` into `[contradiction, neutral, entailment]`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `raw_logits.len() != 3` or any logit is non-finite.
    pub fn canonicalize_logits(&self, raw_logits: &[f32]) -> Result<[f32; 3], K3Error> {
        if raw_logits.len() != 3 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "nli_logits".to_owned(),
                offset: 0,
                byte_len: size_of_val(raw_logits),
                buffer_len: 3 * size_of::<f32>(),
                reason: format!("NLI requires exactly 3 logits, got {}", raw_logits.len()),
            });
        }
        for (idx, &v) in raw_logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "nli_logits".to_owned(),
                    offset: idx.saturating_mul(size_of::<f32>()),
                    byte_len: size_of::<f32>(),
                    buffer_len: size_of_val(raw_logits),
                    reason: format!("non-finite NLI logit {v} at index {idx}"),
                });
            }
        }
        Ok([
            raw_logits[self.contradiction_idx as usize],
            raw_logits[self.neutral_idx as usize],
            raw_logits[self.entailment_idx as usize],
        ])
    }
}

/// Probability normalization strategy for zero-shot hypothesis scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NliNormalizationMode {
    /// Mutually exclusive softmax across hypotheses' entailment logits (probabilities sum to `1.0`).
    #[default]
    SingleLabel,
    /// Independent 2-way softmax `[entailment, contradiction]` per hypothesis (each in `[0.0, 1.0]`).
    MultiLabel,
}

/// Per-hypothesis zero-shot NLI scoring result.
#[derive(Debug, Clone, PartialEq)]
pub struct NliHypothesisScore {
    /// Zero-based index into the caller's hypothesis slice.
    pub hypothesis_index: u32,
    /// Candidate label text.
    pub label: String,
    /// Canonical contradiction logit.
    pub contradiction_logit: f32,
    /// Canonical neutral logit.
    pub neutral_logit: f32,
    /// Canonical entailment logit.
    pub entailment_logit: f32,
    /// Normalized probability according to [`NliNormalizationMode`].
    pub score: f32,
}

/// Aggregated result from [`NliZeroShotClassifierRecipe::classify_hypotheses`].
#[derive(Debug, Clone, PartialEq)]
pub struct NliClassificationResult {
    /// Normalization mode used to compute [`NliHypothesisScore::score`].
    pub mode: NliNormalizationMode,
    /// Scored hypotheses in original caller order.
    pub scores: Vec<NliHypothesisScore>,
    /// Index of the highest-scoring hypothesis.
    pub best_index: u32,
}

/// Zero-KV 3-way NLI zero-shot classifier over `DeBERTa-v3`, `ModernBERT`, or `BERT` backbones.
#[derive(Debug, Clone, PartialEq)]
pub struct NliZeroShotClassifierRecipe {
    /// Underlying bidirectional encoder backbone.
    pub backbone: EncoderBackbone,
    /// Explicit metadata-derived `label2id` index mapping.
    pub label_mapping: NliLabelMapping,
    /// Optional `[CLS]` / `<s>` boundary token ID.
    pub cls_token_id: Option<u32>,
    /// Optional `[SEP]` / `</s>` separator token ID.
    pub sep_token_id: Option<u32>,
    /// Normalization mode for multi-hypothesis zero-shot scoring.
    pub normalization: NliNormalizationMode,
}

impl NliZeroShotClassifierRecipe {
    /// Creates a new [`NliZeroShotClassifierRecipe`] with an explicit [`NliLabelMapping`].
    #[must_use]
    pub const fn new(backbone: EncoderBackbone, label_mapping: NliLabelMapping) -> Self {
        Self {
            backbone,
            label_mapping,
            cls_token_id: None,
            sep_token_id: None,
            normalization: NliNormalizationMode::SingleLabel,
        }
    }

    /// Hydrates a [`NliZeroShotClassifierRecipe`] from a [`GgufFile`] with strict `label2id`
    /// metadata validation.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture is unsupported or `label2id`
    /// metadata is missing/invalid.
    pub fn from_gguf(backbone_arch: &str, gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let label_mapping = NliLabelMapping::from_gguf(gguf)?;
        let backbone = EncoderBackbone::from_metadata(backbone_arch, Some(gguf.metadata()))
            .ok_or_else(|| nli_err(format!("unsupported NLI backbone '{backbone_arch}'")))?;
        validate_backbone_num_labels(&backbone)?;
        Ok(Self::new(backbone, label_mapping))
    }

    /// Hydrates a [`NliZeroShotClassifierRecipe`] from a [`SafeTensorsFile`] with strict
    /// `label2id` metadata validation.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture is unsupported or `label2id`
    /// metadata is missing/invalid.
    pub fn from_safetensors(
        backbone_arch: &str,
        st: &SafeTensorsFile<'_>,
    ) -> Result<Self, K3Error> {
        let label_mapping = NliLabelMapping::from_safetensors(st)?;
        let backbone = EncoderBackbone::from_metadata(backbone_arch, Some(st.metadata()))
            .ok_or_else(|| nli_err(format!("unsupported NLI backbone '{backbone_arch}'")))?;
        validate_backbone_num_labels(&backbone)?;
        Ok(Self::new(backbone, label_mapping))
    }

    /// Hydrates a [`NliZeroShotClassifierRecipe`] from `arch` and optional [`ModelMetadata`]
    /// using canonical `[contradiction=0, neutral=1, entailment=2]` ordering.
    #[must_use]
    pub fn from_metadata(backbone_arch: &str, metadata: Option<&ModelMetadata>) -> Option<Self> {
        let backbone = EncoderBackbone::from_metadata(backbone_arch, metadata)?;
        let mapping = NliLabelMapping {
            contradiction_idx: 0,
            neutral_idx: 1,
            entailment_idx: 2,
        };
        Some(Self::new(backbone, mapping))
    }

    /// Configures optional `[CLS]` and `[SEP]` boundary tokens.
    #[must_use]
    pub const fn with_special_tokens(
        mut self,
        cls_token_id: Option<u32>,
        sep_token_id: Option<u32>,
    ) -> Self {
        self.cls_token_id = cls_token_id;
        self.sep_token_id = sep_token_id;
        self
    }

    /// Configures [`NliNormalizationMode`].
    #[must_use]
    pub const fn with_normalization(mut self, mode: NliNormalizationMode) -> Self {
        self.normalization = mode;
        self
    }

    /// Packs `(premise_tokens, hypothesis_tokens)` into a single cross-encoder token stream and
    /// matching segment IDs.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if either slice is empty, or
    /// [`K3Error::ContextLengthExceeded`] if the packed stream exceeds `n_ctx`.
    pub fn pack_pair_tokens(
        &self,
        premise_tokens: &[u32],
        hypothesis_tokens: &[u32],
        n_ctx: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), K3Error> {
        if premise_tokens.is_empty() || hypothesis_tokens.is_empty() {
            return Err(nli_err(
                "premise_tokens and hypothesis_tokens must both be non-empty",
            ));
        }
        let extra = usize::from(self.cls_token_id.is_some())
            + if self.sep_token_id.is_some() { 2 } else { 0 };
        let total = premise_tokens
            .len()
            .saturating_add(hypothesis_tokens.len())
            .saturating_add(extra);
        if total > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: total,
                max_context_tokens: n_ctx,
            });
        }
        let mut tokens = Vec::with_capacity(total);
        let mut segments = Vec::with_capacity(total);
        if let Some(cls) = self.cls_token_id {
            tokens.push(cls);
            segments.push(0);
        }
        tokens.extend_from_slice(premise_tokens);
        segments.resize(tokens.len(), 0);
        if let Some(sep) = self.sep_token_id {
            tokens.push(sep);
            segments.push(0);
        }
        tokens.extend_from_slice(hypothesis_tokens);
        segments.resize(tokens.len(), 1);
        if let Some(sep) = self.sep_token_id {
            tokens.push(sep);
            segments.push(1);
        }
        Ok((tokens, segments))
    }

    /// Evaluates a `(premise, hypothesis)` pair and returns canonicalized raw logits
    /// `[contradiction, neutral, entailment]`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on missing pooler/head tensors, shape mismatch (`!= 3`), or non-finite
    /// logits.
    pub fn score_pair_raw(
        &self,
        premise_tokens: &[u32],
        hypothesis_tokens: &[u32],
        n_ctx: usize,
        weights: &dyn ModelWeights,
    ) -> Result<[f32; 3], K3Error> {
        let (tokens, segments) = self.pack_pair_tokens(premise_tokens, hypothesis_tokens, n_ctx)?;
        let seq_len = tokens.len();
        let hidden_dim = self.backbone.hidden_dim();
        let seq_hidden = self
            .backbone
            .encode_sequence(&tokens, Some(&segments), n_ctx, weights)?;
        let mut pooled = vec![0.0_f32; hidden_dim];
        let use_mean = matches!(&self.backbone, EncoderBackbone::ModernBert(r) if r.mean_pool);
        pool_sequence_compat(&mut pooled, &seq_hidden, seq_len, hidden_dim, use_mean);
        let raw_logits = project_classifier_logits_with_options(
            weights,
            &pooled,
            Some(3),
            self.backbone.is_deberta(),
            self.backbone.norm_eps(),
        )?;
        self.label_mapping.canonicalize_logits(&raw_logits)
    }

    /// Scores a premise against one or more candidate hypothesis label pairs and normalizes
    /// probabilities according to [`Self::normalization`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `hypotheses` is empty or any forward evaluation fails closed.
    pub fn classify_hypotheses(
        &self,
        premise_tokens: &[u32],
        hypotheses: &[(&str, &[u32])],
        n_ctx: usize,
        weights: &dyn ModelWeights,
    ) -> Result<NliClassificationResult, K3Error> {
        if hypotheses.is_empty() {
            return Err(nli_err("hypotheses slice must not be empty"));
        }
        let mut raw_triples = Vec::with_capacity(hypotheses.len());
        for &(_label, hyp_tokens) in hypotheses {
            let triple = self.score_pair_raw(premise_tokens, hyp_tokens, n_ctx, weights)?;
            raw_triples.push(triple);
        }

        let normalized_scores = match self.normalization {
            NliNormalizationMode::SingleLabel => {
                let mut entail_logits: Vec<f32> = raw_triples.iter().map(|t| t[2]).collect();
                softmax_checked_inplace(&mut entail_logits, "nli_single_label_logits")?;
                entail_logits
            }
            NliNormalizationMode::MultiLabel => {
                let mut probs = Vec::with_capacity(raw_triples.len());
                for triple in &raw_triples {
                    let mut pair = [triple[2], triple[0]];
                    softmax_checked_inplace(&mut pair, "nli_multi_label_logits")?;
                    probs.push(pair[0].clamp(0.0, 1.0));
                }
                probs
            }
        };

        let mut scores = Vec::with_capacity(hypotheses.len());
        let mut best_index = 0_u32;
        let mut best_score = f32::NEG_INFINITY;
        for (idx, ((label, _), (triple, prob))) in hypotheses
            .iter()
            .zip(raw_triples.into_iter().zip(normalized_scores))
            .enumerate()
        {
            if prob > best_score {
                best_score = prob;
                best_index =
                    u32::try_from(idx).map_err(|_| nli_err("hypothesis index overflows u32"))?;
            }
            scores.push(NliHypothesisScore {
                hypothesis_index: u32::try_from(idx)
                    .map_err(|_| nli_err("hypothesis index overflows u32"))?,
                label: (*label).to_owned(),
                contradiction_logit: triple[0],
                neutral_logit: triple[1],
                entailment_logit: triple[2],
                score: prob,
            });
        }

        Ok(NliClassificationResult {
            mode: self.normalization,
            scores,
            best_index,
        })
    }
}

impl ArchRecipe for NliZeroShotClassifierRecipe {
    fn architecture_id(&self) -> &'static str {
        "zero-shot-nli"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        self.backbone.supports_quant(quant)
    }

    /// Writes canonicalized `[contradiction, neutral, entailment]` softmax probabilities into
    /// `ctx.logits_mut()`.
    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let prompt = ctx.prompt_tokens().to_vec();
        let seq_len = prompt.len();
        let hidden_dim = self.backbone.hidden_dim();
        let available = ctx.logits().len();
        if available < 3 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "nli_logits".to_owned(),
                offset: 0,
                byte_len: 3 * size_of::<f32>(),
                buffer_len: available.saturating_mul(size_of::<f32>()),
                reason: format!("NLI logits buffer length {available} < required 3"),
            });
        }
        let seq_hidden = self
            .backbone
            .encode_sequence(&prompt, None, ctx.n_ctx(), weights)?;
        let mut pooled = vec![0.0_f32; hidden_dim];
        let use_mean = matches!(&self.backbone, EncoderBackbone::ModernBert(r) if r.mean_pool);
        pool_sequence_compat(&mut pooled, &seq_hidden, seq_len, hidden_dim, use_mean);
        let raw_logits = project_classifier_logits_with_options(
            weights,
            &pooled,
            Some(3),
            self.backbone.is_deberta(),
            self.backbone.norm_eps(),
        )?;
        let mut canonical = self.label_mapping.canonicalize_logits(&raw_logits)?;
        softmax_checked_inplace(&mut canonical, "nli_logits")?;
        let out_buf = ctx.logits_mut();
        out_buf.fill(0.0);
        out_buf[..3].copy_from_slice(&canonical);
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
            architecture: "zero-shot-nli".to_owned(),
            reason: "zero-shot-nli is a zero-KV encoder and does not support decode_step"
                .to_owned(),
        })
    }
}

fn validate_backbone_num_labels(backbone: &EncoderBackbone) -> Result<(), K3Error> {
    let labels = match backbone {
        EncoderBackbone::ModernBert(r) => r.num_labels,
        EncoderBackbone::DebertaV3(r) => r.num_labels,
    };
    if labels != 3 {
        return Err(nli_err(format!(
            "NLI classification head must have num_labels == 3, got {labels}"
        )));
    }
    Ok(())
}

fn nli_err(reason: impl Into<String>) -> K3Error {
    K3Error::CapabilityMismatch {
        architecture: "zero-shot-nli".to_owned(),
        reason: reason.into(),
    }
}

/// Minimal strict JSON parser for flat `{"label": integer}` objects without extra dependencies.
fn parse_json_str_u32_map(input: &str) -> Result<Vec<(String, u32)>, K3Error> {
    let bytes = input.as_bytes();
    let mut pos = 0_usize;
    skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return Err(nli_err("label2id must be a JSON object starting with '{'"));
    }
    pos += 1;
    let mut out = Vec::new();
    skip_ws(bytes, &mut pos);
    if bytes.get(pos) == Some(&b'}') {
        pos += 1;
        skip_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err(nli_err(
                "unexpected trailing characters after label2id JSON",
            ));
        }
        return Ok(out);
    }

    loop {
        skip_ws(bytes, &mut pos);
        let key = parse_json_string(input, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            return Err(nli_err("expected ':' after key in label2id JSON"));
        }
        pos += 1;
        skip_ws(bytes, &mut pos);
        let val = parse_json_u32(bytes, &mut pos)?;
        out.push((key, val));
        skip_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(&b',') => pos += 1,
            Some(&b'}') => {
                pos += 1;
                break;
            }
            _ => return Err(nli_err("expected ',' or '}' in label2id JSON")),
        }
    }
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(nli_err(
            "unexpected trailing characters after label2id JSON",
        ));
    }
    Ok(out)
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while let Some(&b) = bytes.get(*pos) {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            *pos += 1;
        } else {
            break;
        }
    }
}

fn parse_json_string(input: &str, pos: &mut usize) -> Result<String, K3Error> {
    let bytes = input.as_bytes();
    if bytes.get(*pos) != Some(&b'"') {
        return Err(nli_err("expected '\"' starting JSON string in label2id"));
    }
    *pos += 1;
    let start = *pos;
    while let Some(&b) = bytes.get(*pos) {
        if b == b'"' {
            let s = input
                .get(start..*pos)
                .ok_or_else(|| nli_err("invalid UTF-8 boundary in label2id string"))?;
            *pos += 1;
            return Ok(s.to_owned());
        }
        if b == b'\\' {
            return Err(nli_err(
                "escaped characters are unsupported in NLI label2id keys",
            ));
        }
        *pos += 1;
    }
    Err(nli_err("unterminated string in label2id JSON"))
}

fn parse_json_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, K3Error> {
    let start = *pos;
    while let Some(&b) = bytes.get(*pos) {
        if b.is_ascii_digit() {
            *pos += 1;
        } else {
            break;
        }
    }
    if *pos == start {
        return Err(nli_err(
            "expected unsigned integer label ID in label2id JSON",
        ));
    }
    let slice = &bytes[start..*pos];
    let text =
        core::str::from_utf8(slice).map_err(|_| nli_err("invalid UTF-8 in label2id integer"))?;
    text.parse::<u32>()
        .map_err(|_| nli_err(format!("label2id integer '{text}' overflows u32")))
}
