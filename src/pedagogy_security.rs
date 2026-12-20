//! Pedagogical sequence models (`AKT`, neural `FSRS`, Socratic anti-answer-giveaway rubric head)
//! and security telemetry encoders (`LogBERT` structured log/syscall anomaly detection and binary
//! disassembly basic-block similarity embeddings).

use jero_core::{K3Error, ModelWeights};

use crate::kernels_compat::{
    add_bias_seq_inplace, bidirectional_attention_compat, causal_self_attention_compat,
    cosine_similarity_checked, dequantize_embedding_row, gelu_compat, l2_normalize_inplace,
    layernorm_seq_compat, layernorm_seq_inplace, matmul_any, sigmoid_f32_stable,
    softmax_checked_inplace,
};
use crate::weights::{
    project_named_head_logits, resolve_optional_bias, resolve_required_norm,
    resolve_required_tensor,
};

/// Canonical FSRS power-law forgetting curve decay exponent.
pub const FSRS_DECAY: f32 = -0.5;

/// Canonical FSRS scaling factor such that `R(stability, stability) == 0.9`.
pub const FSRS_FACTOR: f32 = 19.0 / 81.0;

/// Single bounded learner interaction record for [`AktModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InteractionRecord {
    /// Concept / knowledge component ID (`< num_concepts`).
    pub concept_id: u32,
    /// Whether the learner answered correctly.
    pub correct: bool,
    /// Non-negative elapsed seconds since the previous interaction.
    pub elapsed_secs: f32,
}

/// Configuration for Attentive Knowledge Tracing ([`AktModel`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AktConfig {
    /// Total number of tracked concepts (`concept_id < num_concepts`).
    pub num_concepts: u32,
    /// Maximum bounded local interaction history length.
    pub max_seq_len: usize,
    /// Hidden embedding dimension.
    pub hidden_dim: usize,
    /// Number of monotonic attention heads (`hidden_dim % num_heads == 0`).
    pub num_heads: usize,
    /// Non-negative exponential distance decay parameter (`gamma`).
    pub decay_rate: f32,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

/// Attentive Knowledge Tracing (`AKT`) model with monotonic exponentially-decayed causal attention.
#[derive(Debug, Clone, PartialEq)]
pub struct AktModel {
    /// Model configuration.
    pub config: AktConfig,
}

impl AktModel {
    /// Creates a validated [`AktModel`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid dimensions or negative/non-finite decay.
    pub fn new(config: AktConfig) -> Result<Self, K3Error> {
        if config.num_concepts == 0
            || config.max_seq_len == 0
            || config.hidden_dim == 0
            || config.num_heads == 0
            || config.hidden_dim % config.num_heads != 0
            || !config.decay_rate.is_finite()
            || config.decay_rate < 0.0
            || !config.norm_eps.is_finite()
            || config.norm_eps <= 0.0
        {
            return Err(ped_err("akt", "invalid AktConfig parameters"));
        }
        Ok(Self { config })
    }

    /// Runs monotonic causal knowledge tracing over `history` and returns per-step mastery
    /// probabilities in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid history, out-of-range concept IDs, or missing/corrupted
    /// weights.
    #[expect(
        clippy::too_many_lines,
        reason = "AKT trace runs embedding lookup, monotonic causal attention, norm, and mastery head"
    )]
    pub fn trace_mastery_curve(
        &self,
        history: &[InteractionRecord],
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        let cfg = &self.config;
        if history.is_empty() || history.len() > cfg.max_seq_len {
            return Err(ped_err(
                "akt",
                format!(
                    "history len {} must lie within 1..={}",
                    history.len(),
                    cfg.max_seq_len
                ),
            ));
        }
        let seq_len = history.len();
        let hidden = cfg.hidden_dim;
        let head_dim = hidden / cfg.num_heads;

        let concept_embd = resolve_required_tensor(
            weights,
            &["akt.concept_embd.weight".to_owned()],
            "akt.concept_embd.weight",
        )?;
        let resp_embd = resolve_required_tensor(
            weights,
            &["akt.response_embd.weight".to_owned()],
            "akt.response_embd.weight",
        )?;
        if concept_embd.num_elements() < (cfg.num_concepts as usize).saturating_mul(hidden)
            || resp_embd.num_elements() < 2_usize.saturating_mul(hidden)
        {
            return Err(ped_err("akt", "AKT embedding tables undersized for config"));
        }

        let mut seq_hidden = vec![0.0_f32; seq_len * hidden];
        let mut resp_row = vec![0.0_f32; hidden];
        for (pos, rec) in history.iter().enumerate() {
            if rec.concept_id >= cfg.num_concepts {
                return Err(ped_err(
                    "akt",
                    format!(
                        "concept_id {} >= num_concepts {}",
                        rec.concept_id, cfg.num_concepts
                    ),
                ));
            }
            if !(rec.elapsed_secs.is_finite() && rec.elapsed_secs >= 0.0) {
                return Err(ped_err("akt", "elapsed_secs must be finite and >= 0.0"));
            }
            let row = &mut seq_hidden[pos * hidden..(pos + 1) * hidden];
            dequantize_embedding_row(&concept_embd, rec.concept_id as usize, row)?;
            dequantize_embedding_row(&resp_embd, usize::from(rec.correct), &mut resp_row)?;
            for (dst, &r) in row.iter_mut().zip(resp_row.iter()) {
                *dst += r;
            }
        }

        let mut q = vec![0.0_f32; seq_len * hidden];
        let mut k = vec![0.0_f32; seq_len * hidden];
        let mut v = vec![0.0_f32; seq_len * hidden];
        let mut attn = vec![0.0_f32; seq_len * hidden];
        let mut proj = vec![0.0_f32; seq_len * hidden];

        let wq = resolve_required_tensor(weights, &["akt.q.weight".to_owned()], "akt.q.weight")?;
        let wk = resolve_required_tensor(weights, &["akt.k.weight".to_owned()], "akt.k.weight")?;
        let wv = resolve_required_tensor(weights, &["akt.v.weight".to_owned()], "akt.v.weight")?;
        let wo = resolve_required_tensor(weights, &["akt.o.weight".to_owned()], "akt.o.weight")?;
        matmul_any(&mut q, &wq, &seq_hidden, seq_len)?;
        matmul_any(&mut k, &wk, &seq_hidden, seq_len)?;
        matmul_any(&mut v, &wv, &seq_hidden, seq_len)?;
        // softplus(decay_rate) ensures strictly non-negative exponential distance attenuation.
        let gamma = (1.0_f64 + f64::from(cfg.decay_rate).exp()).ln();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "softplus of finite non-negative decay fits cleanly in f32"
        )]
        let gamma_f32 = gamma.max(0.0) as f32;
        causal_self_attention_compat(
            &mut attn,
            &q,
            &k,
            &v,
            seq_len,
            cfg.num_heads,
            head_dim,
            gamma_f32,
        )?;
        matmul_any(&mut proj, &wo, &attn, seq_len)?;
        for (dst, &delta) in seq_hidden.iter_mut().zip(proj.iter()) {
            *dst += delta;
        }
        let (nw, nb) = resolve_required_norm(
            weights,
            &["akt.norm.weight".to_owned()],
            "akt.norm.weight",
            hidden,
        )?;
        layernorm_seq_inplace(
            &mut seq_hidden,
            seq_len,
            hidden,
            &nw,
            nb.as_deref(),
            cfg.norm_eps,
        )?;

        let mut probs = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let state = &seq_hidden[pos * hidden..(pos + 1) * hidden];
            let logit = project_named_head_logits(
                weights,
                state,
                &["akt.mastery_head.weight".to_owned()],
                &["akt.mastery_head.bias".to_owned()],
                "akt.mastery_head.weight",
                Some(1),
            )?;
            probs.push(sigmoid_f32_stable(logit[0]));
        }
        Ok(probs)
    }

    /// Predicts mastery probability in `[0.0, 1.0]` for the final step of `history`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if tracing fails.
    pub fn predict_latest_mastery(
        &self,
        history: &[InteractionRecord],
        weights: &dyn ModelWeights,
    ) -> Result<f32, K3Error> {
        let curve = self.trace_mastery_curve(history, weights)?;
        curve
            .last()
            .copied()
            .ok_or_else(|| ped_err("akt", "empty AKT mastery curve"))
    }
}

/// Evaluates canonical FSRS power-law retrievability `R(elapsed_days, stability_days)`.
///
/// Guaranteed strictly decreasing over increasing `elapsed_days >= 0.0` for all `stability > 0.0`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if inputs are non-finite, `elapsed_days < 0.0`, or
/// `stability_days <= 0.0`.
pub fn fsrs_retrievability(elapsed_days: f32, stability_days: f32) -> Result<f32, K3Error> {
    if !(elapsed_days.is_finite()
        && elapsed_days >= 0.0
        && stability_days.is_finite()
        && stability_days > 0.0)
    {
        return Err(ped_err(
            "fsrs",
            format!(
                "invalid FSRS inputs: elapsed_days={elapsed_days}, stability_days={stability_days}"
            ),
        ));
    }
    let ratio = f64::from(FSRS_FACTOR) * f64::from(elapsed_days) / f64::from(stability_days);
    let r = (1.0_f64 + ratio).powf(f64::from(FSRS_DECAY));
    #[expect(
        clippy::cast_possible_truncation,
        reason = "FSRS retrievability lies strictly within (0.0, 1.0]"
    )]
    Ok(r.clamp(0.0, 1.0) as f32)
}

/// Computes the exact analytical memory half-life in days where `R(half_life, stability) == 0.5`.
#[must_use]
pub fn fsrs_half_life_days(stability_days: f32) -> f32 {
    // (1 + FACTOR * t / S)^(-0.5) = 0.5 => 1 + FACTOR * t / S = 4 => t = 3 * S / FACTOR
    (3.0_f32 * stability_days) / FSRS_FACTOR
}

/// Output produced by [`NeuralFsrsHead::predict`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FsrsPrediction {
    /// Estimated item difficulty in `[1.0, 10.0]`.
    pub difficulty: f32,
    /// Estimated memory stability in days (`> 0.0`, where `R(S, S) == 0.9`).
    pub stability_days: f32,
    /// Exact memory half-life in days (`R(t_half, S) == 0.5`).
    pub half_life_days: f32,
    /// Retrievability probability at the requested `elapsed_days` in `[0.0, 1.0]`.
    pub retrievability: f32,
}

/// Neural FSRS memory-decay half-life prediction head (`fsrs.weight`/`bias`, `[in_dim, 2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeuralFsrsHead {
    /// Input feature dimension.
    pub input_dim: usize,
}

impl NeuralFsrsHead {
    /// Predicts `(difficulty, stability_days, half_life_days, retrievability)` at `elapsed_days`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid `elapsed_days`, missing/mismatched tensors, or non-finite
    /// predictions.
    pub fn predict(
        &self,
        features: &[f32],
        elapsed_days: f32,
        weights: &dyn ModelWeights,
    ) -> Result<FsrsPrediction, K3Error> {
        if features.len() != self.input_dim {
            return Err(ped_err(
                "fsrs",
                format!(
                    "features len {} != input_dim {}",
                    features.len(),
                    self.input_dim
                ),
            ));
        }
        let raw = project_named_head_logits(
            weights,
            features,
            &["fsrs.weight".to_owned()],
            &["fsrs.bias".to_owned()],
            "fsrs.weight",
            Some(2),
        )?;
        let difficulty = 1.0_f32 + 9.0_f32 * sigmoid_f32_stable(raw[0]);
        let stability_f64 = (1.0_f64 + f64::from(raw[1]).exp()).ln() + 1e-3;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "bounded softplus stability fits cleanly in f32"
        )]
        let stability_days = stability_f64.max(1e-3) as f32;
        let half_life_days = fsrs_half_life_days(stability_days);
        let retrievability = fsrs_retrievability(elapsed_days, stability_days)?;
        Ok(FsrsPrediction {
            difficulty,
            stability_days,
            half_life_days,
            retrievability,
        })
    }
}

/// Verdict produced by [`SocraticGiveawayHead::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SocraticRubricVerdict {
    /// Probability that the tutor turn prematurely gave away the full answer (`[0.0, 1.0]`).
    pub giveaway_probability: f32,
    /// Complementary Socratic scaffolding probability (`1.0 - giveaway_probability`).
    pub scaffolding_score: f32,
    /// `true` when `giveaway_probability >= giveaway_threshold`.
    pub is_giveaway: bool,
    /// Applied rubric penalty (`0.0` when compliant, positive when giveaway detected).
    pub penalty: f32,
}

/// Socratic anti-answer-giveaway rubric reward head (`socratic_rubric.weight`/`bias`, `[hidden, 2]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SocraticGiveawayHead {
    /// Input pooled hidden dimension.
    pub hidden_dim: usize,
    /// Threshold triggering giveaway detection in `[0.0, 1.0]`.
    pub giveaway_threshold: f32,
}

impl SocraticGiveawayHead {
    /// Evaluates a tutor response embedding for premature answer giveaway.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on invalid threshold, missing/mismatched tensors, or non-finite logits.
    pub fn evaluate(
        &self,
        hidden: &[f32],
        weights: &dyn ModelWeights,
    ) -> Result<SocraticRubricVerdict, K3Error> {
        if !(self.giveaway_threshold.is_finite() && (0.0..=1.0).contains(&self.giveaway_threshold))
        {
            return Err(ped_err(
                "socratic_rubric",
                "giveaway_threshold must be finite in [0.0, 1.0]",
            ));
        }
        if hidden.len() != self.hidden_dim {
            return Err(ped_err(
                "socratic_rubric",
                format!(
                    "hidden len {} != hidden_dim {}",
                    hidden.len(),
                    self.hidden_dim
                ),
            ));
        }
        let mut probs = project_named_head_logits(
            weights,
            hidden,
            &["socratic_rubric.weight".to_owned()],
            &["socratic_rubric.bias".to_owned()],
            "socratic_rubric.weight",
            Some(2),
        )?;
        softmax_checked_inplace(&mut probs, "socratic_rubric")?;
        let giveaway_probability = probs[0];
        let scaffolding_score = probs[1];
        let is_giveaway = giveaway_probability >= self.giveaway_threshold;
        let penalty = if is_giveaway {
            giveaway_probability
        } else {
            0.0
        };
        Ok(SocraticRubricVerdict {
            giveaway_probability,
            scaffolding_score,
            is_giveaway,
            penalty,
        })
    }
}

/// Normalizes variable PIDs, hex addresses, IPv4 addresses, timestamps, and integers inside a
/// structured log or syscall line to prevent vocabulary explosion in `LogBERT`.
#[must_use]
pub fn normalize_log_template(raw: &str) -> String {
    let mut tokens = Vec::new();
    for tok in raw.split_whitespace() {
        let norm = if let Some(rest) = tok.strip_prefix("pid=") {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                "pid=<PID>"
            } else {
                tok
            }
        } else if is_hex_addr_token(tok) {
            "<ADDR>"
        } else if is_ipv4_token(tok) {
            "<IP>"
        } else if is_timestamp_token(tok) {
            "<TS>"
        } else if is_bracketed_pid(tok) {
            "[<PID>]"
        } else if is_uuid_token(tok) {
            "<UUID>"
        } else if !tok.is_empty() && tok.bytes().all(|b| b.is_ascii_digit()) {
            "<NUM>"
        } else {
            tok
        };
        tokens.push(norm);
    }
    tokens.join(" ")
}

fn is_hex_addr_token(tok: &str) -> bool {
    let trimmed = tok.trim_matches(|c: char| matches!(c, ',' | ';' | ')' | '(' | '[' | ']'));
    trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .is_some_and(|hex| !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn is_ipv4_token(tok: &str) -> bool {
    let trimmed = tok.trim_matches(|c: char| matches!(c, ',' | ';' | ')' | '('));
    let parts: Vec<&str> = trimmed.split('.').collect();
    parts.len() == 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.parse::<u8>().is_ok())
}

fn is_timestamp_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    // ISO-8601 prefix YYYY-MM-DD or HH:MM:SS
    (b.len() >= 10 && b[4] == b'-' && b[7] == b'-' && b[..4].iter().all(u8::is_ascii_digit))
        || (b.len() >= 8 && b[2] == b':' && b[5] == b':' && b[..2].iter().all(u8::is_ascii_digit))
}

fn is_bracketed_pid(tok: &str) -> bool {
    tok.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .is_some_and(|inner| !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit()))
}

fn is_uuid_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() == 36
        && b[8] == b'-'
        && b[13] == b'-'
        && b[18] == b'-'
        && b[23] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, &c)| matches!(i, 8 | 13 | 18 | 23) || c.is_ascii_hexdigit())
}

/// Configuration for compact [`LogBertEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct LogBertConfig {
    /// Log-key vocabulary size (`log_key < vocab_size`).
    pub vocab_size: u32,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Encoder hidden dimension.
    pub hidden_dim: usize,
    /// Number of attention heads (`hidden_dim % num_heads == 0`).
    pub num_heads: usize,
    /// Number of bidirectional encoder layers.
    pub num_layers: usize,
    /// Number of top predicted normal log keys accepted before marking a position anomalous.
    pub top_k_normal: usize,
    /// Fraction of anomalous positions above which the sequence is flagged anomalous.
    pub anomaly_ratio_threshold: f32,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

/// Anomaly detection report returned by [`LogBertEncoder::score_sequence`].
#[derive(Debug, Clone, PartialEq)]
pub struct LogBertAnomalyReport {
    /// Total tokens evaluated.
    pub token_count: u32,
    /// Number of positions evaluated against top-K normal predictions.
    pub evaluated_count: u32,
    /// Count of positions whose true log key fell outside the predicted top-K normal set.
    pub anomaly_count: u32,
    /// Fraction `anomaly_count / evaluated_count` in `[0.0, 1.0]`.
    pub anomaly_ratio: f32,
    /// Mean negative log-likelihood across evaluated positions.
    pub mean_nll: f32,
    /// `true` when `anomaly_ratio > anomaly_ratio_threshold`.
    pub is_anomalous: bool,
    /// Per-position negative log-likelihood values.
    pub per_position_nll: Vec<f32>,
}

/// Compact `LogBERT` masked-log-key sequence anomaly encoder for kernel, service, and syscall logs.
#[derive(Debug, Clone, PartialEq)]
pub struct LogBertEncoder {
    /// Model configuration.
    pub config: LogBertConfig,
}

impl LogBertEncoder {
    /// Creates a validated [`LogBertEncoder`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid dimensions or thresholds.
    pub fn new(config: LogBertConfig) -> Result<Self, K3Error> {
        if config.vocab_size == 0
            || config.max_seq_len == 0
            || config.hidden_dim == 0
            || config.num_heads == 0
            || config.num_layers == 0
            || config.hidden_dim % config.num_heads != 0
            || config.top_k_normal == 0
            || !(config.anomaly_ratio_threshold.is_finite()
                && (0.0..=1.0).contains(&config.anomaly_ratio_threshold))
            || !config.norm_eps.is_finite()
            || config.norm_eps <= 0.0
        {
            return Err(ped_err("logbert", "invalid LogBertConfig parameters"));
        }
        Ok(Self { config })
    }

    /// Encodes a log-key sequence into `[log_keys.len() * hidden_dim]` bidirectional hidden states.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on out-of-range keys, sequence overflow, or missing/corrupted weights.
    #[expect(
        clippy::too_many_lines,
        reason = "LogBERT encoder runs embedding lookup and stacked bidirectional attention + FFN layers"
    )]
    pub fn encode_hidden(
        &self,
        log_keys: &[u32],
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        let cfg = &self.config;
        if log_keys.is_empty() || log_keys.len() > cfg.max_seq_len {
            return Err(ped_err(
                "logbert",
                format!(
                    "log_keys len {} must lie within 1..={}",
                    log_keys.len(),
                    cfg.max_seq_len
                ),
            ));
        }
        let seq_len = log_keys.len();
        let hidden = cfg.hidden_dim;
        let head_dim = hidden / cfg.num_heads;

        let tok_embd = resolve_required_tensor(
            weights,
            &["logbert.token_embd.weight".to_owned()],
            "logbert.token_embd.weight",
        )?;
        let pos_embd = resolve_required_tensor(
            weights,
            &["logbert.pos_embd.weight".to_owned()],
            "logbert.pos_embd.weight",
        )?;
        let mut seq_hidden = vec![0.0_f32; seq_len * hidden];
        let mut pos_row = vec![0.0_f32; hidden];
        for (pos, &key) in log_keys.iter().enumerate() {
            if key >= cfg.vocab_size {
                return Err(ped_err(
                    "logbert",
                    format!("log_key {key} >= vocab_size {}", cfg.vocab_size),
                ));
            }
            let row = &mut seq_hidden[pos * hidden..(pos + 1) * hidden];
            dequantize_embedding_row(&tok_embd, key as usize, row)?;
            dequantize_embedding_row(&pos_embd, pos, &mut pos_row)?;
            for (dst, &p) in row.iter_mut().zip(pos_row.iter()) {
                *dst += p;
            }
        }

        let mut normed = vec![0.0_f32; seq_len * hidden];
        let mut q = vec![0.0_f32; seq_len * hidden];
        let mut k = vec![0.0_f32; seq_len * hidden];
        let mut v = vec![0.0_f32; seq_len * hidden];
        let mut attn = vec![0.0_f32; seq_len * hidden];
        let mut proj = vec![0.0_f32; seq_len * hidden];
        let mut ffn_mid = vec![0.0_f32; seq_len * hidden];
        let mut ffn_act = vec![0.0_f32; seq_len * hidden];

        for layer in 0..cfg.num_layers {
            let (n1_w, n1_b) = resolve_required_norm(
                weights,
                &[format!("logbert.layer.{layer}.norm1.weight")],
                &format!("logbert.layer.{layer}.norm1.weight"),
                hidden,
            )?;
            layernorm_seq_compat(
                &mut normed,
                &seq_hidden,
                seq_len,
                hidden,
                &n1_w,
                n1_b.as_deref(),
                cfg.norm_eps,
            )?;

            let wq = resolve_required_tensor(
                weights,
                &[format!("logbert.layer.{layer}.q.weight")],
                &format!("logbert.layer.{layer}.q.weight"),
            )?;
            let wk = resolve_required_tensor(
                weights,
                &[format!("logbert.layer.{layer}.k.weight")],
                &format!("logbert.layer.{layer}.k.weight"),
            )?;
            let wv = resolve_required_tensor(
                weights,
                &[format!("logbert.layer.{layer}.v.weight")],
                &format!("logbert.layer.{layer}.v.weight"),
            )?;
            let wo = resolve_required_tensor(
                weights,
                &[format!("logbert.layer.{layer}.o.weight")],
                &format!("logbert.layer.{layer}.o.weight"),
            )?;
            matmul_any(&mut q, &wq, &normed, seq_len)?;
            matmul_any(&mut k, &wk, &normed, seq_len)?;
            matmul_any(&mut v, &wv, &normed, seq_len)?;
            #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
            let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
            bidirectional_attention_compat(
                &mut attn,
                &q,
                &k,
                &v,
                seq_len,
                cfg.num_heads,
                head_dim,
                None,
                false,
                attn_scale,
            )?;
            matmul_any(&mut proj, &wo, &attn, seq_len)?;
            for (dst, &delta) in seq_hidden.iter_mut().zip(proj.iter()) {
                *dst += delta;
            }

            let (n2_w, n2_b) = resolve_required_norm(
                weights,
                &[format!("logbert.layer.{layer}.norm2.weight")],
                &format!("logbert.layer.{layer}.norm2.weight"),
                hidden,
            )?;
            layernorm_seq_compat(
                &mut normed,
                &seq_hidden,
                seq_len,
                hidden,
                &n2_w,
                n2_b.as_deref(),
                cfg.norm_eps,
            )?;
            let fc1 = resolve_required_tensor(
                weights,
                &[format!("logbert.layer.{layer}.fc1.weight")],
                &format!("logbert.layer.{layer}.fc1.weight"),
            )?;
            let fc2 = resolve_required_tensor(
                weights,
                &[format!("logbert.layer.{layer}.fc2.weight")],
                &format!("logbert.layer.{layer}.fc2.weight"),
            )?;
            let fc1_b = resolve_optional_bias(weights, fc1.name(), &[], hidden)?;
            let fc2_b = resolve_optional_bias(weights, fc2.name(), &[], hidden)?;
            matmul_any(&mut ffn_mid, &fc1, &normed, seq_len)?;
            add_bias_seq_inplace(&mut ffn_mid, fc1_b.as_deref(), seq_len, hidden, fc1.name())?;
            gelu_compat(&mut ffn_act, &ffn_mid)?;
            matmul_any(&mut proj, &fc2, &ffn_act, seq_len)?;
            add_bias_seq_inplace(&mut proj, fc2_b.as_deref(), seq_len, hidden, fc2.name())?;
            for (dst, &delta) in seq_hidden.iter_mut().zip(proj.iter()) {
                *dst += delta;
            }
        }
        Ok(seq_hidden)
    }

    /// Evaluates masked-log-key prediction across `log_keys` and returns anomaly statistics.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if encoding or MLM head projection fails.
    pub fn score_sequence(
        &self,
        log_keys: &[u32],
        weights: &dyn ModelWeights,
    ) -> Result<LogBertAnomalyReport, K3Error> {
        let cfg = &self.config;
        let seq_len = log_keys.len();
        let hidden = cfg.hidden_dim;
        let seq_hidden = self.encode_hidden(log_keys, weights)?;
        let vocab = cfg.vocab_size as usize;

        let mut anomaly_count = 0_usize;
        let mut nll_sum = 0.0_f64;
        let mut per_position_nll = Vec::with_capacity(seq_len);

        for (pos, &true_key) in log_keys.iter().enumerate() {
            let state = &seq_hidden[pos * hidden..(pos + 1) * hidden];
            let mut probs = project_named_head_logits(
                weights,
                state,
                &["logbert.mlm_head.weight".to_owned()],
                &["logbert.mlm_head.bias".to_owned()],
                "logbert.mlm_head.weight",
                Some(vocab),
            )?;
            softmax_checked_inplace(&mut probs, "logbert_mlm")?;
            let true_p = probs[true_key as usize].max(1e-12);
            let nll = -f64::from(true_p).ln();
            nll_sum += nll;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bounded NLL fits cleanly in f32"
            )]
            per_position_nll.push(nll as f32);

            let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let in_top_k = ranked
                .iter()
                .take(cfg.top_k_normal.min(vocab))
                .any(|&(idx, _)| idx == true_key as usize);
            if !in_top_k {
                anomaly_count += 1;
            }
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "bounded sequence length fits cleanly in f32/f64"
        )]
        let anomaly_ratio = (anomaly_count as f32) / (seq_len as f32);
        #[expect(
            clippy::cast_precision_loss,
            reason = "bounded sequence length fits cleanly in f64"
        )]
        let mean_nll_f64 = nll_sum / (seq_len as f64);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "bounded mean NLL fits cleanly in f32"
        )]
        let mean_nll = mean_nll_f64 as f32;

        Ok(LogBertAnomalyReport {
            token_count: u32::try_from(seq_len)
                .map_err(|_| ped_err("logbert", "seq_len overflows u32"))?,
            evaluated_count: u32::try_from(seq_len)
                .map_err(|_| ped_err("logbert", "evaluated_count overflows u32"))?,
            anomaly_count: u32::try_from(anomaly_count)
                .map_err(|_| ped_err("logbert", "anomaly_count overflows u32"))?,
            anomaly_ratio,
            mean_nll,
            is_anomalous: anomaly_ratio > cfg.anomaly_ratio_threshold,
            per_position_nll,
        })
    }
}

/// Normalizes variable immediate constants and branch target addresses inside a disassembly
/// instruction for vocabulary-bounded basic-block similarity encoding.
#[must_use]
pub fn normalize_asm_instruction(raw: &str) -> String {
    let mut parts = Vec::new();
    for (idx, tok) in raw.split_whitespace().enumerate() {
        if idx == 0 {
            parts.push(tok.to_ascii_lowercase());
            continue;
        }
        let cleaned = tok.trim_end_matches(',');
        let suffix = if tok.ends_with(',') { "," } else { "" };
        let norm = if cleaned.starts_with("0x") || cleaned.starts_with("0X") {
            if cleaned.len() >= 8 {
                "<ADDR>"
            } else {
                "<IMM>"
            }
        } else if cleaned.starts_with('#')
            || (cleaned.bytes().all(|b| b.is_ascii_digit() || b == b'-')
                && cleaned.bytes().any(|b| b.is_ascii_digit()))
        {
            "<IMM>"
        } else {
            cleaned
        };
        if suffix.is_empty() {
            parts.push(norm.to_owned());
        } else {
            parts.push(format!("{norm}{suffix}"));
        }
    }
    parts.join(" ")
}

/// Binary disassembly basic-block similarity encoder producing L2-normalized embeddings.
#[derive(Debug, Clone, PartialEq)]
pub struct BasicBlockEncoder {
    /// Underlying compact encoder config (`logbert.*` weights reused for opcode tokens).
    pub encoder: LogBertEncoder,
}

impl BasicBlockEncoder {
    /// Encodes a basic block's normalized instruction token IDs into an L2-normalized vector.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if encoding or L2 normalization fails.
    pub fn embed_block(
        &self,
        opcode_tokens: &[u32],
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        let hidden = self.encoder.config.hidden_dim;
        let seq_len = opcode_tokens.len();
        let seq_states = self.encoder.encode_hidden(opcode_tokens, weights)?;
        let mut pooled = vec![0.0_f32; hidden];
        for pos in 0..seq_len {
            let row = &seq_states[pos * hidden..(pos + 1) * hidden];
            for (dst, &val) in pooled.iter_mut().zip(row.iter()) {
                *dst += val;
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "seq_len fits cleanly in f32")]
        let inv = 1.0_f32 / (seq_len as f32);
        for slot in &mut pooled {
            *slot *= inv;
        }
        l2_normalize_inplace(&mut pooled, "basic_block_embedding")?;
        Ok(pooled)
    }

    /// Computes checked cosine similarity between two basic-block embeddings.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on mismatched, empty, zero-norm, or non-finite inputs.
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, K3Error> {
        cosine_similarity_checked(a, b)
    }
}

fn ped_err(name: &str, reason: impl Into<String>) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: name.to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.into(),
    }
}
