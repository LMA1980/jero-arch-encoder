//! Private on-device sequential recommendation (`SASRec`) and diversity/fatigue-aware calibrated
//! reranking across anime, music, literature, and software action candidates.
//!
//! All user interaction histories are strictly bounded and explicitly clearable in memory.

use core::cmp::Ordering;

use jero_core::{K3Error, ModelWeights};

use crate::kernels_compat::{
    add_bias_seq_inplace, causal_self_attention_compat, cosine_similarity_checked,
    dequantize_embedding_row, dot_product_f32_compat, gelu_compat, layernorm_seq_compat,
    layernorm_seq_inplace, matmul_any,
};
use crate::weights::{resolve_optional_bias, resolve_required_norm, resolve_required_tensor};

/// Default maximum parameter footprint (`100 MiB`) for always-resident local `SASRec` models.
pub const DEFAULT_SASREC_MAX_PARAM_BYTES: usize = 100 * 1024 * 1024;

/// Supported cross-media candidate domains for calibrated reranking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum CandidateDomain {
    /// Anime series, movies, or episodes.
    Anime = 0,
    /// Music tracks, albums, or artists.
    Music = 1,
    /// Books, novels, or chapters.
    Literature = 2,
    /// Software commands or workflow actions.
    SoftwareAction = 3,
}

impl CandidateDomain {
    /// All four canonical candidate domains.
    pub const ALL: [Self; 4] = [
        Self::Anime,
        Self::Music,
        Self::Literature,
        Self::SoftwareAction,
    ];

    /// Returns the canonical snake-case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Anime => "anime",
            Self::Music => "music",
            Self::Literature => "literature",
            Self::SoftwareAction => "software_action",
        }
    }
}

/// Bounded, local-only, explicitly clearable user interaction history buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SasRecState {
    max_seq_len: usize,
    num_items: u32,
    history: Vec<u32>,
}

impl SasRecState {
    /// Creates an empty bounded interaction history buffer.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `max_seq_len == 0` or `num_items == 0`.
    pub fn new(max_seq_len: usize, num_items: u32) -> Result<Self, K3Error> {
        if max_seq_len == 0 || num_items == 0 {
            return Err(rec_err(
                "sasrec_state",
                "max_seq_len and num_items must both be > 0",
            ));
        }
        Ok(Self {
            max_seq_len,
            num_items,
            history: Vec::with_capacity(max_seq_len),
        })
    }

    /// Appends an interaction item ID, evicting the oldest entry if `max_seq_len` is reached.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `item_id >= num_items`.
    pub fn push(&mut self, item_id: u32) -> Result<(), K3Error> {
        if item_id >= self.num_items {
            return Err(rec_err(
                "sasrec_state",
                format!("item_id {item_id} >= num_items {}", self.num_items),
            ));
        }
        if self.history.len() == self.max_seq_len {
            self.history.remove(0);
        }
        self.history.push(item_id);
        Ok(())
    }

    /// Clears all stored local interaction history immediately.
    pub fn clear(&mut self) {
        self.history.clear();
    }

    /// Returns the ordered interaction item IDs (oldest first).
    #[must_use]
    pub fn items(&self) -> &[u32] {
        &self.history
    }
}

/// Configuration for a compact causal self-attentive [`SasRecModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct SasRecConfig {
    /// Total catalog item count (`item_id < num_items`).
    pub num_items: u32,
    /// Maximum sequence length accepted by the causal transformer.
    pub max_seq_len: usize,
    /// Embedding and transformer hidden dimension.
    pub hidden_dim: usize,
    /// Number of causal self-attention blocks.
    pub num_layers: usize,
    /// Number of attention heads (`hidden_dim % num_heads == 0`).
    pub num_heads: usize,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
    /// Maximum permitted serialized weight budget in bytes (`DEFAULT_SASREC_MAX_PARAM_BYTES`).
    pub max_param_bytes: usize,
}

/// Compact causal self-attentive sequential recommender (`SASRec`).
#[derive(Debug, Clone, PartialEq)]
pub struct SasRecModel {
    /// Model architecture configuration.
    pub config: SasRecConfig,
}

impl SasRecModel {
    /// Validates configuration invariants and creates a [`SasRecModel`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, non-divisible head count, or
    /// invalid `norm_eps`.
    pub fn new(config: SasRecConfig) -> Result<Self, K3Error> {
        if config.num_items == 0
            || config.max_seq_len == 0
            || config.hidden_dim == 0
            || config.num_layers == 0
            || config.num_heads == 0
            || config.hidden_dim % config.num_heads != 0
            || !config.norm_eps.is_finite()
            || config.norm_eps <= 0.0
            || config.max_param_bytes == 0
        {
            return Err(rec_err(
                "sasrec",
                "invalid SASRecConfig dimensions or parameters",
            ));
        }
        Ok(Self { config })
    }

    /// Encodes a bounded interaction sequence into causal per-position hidden states
    /// `[history.len() * hidden_dim]`.
    ///
    /// Strict causal masking (`k_pos <= q_pos`) guarantees future items cannot influence earlier
    /// positions.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] on footprint overflow, empty/oversized history, out-of-range item IDs,
    /// or missing/corrupted weights.
    #[expect(
        clippy::too_many_lines,
        reason = "SASRec sequence encoder runs embedding lookup, causal blocks, and final LayerNorm linearly"
    )]
    pub fn encode_sequence(
        &self,
        history: &[u32],
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        let cfg = &self.config;
        if weights.total_weight_bytes() > cfg.max_param_bytes {
            return Err(rec_err(
                "sasrec",
                format!(
                    "weight footprint {} bytes exceeds compact ceiling {} bytes",
                    weights.total_weight_bytes(),
                    cfg.max_param_bytes
                ),
            ));
        }
        if history.is_empty() || history.len() > cfg.max_seq_len {
            return Err(rec_err(
                "sasrec",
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

        let item_embd = resolve_required_tensor(
            weights,
            &["sasrec.item_embd.weight".to_owned()],
            "sasrec.item_embd.weight",
        )?;
        let pos_embd = resolve_required_tensor(
            weights,
            &["sasrec.pos_embd.weight".to_owned()],
            "sasrec.pos_embd.weight",
        )?;
        if item_embd.num_elements() < (cfg.num_items as usize).saturating_mul(hidden)
            || pos_embd.num_elements() < cfg.max_seq_len.saturating_mul(hidden)
        {
            return Err(rec_err(
                "sasrec",
                "item or position embedding table smaller than declared config",
            ));
        }

        let mut seq_hidden = vec![0.0_f32; seq_len * hidden];
        let mut pos_row = vec![0.0_f32; hidden];
        for (pos, &item_id) in history.iter().enumerate() {
            if item_id >= cfg.num_items {
                return Err(rec_err(
                    "sasrec",
                    format!("history item_id {item_id} >= num_items {}", cfg.num_items),
                ));
            }
            let row = &mut seq_hidden[pos * hidden..(pos + 1) * hidden];
            dequantize_embedding_row(&item_embd, item_id as usize, row)?;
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
                &[format!("sasrec.layer.{layer}.norm1.weight")],
                &format!("sasrec.layer.{layer}.norm1.weight"),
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
                &[format!("sasrec.layer.{layer}.q.weight")],
                &format!("sasrec.layer.{layer}.q.weight"),
            )?;
            let wk = resolve_required_tensor(
                weights,
                &[format!("sasrec.layer.{layer}.k.weight")],
                &format!("sasrec.layer.{layer}.k.weight"),
            )?;
            let wv = resolve_required_tensor(
                weights,
                &[format!("sasrec.layer.{layer}.v.weight")],
                &format!("sasrec.layer.{layer}.v.weight"),
            )?;
            let wo = resolve_required_tensor(
                weights,
                &[format!("sasrec.layer.{layer}.o.weight")],
                &format!("sasrec.layer.{layer}.o.weight"),
            )?;

            matmul_any(&mut q, &wq, &normed, seq_len)?;
            matmul_any(&mut k, &wk, &normed, seq_len)?;
            matmul_any(&mut v, &wv, &normed, seq_len)?;
            causal_self_attention_compat(
                &mut attn,
                &q,
                &k,
                &v,
                seq_len,
                cfg.num_heads,
                head_dim,
                0.0,
            )?;
            matmul_any(&mut proj, &wo, &attn, seq_len)?;
            for (dst, &delta) in seq_hidden.iter_mut().zip(proj.iter()) {
                *dst += delta;
            }

            let (n2_w, n2_b) = resolve_required_norm(
                weights,
                &[format!("sasrec.layer.{layer}.norm2.weight")],
                &format!("sasrec.layer.{layer}.norm2.weight"),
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
                &[format!("sasrec.layer.{layer}.fc1.weight")],
                &format!("sasrec.layer.{layer}.fc1.weight"),
            )?;
            let fc2 = resolve_required_tensor(
                weights,
                &[format!("sasrec.layer.{layer}.fc2.weight")],
                &format!("sasrec.layer.{layer}.fc2.weight"),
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

        let (fn_w, fn_b) = resolve_required_norm(
            weights,
            &["sasrec.final_norm.weight".to_owned()],
            "sasrec.final_norm.weight",
            hidden,
        )?;
        layernorm_seq_inplace(
            &mut seq_hidden,
            seq_len,
            hidden,
            &fn_w,
            fn_b.as_deref(),
            cfg.norm_eps,
        )?;
        Ok(seq_hidden)
    }

    /// Scores each candidate item against the final causal sequence state via dot product.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if sequence encoding fails or any candidate ID is out of range.
    pub fn score_candidates(
        &self,
        history: &[u32],
        candidates: &[u32],
        weights: &dyn ModelWeights,
    ) -> Result<Vec<(u32, f32)>, K3Error> {
        let hidden = self.config.hidden_dim;
        let seq_states = self.encode_sequence(history, weights)?;
        let last_state = &seq_states[(history.len() - 1) * hidden..];
        let item_embd = resolve_required_tensor(
            weights,
            &["sasrec.item_embd.weight".to_owned()],
            "sasrec.item_embd.weight",
        )?;

        let mut cand_emb = vec![0.0_f32; hidden];
        let mut out = Vec::with_capacity(candidates.len());
        for &cid in candidates {
            if cid >= self.config.num_items {
                return Err(rec_err(
                    "sasrec",
                    format!(
                        "candidate item_id {cid} >= num_items {}",
                        self.config.num_items
                    ),
                ));
            }
            dequantize_embedding_row(&item_embd, cid as usize, &mut cand_emb)?;
            let score = dot_product_f32_compat(last_state, &cand_emb);
            if !score.is_finite() {
                return Err(rec_err(
                    "sasrec",
                    "non-finite SASRec candidate affinity score",
                ));
            }
            out.push((cid, score));
        }
        Ok(out)
    }

    /// Returns the deterministic top-`k` candidate `(item_id, score)` pairs, breaking ties by
    /// ascending canonical `item_id`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if scoring fails.
    pub fn top_k(
        &self,
        history: &[u32],
        candidates: &[u32],
        k: usize,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<(u32, f32)>, K3Error> {
        let mut scored = self.score_candidates(history, candidates, weights)?;
        scored.sort_by(|a, b| match b.1.total_cmp(&a.1) {
            Ordering::Equal => a.0.cmp(&b.0),
            ord => ord,
        });
        scored.truncate(k);
        Ok(scored)
    }
}

/// Computes deterministic binary-relevance `NDCG@k` in `[0.0, 1.0]`.
#[must_use]
pub fn ndcg_at_k(ranked_ids: &[u32], relevant_ids: &[u32], k: usize) -> f32 {
    if k == 0 || ranked_ids.is_empty() || relevant_ids.is_empty() {
        return 0.0;
    }
    let mut dcg = 0.0_f64;
    for (idx, &id) in ranked_ids.iter().take(k).enumerate() {
        if relevant_ids.contains(&id) {
            #[expect(clippy::cast_precision_loss, reason = "rank index fits cleanly in f64")]
            let denom = ((idx + 2) as f64).log2();
            dcg += 1.0 / denom;
        }
    }
    let ideal_hits = relevant_ids.len().min(k);
    let mut idcg = 0.0_f64;
    for idx in 0..ideal_hits {
        #[expect(clippy::cast_precision_loss, reason = "rank index fits cleanly in f64")]
        let denom = ((idx + 2) as f64).log2();
        idcg += 1.0 / denom;
    }
    if idcg <= 0.0 {
        0.0
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "NDCG ratio lies strictly in [0.0, 1.0]"
        )]
        {
            (dcg / idcg).clamp(0.0, 1.0) as f32
        }
    }
}

/// Candidate item evaluated by [`DiversityReranker`].
#[derive(Debug, Clone, PartialEq)]
pub struct RerankCandidate {
    /// Canonical stable item identifier used for tie-breaking.
    pub item_id: u32,
    /// Cross-media domain category.
    pub domain: CandidateDomain,
    /// Base relevance score (finite).
    pub base_score: f32,
    /// Optional categorical tags used for Jaccard similarity when embeddings are absent.
    pub tags: Vec<u32>,
    /// Optional dense feature embedding used for cosine similarity.
    pub embedding: Option<Vec<f32>>,
}

/// Tunable controls for MMR diversity, repeat cooldown fatigue, and domain calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiversityRerankConfig {
    /// Relevance vs diversity trade-off in `0.0..=1.0` (`1.0` = pure relevance, `0.0` = pure diversity).
    pub diversity_lambda: f32,
    /// Number of most recent history entries penalized for repetition.
    pub cooldown_window: usize,
    /// Score penalty subtracted for items appearing within the cooldown window (`>= 0.0`).
    pub repeat_penalty: f32,
    /// Strength of proportional domain calibration bonus (`>= 0.0`).
    pub calibration_weight: f32,
    /// Target domain share proportions `[anime, music, literature, software_action]`.
    pub target_domain_shares: [f32; 4],
}

impl Default for DiversityRerankConfig {
    fn default() -> Self {
        Self {
            diversity_lambda: 0.7,
            cooldown_window: 5,
            repeat_penalty: 0.5,
            calibration_weight: 0.1,
            target_domain_shares: [0.25, 0.25, 0.25, 0.25],
        }
    }
}

/// Diversity, fatigue, and domain-calibration post-scoring reranker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiversityReranker {
    /// Active reranking configuration.
    pub config: DiversityRerankConfig,
}

impl DiversityReranker {
    /// Creates a validated [`DiversityReranker`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if parameters are non-finite or out of range.
    pub fn new(config: DiversityRerankConfig) -> Result<Self, K3Error> {
        if !(config.diversity_lambda.is_finite() && (0.0..=1.0).contains(&config.diversity_lambda))
        {
            return Err(rec_err(
                "diversity_reranker",
                "diversity_lambda must be finite in 0.0..=1.0",
            ));
        }
        if !(config.repeat_penalty.is_finite() && config.repeat_penalty >= 0.0) {
            return Err(rec_err(
                "diversity_reranker",
                "repeat_penalty must be finite and >= 0.0",
            ));
        }
        if !(config.calibration_weight.is_finite() && config.calibration_weight >= 0.0) {
            return Err(rec_err(
                "diversity_reranker",
                "calibration_weight must be finite and >= 0.0",
            ));
        }
        let share_sum: f32 = config.target_domain_shares.iter().sum();
        if !config
            .target_domain_shares
            .iter()
            .all(|s| s.is_finite() && *s >= 0.0)
            || share_sum <= 0.0
        {
            return Err(rec_err(
                "diversity_reranker",
                "target_domain_shares must be non-negative finite values with positive sum",
            ));
        }
        Ok(Self { config })
    }

    /// Reranks `candidates` using greedy MMR, recent-history cooldown fatigue suppression, and
    /// domain calibration with deterministic ascending `item_id` tie-breaking.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if any candidate score is non-finite or embeddings
    /// have incompatible dimensions.
    pub fn rerank(
        &self,
        candidates: &[RerankCandidate],
        recent_history: &[u32],
        top_k: usize,
    ) -> Result<Vec<(u32, f32)>, K3Error> {
        if candidates.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        for c in candidates {
            if !c.base_score.is_finite() {
                return Err(rec_err(
                    "diversity_reranker",
                    "candidate base_score must be finite",
                ));
            }
        }
        let cooldown_start = recent_history
            .len()
            .saturating_sub(self.config.cooldown_window);
        let cooldown_slice = &recent_history[cooldown_start..];
        let share_sum: f32 = self.config.target_domain_shares.iter().sum();
        let target_norm = [
            self.config.target_domain_shares[0] / share_sum,
            self.config.target_domain_shares[1] / share_sum,
            self.config.target_domain_shares[2] / share_sum,
            self.config.target_domain_shares[3] / share_sum,
        ];

        let mut remaining: Vec<usize> = (0..candidates.len()).collect();
        let mut selected: Vec<(usize, f32)> = Vec::with_capacity(top_k.min(candidates.len()));
        let mut domain_counts = [0_usize; 4];

        while selected.len() < top_k && !remaining.is_empty() {
            let mut best_pos = 0_usize;
            let mut best_id = u32::MAX;
            let mut best_score = f32::NEG_INFINITY;
            #[expect(
                clippy::cast_precision_loss,
                reason = "bounded recommendation list length fits cleanly in f32"
            )]
            let next_total = (selected.len() + 1) as f32;

            for (pos, &cand_idx) in remaining.iter().enumerate() {
                let cand = &candidates[cand_idx];
                let penalty = if cooldown_slice.contains(&cand.item_id) {
                    self.config.repeat_penalty
                } else {
                    0.0
                };
                let rel = cand.base_score - penalty;

                let mut max_sim = 0.0_f32;
                for &(sel_idx, _) in &selected {
                    let sim = candidate_similarity(cand, &candidates[sel_idx])?;
                    if sim > max_sim {
                        max_sim = sim;
                    }
                }

                let d_idx = cand.domain as usize;
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "bounded domain count fits cleanly in f32"
                )]
                let cur_share = (domain_counts[d_idx] as f32) / next_total;
                let cal_bonus = (target_norm[d_idx] - cur_share).max(0.0);

                let mmr = self.config.diversity_lambda * rel
                    - (1.0 - self.config.diversity_lambda) * max_sim
                    + self.config.calibration_weight * cal_bonus;

                let better = match mmr.total_cmp(&best_score) {
                    Ordering::Greater => true,
                    Ordering::Equal => cand.item_id < best_id,
                    Ordering::Less => false,
                };
                if better {
                    best_score = mmr;
                    best_id = cand.item_id;
                    best_pos = pos;
                }
            }

            let chosen_idx = remaining.remove(best_pos);
            domain_counts[candidates[chosen_idx].domain as usize] += 1;
            selected.push((chosen_idx, best_score));
        }

        Ok(selected
            .into_iter()
            .map(|(idx, s)| (candidates[idx].item_id, s))
            .collect())
    }
}

fn candidate_similarity(a: &RerankCandidate, b: &RerankCandidate) -> Result<f32, K3Error> {
    if let (Some(ea), Some(eb)) = (&a.embedding, &b.embedding) {
        return cosine_similarity_checked(ea, eb).map(|s| s.max(0.0));
    }
    if a.tags.is_empty() && b.tags.is_empty() {
        return Ok(if a.domain == b.domain { 0.5 } else { 0.0 });
    }
    let mut intersection = 0_usize;
    let mut union_tags = a.tags.clone();
    union_tags.sort_unstable();
    union_tags.dedup();
    let mut b_tags = b.tags.clone();
    b_tags.sort_unstable();
    b_tags.dedup();
    for t in &b_tags {
        if union_tags.binary_search(t).is_ok() {
            intersection += 1;
        }
    }
    let union_len = union_tags.len() + b_tags.len() - intersection;
    if union_len == 0 {
        return Ok(0.0);
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "tag set sizes fit cleanly in f32"
    )]
    let jaccard = (intersection as f32) / (union_len as f32);
    Ok(jaccard)
}

fn rec_err(name: &str, reason: impl Into<String>) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: name.to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.into(),
    }
}
