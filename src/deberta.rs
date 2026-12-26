//! Zero-KV `DeBERTa-v3` disentangled-attention encoder recipe (`deberta-v3`).
//!
//! Computes single-pass bidirectional attention with log-bucketed relative position bias
//! (`c2c + c2p + p2c`) via `deberta_disentangled_attention_f32` and strict ADR-045 fail-closed
//! weight hydration (`token_embd.weight`, `rel_embeddings.weight`, per-layer norms/Q/K/V/O/FFN,
//! and classifier head) without KV cache allocation.

use jero_core::{
    ArchRecipe, EmbeddingPooling, ExecutionContext, K3Error, ModelMetadata, ModelWeights,
    QuantType, X100_CLUSTER_MASK,
};

use crate::kernels_compat::{
    add_bias_seq_inplace, compute_deberta_rel_pos_bucket_compat,
    deberta_disentangled_attention_compat, decode_norm_weights, dequantize_embedding_row,
    gelu_compat, layernorm_compat, layernorm_seq_inplace, matmul_any,
};
use crate::weights::{
    apply_optional_final_norm, attn_k_candidates, attn_norm_candidates, attn_output_candidates,
    attn_q_candidates, attn_v_candidates, embed_encoder_sequence, ffn_down_candidates,
    ffn_norm_candidates, ffn_up_candidates, find_tensor_desc, infer_num_labels_from_metadata,
    maybe_finalize_embedding_output, project_classifier_logits_with_options, resolve_optional_bias,
    resolve_optional_tensor, resolve_required_norm, resolve_required_tensor,
};

pub(crate) const DEBERTA_NORM_EPS: f32 = 1e-7;

/// Zero-KV `DeBERTa-v3` disentangled-attention encoder classification recipe.
///
/// Enforces a `Q8_0` / `F16` / `BF16` / `F32` precision floor and produces 3-way `[CLS]` softmax
/// probabilities (`BENIGN`, `INJECTION`, `JAILBREAK`) or dense `[CLS]` embeddings when an
/// `embedding_output` buffer is attached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebertaV3Recipe {
    /// Number of encoder layers.
    pub num_layers: usize,
    /// Model hidden dimension.
    pub hidden_dim: usize,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Per-head dimension (`hidden_dim / n_heads`).
    pub head_dim: usize,
    /// Maximum relative position bucket distance `k` (`2 * k` buckets).
    pub max_relative_positions: usize,
    /// Number of classification labels (`3` by default: `BENIGN`, `INJECTION`, `JAILBREAK`).
    pub num_labels: usize,
}

impl Default for DebertaV3Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl DebertaV3Recipe {
    /// Creates a default `DeBERTa-v3` guardrail classification recipe (`12` layers, `768` hidden,
    /// `12` heads, `3` `[CLS]` classes).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 12,
            hidden_dim: 768,
            n_heads: 12,
            head_dim: 64,
            max_relative_positions: 256,
            num_labels: 3,
        }
    }

    /// Returns the default `X100`-only cluster affinity bitmask (`0x00FF`) for `DeBERTa-v3` guards.
    #[must_use]
    pub const fn default_cluster_mask() -> u64 {
        X100_CLUSTER_MASK
    }

    /// Hydrates a [`DebertaV3Recipe`] from optional `GGUF` or `SafeTensors` [`ModelMetadata`].
    #[must_use]
    pub fn from_metadata(metadata: Option<&ModelMetadata>) -> Self {
        let mut recipe = Self::new();
        let Some(meta) = metadata else {
            return recipe;
        };

        if meta.layer_count() > 0 {
            recipe.num_layers = meta.layer_count();
        }
        if meta.embedding_dim() > 0 {
            recipe.hidden_dim = meta.embedding_dim();
        } else if let Some(embd) = find_tensor_desc(meta.tensors(), "token_embd.weight")
            && embd.shape().len() == 2
            && embd.shape()[0] > 0
        {
            recipe.hidden_dim = embd.shape()[0];
        } else {
            for hf_name in [
                "deberta.embeddings.word_embeddings.weight",
                "embeddings.word_embeddings.weight",
            ] {
                if let Some(embd) = find_tensor_desc(meta.tensors(), hf_name)
                    && embd.shape().len() == 2
                    && embd.shape()[1] > 0
                {
                    recipe.hidden_dim = embd.shape()[1];
                    break;
                }
            }
        }

        if meta.head_count() > 0 {
            recipe.n_heads = meta.head_count().min(recipe.hidden_dim).max(1);
        } else if recipe.hidden_dim % recipe.n_heads != 0 {
            recipe.n_heads = if recipe.hidden_dim % 4 == 0 { 4 } else { 1 };
        }
        recipe.head_dim = (recipe.hidden_dim / recipe.n_heads).max(1);

        for rel_name in rel_embeddings_candidates() {
            if let Some(rel) = find_tensor_desc(meta.tensors(), &rel_name)
                && rel.shape().len() == 2
            {
                let buckets = if rel.shape()[1] == recipe.hidden_dim {
                    rel.shape()[0]
                } else {
                    rel.shape()[1]
                };
                if buckets >= 2 {
                    recipe.max_relative_positions = buckets / 2;
                    break;
                }
            }
        }

        if let Some(labels) = infer_num_labels_from_metadata(meta, recipe.hidden_dim) {
            recipe.num_labels = labels;
        }

        recipe
    }

    /// Executes the zero-KV `DeBERTa-v3` disentangled-attention encoder stack over `tokens`
    /// (with optional `segment_ids`), returning unpooled `[tokens.len() * hidden_dim]` hidden states.
    #[expect(
        clippy::too_many_lines,
        reason = "coordinates DeBERTa-v3 embedding, relative bucket prep, and cached/uncached layer execution"
    )]
    pub(crate) fn encode_sequence(
        &self,
        tokens: &[u32],
        segment_ids: Option<&[u32]>,
        n_ctx: usize,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        if tokens.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "deberta-v3".to_owned(),
                reason: "DeBERTa-v3 prompt_tokens cannot be empty".to_owned(),
            });
        }

        let seq_len = tokens.len();
        if seq_len > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: seq_len,
                max_context_tokens: n_ctx,
            });
        }

        if self.num_layers == 0
            || self.hidden_dim == 0
            || self.n_heads == 0
            || self.head_dim == 0
            || self.max_relative_positions == 0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "deberta-v3".to_owned(),
                reason: format!(
                    "invalid DeBERTa-v3 geometry: layers={}, hidden={}, heads={}, head_dim={}, max_rel={}",
                    self.num_layers,
                    self.hidden_dim,
                    self.n_heads,
                    self.head_dim,
                    self.max_relative_positions
                ),
            });
        }

        let hidden_dim = self.hidden_dim;
        let attn_dim = self.n_heads * self.head_dim;

        let mut seq_hidden = embed_encoder_sequence(
            weights,
            tokens,
            segment_ids,
            hidden_dim,
            false,
            DEBERTA_NORM_EPS,
        )?;
        let rel_pos = DebertaRelPosBuffers::build_cached(
            weights,
            seq_len,
            attn_dim,
            self.max_relative_positions,
        )?;

        thread_local! {
            static TL_DEBERTA_SCRATCH: core::cell::RefCell<DebertaLayerScratch> =
                core::cell::RefCell::new(DebertaLayerScratch::new());
        }
        let mut run_layers = |scratch: &mut DebertaLayerScratch| -> Result<(), K3Error> {
            #[cfg(all(
                feature = "with-kernels",
                target_os = "macos",
                target_arch = "aarch64",
                not(miri)
            ))]
            let cached_model =
                DebertaCachedModel::get_or_build(weights, self.num_layers, hidden_dim, attn_dim)?;
            #[cfg(all(
                feature = "with-kernels",
                target_os = "macos",
                target_arch = "aarch64",
                not(miri)
            ))]
            if let Some(ref cm) = cached_model
                && seq_len >= 16
                && hidden_dim >= 256
                && attn_dim == hidden_dim
                && !cm.layers.is_empty()
                && deberta_run_mps_chain(
                    cm,
                    seq_len,
                    hidden_dim,
                    self.n_heads,
                    self.head_dim,
                    &rel_pos,
                    &mut seq_hidden,
                    scratch,
                )?
            {
                if let Some((ref nw, ref nb)) = cm.final_norm {
                    layernorm_seq_inplace(
                        &mut seq_hidden,
                        seq_len,
                        hidden_dim,
                        nw,
                        nb.as_deref(),
                        DEBERTA_NORM_EPS,
                    )?;
                }
                return Ok(());
            }
            for layer in 0..self.num_layers {
                #[cfg(all(
                    feature = "with-kernels",
                    target_os = "macos",
                    target_arch = "aarch64",
                    not(miri)
                ))]
                if let Some(ref cm) = cached_model {
                    deberta_run_layer_cached(
                        &cm.layers[layer],
                        seq_len,
                        hidden_dim,
                        self.n_heads,
                        self.head_dim,
                        &rel_pos,
                        &mut seq_hidden,
                        weights,
                        scratch,
                    )?;
                    continue;
                }
                deberta_run_layer(
                    layer,
                    seq_len,
                    hidden_dim,
                    self.n_heads,
                    self.head_dim,
                    &rel_pos,
                    &mut seq_hidden,
                    weights,
                    scratch,
                )?;
            }

            #[cfg(all(
                feature = "with-kernels",
                target_os = "macos",
                target_arch = "aarch64",
                not(miri)
            ))]
            if let Some(ref cm) = cached_model {
                if let Some((ref nw, ref nb)) = cm.final_norm {
                    layernorm_seq_inplace(
                        &mut seq_hidden,
                        seq_len,
                        hidden_dim,
                        nw,
                        nb.as_deref(),
                        DEBERTA_NORM_EPS,
                    )?;
                }
                return Ok(());
            }

            apply_optional_final_norm(
                weights,
                &mut seq_hidden,
                seq_len,
                hidden_dim,
                DEBERTA_NORM_EPS,
            )
        };
        let res = TL_DEBERTA_SCRATCH.try_with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                Some(run_layers(&mut scratch))
            } else {
                None
            }
        });
        if let Ok(Some(r)) = res {
            r?;
        } else {
            let mut local = DebertaLayerScratch::new();
            run_layers(&mut local)?;
        }
        Ok(seq_hidden)
    }
}

/// Precomputed disentangled relative-position index table and hydrated position embedding tables
/// for `DeBERTa-v3`.
#[derive(Debug, Clone, PartialEq)]
pub struct DebertaRelPosBuffers {
    /// Flattened `[seq_len, seq_len]` relative position bucket index map.
    pub rel_pos_buckets: Vec<usize>,
    /// `u32` copy of `rel_pos_buckets` for GPU `Metal` / `MPS` shaders.
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    rel_buckets_u32: Vec<u32>,
    /// Minimum bucket index observed in `rel_pos_buckets`.
    pub min_bucket: usize,
    /// Maximum bucket index observed in `rel_pos_buckets`.
    pub max_bucket: usize,
    /// Query-side relative position embeddings `[2 * max_rel, attn_dim]`.
    pub q_pos_buf: Vec<f32>,
    /// Key-side relative position embeddings `[2 * max_rel, attn_dim]`.
    pub k_pos_buf: Vec<f32>,
}

fn rel_embeddings_candidates() -> Vec<String> {
    [
        "rel_embeddings.weight",
        "deberta.encoder.rel_embeddings.weight",
        "encoder.rel_embeddings.weight",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn rel_embeddings_norm_candidates() -> Vec<String> {
    [
        "rel_embeddings_norm.weight",
        "deberta.encoder.RelEmbeddings.LayerNorm.weight",
        "encoder.RelEmbeddings.LayerNorm.weight",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn sample_bytes_hash(raw: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (raw.len() as u64);
    let step = (raw.len() / 256).max(1);
    for &b in raw.iter().step_by(step) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let tail = raw.len().saturating_sub(64);
    for &b in &raw[tail..] {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct RelPosCacheKey {
    seq_len: usize,
    attn_dim: usize,
    max_rel: usize,
    rel_ptr: usize,
    rel_len: usize,
    rel_hash: u64,
    norm_ptr: usize,
    norm_len: usize,
    norm_hash: u64,
}

impl DebertaRelPosBuffers {
    /// Cached variant of [`Self::build`] avoiding repeated `logf` bucket maps and `rel_embeddings`
    /// row decoding/LayerNorm across forward passes sharing immutable model weights (`>= 16 KiB`).
    fn build_cached(
        weights: &dyn ModelWeights,
        seq_len: usize,
        attn_dim: usize,
        max_rel: usize,
    ) -> Result<std::sync::Arc<Self>, K3Error> {
        use std::collections::HashMap;
        use std::sync::{Arc, OnceLock, RwLock};
        static CACHE: OnceLock<RwLock<HashMap<RelPosCacheKey, Arc<DebertaRelPosBuffers>>>> =
            OnceLock::new();

        if seq_len == 0 || attn_dim == 0 || max_rel == 0 {
            return Self::build(weights, seq_len, attn_dim, max_rel).map(Arc::new);
        }
        let rel_view = resolve_required_tensor(
            weights,
            &rel_embeddings_candidates(),
            "rel_embeddings.weight",
        )?;
        let rel_raw = rel_view.as_bytes();
        if rel_raw.len() < 16_384 {
            return Self::build(weights, seq_len, attn_dim, max_rel).map(Arc::new);
        }
        let (norm_ptr, norm_len, norm_hash) =
            match resolve_optional_tensor(weights, &rel_embeddings_norm_candidates())? {
                Some(nv) => {
                    let nb = nv.as_bytes();
                    (nb.as_ptr() as usize, nb.len(), sample_bytes_hash(nb))
                }
                None => (0, 0, 0),
            };
        let key = RelPosCacheKey {
            seq_len,
            attn_dim,
            max_rel,
            rel_ptr: rel_raw.as_ptr() as usize,
            rel_len: rel_raw.len(),
            rel_hash: sample_bytes_hash(rel_raw),
            norm_ptr,
            norm_len,
            norm_hash,
        };
        let map = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
        if let Ok(guard) = map.read()
            && let Some(hit) = guard.get(&key)
        {
            return Ok(Arc::clone(hit));
        }
        let built = Arc::new(Self::build(weights, seq_len, attn_dim, max_rel)?);
        if let Ok(mut guard) = map.write() {
            if guard.len() >= 64 {
                guard.clear();
            }
            guard.insert(key, Arc::clone(&built));
        }
        Ok(built)
    }

    /// Hydrates relative position bucket indices and `rel_embeddings.weight` strictly from
    /// `weights`, failing closed with [`K3Error::TensorBoundsError`] when absent or undersized.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `seq_len == 0`, `attn_dim == 0`, `max_rel == 0`,
    /// `rel_embeddings.weight` is missing/truncated/corrupted, or its row count is smaller than
    /// `2 * max_rel`.
    #[expect(
        clippy::too_many_lines,
        reason = "builds and validates DeBERTa relative position buckets and embeddings"
    )]
    pub fn build(
        weights: &dyn ModelWeights,
        seq_len: usize,
        attn_dim: usize,
        max_rel: usize,
    ) -> Result<Self, K3Error> {
        if seq_len == 0 || attn_dim == 0 || max_rel == 0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "rel_embeddings.weight".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!(
                    "DeBERTa-v3 relative position dimensions must be non-zero (seq={seq_len}, attn_dim={attn_dim}, max_rel={max_rel})"
                ),
            });
        }

        let num_buckets = max_rel * 2;
        let mut rel_pos_buckets = vec![0_usize; seq_len * seq_len];
        for q_idx in 0..seq_len {
            for k_idx in 0..seq_len {
                let bucket = compute_deberta_rel_pos_bucket_compat(q_idx, k_idx, max_rel);
                rel_pos_buckets[q_idx * seq_len + k_idx] = bucket.min(num_buckets - 1);
            }
        }

        let rel_view = resolve_required_tensor(
            weights,
            &rel_embeddings_candidates(),
            "rel_embeddings.weight",
        )?;
        let pos_len =
            num_buckets
                .checked_mul(attn_dim)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: rel_view.name().to_owned(),
                    offset: rel_view.offset(),
                    byte_len: rel_view.byte_len(),
                    buffer_len: rel_view.as_bytes().len(),
                    reason: "rel_embeddings buffer dimension overflowed usize".to_owned(),
                })?;
        if rel_view.num_elements() < pos_len || rel_view.num_elements() % attn_dim != 0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: rel_view.name().to_owned(),
                offset: rel_view.offset(),
                byte_len: rel_view.byte_len(),
                buffer_len: rel_view.as_bytes().len(),
                reason: format!(
                    "rel_embeddings elements ({}) must be a multiple of attn_dim ({attn_dim}) and >= {pos_len}",
                    rel_view.num_elements()
                ),
            });
        }

        let mut q_pos_buf = vec![0.0_f32; pos_len];
        let mut row = vec![0.0_f32; attn_dim];
        for b in 0..num_buckets {
            dequantize_embedding_row(&rel_view, b, &mut row)?;
            q_pos_buf[b * attn_dim..(b + 1) * attn_dim].copy_from_slice(&row);
        }

        if let Some(norm_view) =
            resolve_optional_tensor(weights, &rel_embeddings_norm_candidates())?
        {
            let mut norm_w = vec![0.0_f32; attn_dim];
            decode_norm_weights(&norm_view, &mut norm_w)?;
            let norm_b = resolve_optional_bias(weights, norm_view.name(), &[], attn_dim)?;
            let mut normed = vec![0.0_f32; attn_dim];
            for b in 0..num_buckets {
                let dst = &mut q_pos_buf[b * attn_dim..(b + 1) * attn_dim];
                layernorm_compat(
                    &mut normed,
                    dst,
                    &norm_w,
                    norm_b.as_deref(),
                    DEBERTA_NORM_EPS,
                )?;
                dst.copy_from_slice(&normed);
            }
        }

        let k_pos_buf = q_pos_buf.clone();
        #[cfg(all(feature = "with-kernels", not(miri)))]
        if !jero_kernels_rvv::is_f32_slice_finite_fast(&q_pos_buf)
            || !jero_kernels_rvv::is_f32_slice_finite_fast(&k_pos_buf)
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "deberta-v3".to_owned(),
                reason: "non-finite value in relative position embeddings".to_owned(),
            });
        }
        let (min_bucket, max_bucket) = rel_pos_buckets
            .iter()
            .copied()
            .fold((num_buckets - 1, 0_usize), |(mn, mx), b| {
                (mn.min(b), mx.max(b))
            });
        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        let rel_buckets_u32: Vec<u32> = rel_pos_buckets
            .iter()
            .map(|&b| u32::try_from(b).unwrap_or(0))
            .collect();
        Ok(Self {
            rel_pos_buckets,
            #[cfg(all(
                feature = "with-kernels",
                target_os = "macos",
                target_arch = "aarch64",
                not(miri)
            ))]
            rel_buckets_u32,
            min_bucket,
            max_bucket,
            q_pos_buf,
            k_pos_buf,
        })
    }
}

fn softmax_probabilities_inplace(logits: &mut [f32]) -> Result<(), K3Error> {
    if logits.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "classifier_logits".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "cannot apply softmax to empty logits slice".to_owned(),
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in logits.iter() {
        if !v.is_finite() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "deberta-v3".to_owned(),
                reason: format!("non-finite DeBERTa-v3 classification logit: {v}"),
            });
        }
        max_val = max_val.max(f64::from(v));
    }
    let mut sum_exp = 0.0_f64;
    let mut exps = Vec::with_capacity(logits.len());
    for &v in logits.iter() {
        let e = (f64::from(v) - max_val).exp();
        sum_exp += e;
        exps.push(e);
    }
    let inv_sum = if sum_exp > 0.0 && sum_exp.is_finite() {
        1.0_f64 / sum_exp
    } else {
        #[expect(clippy::cast_precision_loss, reason = "small label count fits f64")]
        {
            1.0_f64 / (logits.len() as f64)
        }
    };
    for (slot, e) in logits.iter_mut().zip(exps) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "softmax probability is strictly inside [0.0, 1.0]"
        )]
        {
            *slot = (e * inv_sum) as f32;
        }
    }
    Ok(())
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
struct DebertaCachedLayer {
    attn_norm_w: Vec<f32>,
    attn_norm_b: Option<Vec<f32>>,
    qkv_w: Vec<f32>,
    qkv_b: Option<Vec<f32>>,
    attn_out_w: Vec<f32>,
    attn_out_b: Option<Vec<f32>>,
    ffn_norm_w: Vec<f32>,
    ffn_norm_b: Option<Vec<f32>>,
    ffn_dim: usize,
    ffn_up_w: Vec<f32>,
    ffn_up_b: Option<Vec<f32>>,
    ffn_down_w: Vec<f32>,
    ffn_down_b: Option<Vec<f32>>,
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct DebertaCacheKey {
    num_layers: usize,
    hidden_dim: usize,
    attn_dim: usize,
    tensor_count: usize,
    total_weight_bytes: usize,
    lead_ptr: usize,
    lead_len: usize,
    lead_hash: u64,
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
struct DebertaCachedModel {
    layers: Vec<DebertaCachedLayer>,
    final_norm: Option<(Vec<f32>, Option<Vec<f32>>)>,
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
impl DebertaCachedModel {
    fn copy_f32_checked(
        view: &jero_core::TensorView<'_>,
        expected_elems: usize,
    ) -> Result<Option<Vec<f32>>, K3Error> {
        if view.quant() != QuantType::F32 || view.num_elements() != expected_elems {
            return Ok(None);
        }
        let raw = view.as_bytes();
        let req = expected_elems * 4;
        if raw.len() < req {
            return Ok(None);
        }
        let mut out = vec![0.0_f32; expected_elems];
        for (dst, chunk) in out.iter_mut().zip(raw[..req].chunks_exact(4)) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: view.name().to_owned(),
                    offset: 0,
                    byte_len: 4,
                    buffer_len: raw.len(),
                    reason: format!("non-finite F32 weight value {v}"),
                });
            }
            *dst = v;
        }
        Ok(Some(out))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "extracts and caches DeBERTa layer projections, biases, and LayerNorm parameters"
    )]
    fn get_or_build(
        weights: &dyn ModelWeights,
        num_layers: usize,
        hidden_dim: usize,
        attn_dim: usize,
    ) -> Result<Option<std::sync::Arc<Self>>, K3Error> {
        use std::collections::HashMap;
        use std::sync::{Arc, OnceLock, RwLock};
        static CACHE: OnceLock<RwLock<HashMap<DebertaCacheKey, Arc<DebertaCachedModel>>>> =
            OnceLock::new();

        let q0 = resolve_required_tensor(weights, &attn_q_candidates(0), "blk.0.attn_q.weight")?;
        let raw0 = q0.as_bytes();
        if q0.quant() != QuantType::F32 || raw0.len() < 16_384 {
            return Ok(None);
        }
        let key = DebertaCacheKey {
            num_layers,
            hidden_dim,
            attn_dim,
            tensor_count: weights.tensor_count(),
            total_weight_bytes: weights.total_weight_bytes(),
            lead_ptr: raw0.as_ptr() as usize,
            lead_len: raw0.len(),
            lead_hash: sample_bytes_hash(raw0),
        };
        let map = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
        if let Ok(guard) = map.read()
            && let Some(hit) = guard.get(&key)
        {
            return Ok(Some(Arc::clone(hit)));
        }

        let mut layers = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let (attn_norm_w, attn_norm_b) = resolve_required_norm(
                weights,
                &attn_norm_candidates(layer),
                &format!("blk.{layer}.attn_norm.weight"),
                hidden_dim,
            )?;
            let q_w = resolve_required_tensor(
                weights,
                &attn_q_candidates(layer),
                &format!("blk.{layer}.attn_q.weight"),
            )?;
            let k_w = resolve_required_tensor(
                weights,
                &attn_k_candidates(layer),
                &format!("blk.{layer}.attn_k.weight"),
            )?;
            let v_w = resolve_required_tensor(
                weights,
                &attn_v_candidates(layer),
                &format!("blk.{layer}.attn_v.weight"),
            )?;
            let out_w = resolve_required_tensor(
                weights,
                &attn_output_candidates(layer),
                &format!("blk.{layer}.attn_output.weight"),
            )?;
            let ffn_up = resolve_required_tensor(
                weights,
                &ffn_up_candidates(layer),
                &format!("blk.{layer}.ffn_up.weight"),
            )?;
            let ffn_down = resolve_required_tensor(
                weights,
                &ffn_down_candidates(layer),
                &format!("blk.{layer}.ffn_down.weight"),
            )?;
            let ffn_dim = ffn_up
                .num_elements()
                .checked_div(hidden_dim)
                .filter(|&d| d > 0)
                .unwrap_or(hidden_dim.saturating_mul(4));
            let Some(qv) = Self::copy_f32_checked(&q_w, attn_dim * hidden_dim)? else {
                return Ok(None);
            };
            let Some(kv) = Self::copy_f32_checked(&k_w, attn_dim * hidden_dim)? else {
                return Ok(None);
            };
            let Some(vv) = Self::copy_f32_checked(&v_w, attn_dim * hidden_dim)? else {
                return Ok(None);
            };
            let Some(attn_out_w) = Self::copy_f32_checked(&out_w, hidden_dim * attn_dim)? else {
                return Ok(None);
            };
            let Some(ffn_up_w) = Self::copy_f32_checked(&ffn_up, ffn_dim * hidden_dim)? else {
                return Ok(None);
            };
            let Some(ffn_down_w) = Self::copy_f32_checked(&ffn_down, hidden_dim * ffn_dim)? else {
                return Ok(None);
            };
            let mut qkv_w = Vec::with_capacity(3 * attn_dim * hidden_dim);
            qkv_w.extend_from_slice(&qv);
            qkv_w.extend_from_slice(&kv);
            qkv_w.extend_from_slice(&vv);
            let q_b = resolve_optional_bias(weights, q_w.name(), &[], attn_dim)?;
            let k_b = resolve_optional_bias(weights, k_w.name(), &[], attn_dim)?;
            let v_b = resolve_optional_bias(weights, v_w.name(), &[], attn_dim)?;
            let qkv_b = match (q_b, k_b, v_b) {
                (Some(qb), Some(kb), Some(vb)) => {
                    let mut all = Vec::with_capacity(3 * attn_dim);
                    all.extend_from_slice(&qb);
                    all.extend_from_slice(&kb);
                    all.extend_from_slice(&vb);
                    Some(all)
                }
                _ => None,
            };
            let attn_out_b = resolve_optional_bias(weights, out_w.name(), &[], hidden_dim)?;
            let (ffn_norm_w, ffn_norm_b) = resolve_required_norm(
                weights,
                &ffn_norm_candidates(layer),
                &format!("blk.{layer}.ffn_norm.weight"),
                hidden_dim,
            )?;
            let ffn_up_b = resolve_optional_bias(weights, ffn_up.name(), &[], ffn_dim)?;
            let ffn_down_b = resolve_optional_bias(weights, ffn_down.name(), &[], hidden_dim)?;
            layers.push(DebertaCachedLayer {
                attn_norm_w,
                attn_norm_b,
                qkv_w,
                qkv_b,
                attn_out_w,
                attn_out_b,
                ffn_norm_w,
                ffn_norm_b,
                ffn_dim,
                ffn_up_w,
                ffn_up_b,
                ffn_down_w,
                ffn_down_b,
            });
        }
        let final_norm = crate::weights::resolve_optional_norm(
            weights,
            &crate::weights::final_norm_candidates(),
            hidden_dim,
        )?;
        let built = Arc::new(Self { layers, final_norm });
        if let Ok(mut guard) = map.write() {
            if guard.len() >= 4 {
                guard.clear();
            }
            guard.insert(key, Arc::clone(&built));
        }
        Ok(Some(built))
    }
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
#[allow(
    clippy::cast_precision_loss,
    reason = "head_dim fits cleanly in f32 mantissa"
)]
fn deberta_split_qkv_and_attend(
    qkv_b: Option<&[f32]>,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rel_pos: &DebertaRelPosBuffers,
    scratch: &mut DebertaLayerScratch,
) -> Result<(), K3Error> {
    let attn_dim = n_heads * head_dim;
    let qkv_len = seq_len * attn_dim;
    let row_w = 3 * attn_dim;
    let qkv_buf = &scratch.qkv_buf[..seq_len * row_w];
    for t in 0..seq_len {
        let row = &qkv_buf[t * row_w..(t + 1) * row_w];
        let qd = &mut scratch.q_buf[t * attn_dim..(t + 1) * attn_dim];
        let kd = &mut scratch.k_buf[t * attn_dim..(t + 1) * attn_dim];
        let vd = &mut scratch.v_buf[t * attn_dim..(t + 1) * attn_dim];
        qd.copy_from_slice(&row[..attn_dim]);
        kd.copy_from_slice(&row[attn_dim..2 * attn_dim]);
        vd.copy_from_slice(&row[2 * attn_dim..row_w]);
        if let Some(b) = qkv_b {
            for (d, &bv) in qd.iter_mut().zip(&b[..attn_dim]) {
                *d += bv;
            }
            for (d, &bv) in kd.iter_mut().zip(&b[attn_dim..2 * attn_dim]) {
                *d += bv;
            }
            for (d, &bv) in vd.iter_mut().zip(&b[2 * attn_dim..row_w]) {
                *d += bv;
            }
        }
    }

    let attn_scale = 1.0_f32 / (3.0_f32 * (head_dim as f32)).sqrt();
    if !jero_kernels_rvv::deberta_disentangled_attention_prevalidated(
        &mut scratch.attn_out_buf[..qkv_len],
        &scratch.q_buf[..qkv_len],
        &scratch.k_buf[..qkv_len],
        &scratch.v_buf[..qkv_len],
        &rel_pos.q_pos_buf,
        &rel_pos.k_pos_buf,
        &rel_pos.rel_pos_buckets,
        rel_pos.min_bucket,
        rel_pos.max_bucket,
        seq_len,
        n_heads,
        head_dim,
        attn_scale,
    ) {
        deberta_disentangled_attention_compat(
            &mut scratch.attn_out_buf[..qkv_len],
            &scratch.q_buf[..qkv_len],
            &scratch.k_buf[..qkv_len],
            &scratch.v_buf[..qkv_len],
            &rel_pos.q_pos_buf,
            &rel_pos.k_pos_buf,
            &rel_pos.rel_pos_buckets,
            seq_len,
            n_heads,
            head_dim,
        )?;
    }
    Ok(())
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
#[expect(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    reason = "chains MPS DeBERTa-v3 post-attention + next QKV across layers"
)]
fn deberta_run_mps_chain(
    cm: &DebertaCachedModel,
    seq_len: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
    rel_pos: &DebertaRelPosBuffers,
    seq_hidden: &mut [f32],
    scratch: &mut DebertaLayerScratch,
) -> Result<bool, K3Error> {
    let attn_dim = n_heads * head_dim;
    let qkv_len = seq_len * attn_dim;
    let fused_qkv_len = seq_len * 3 * attn_dim;
    if seq_len <= 512 && head_dim <= 128 {
        let attn_scale = 1.0_f32 / (3.0_f32 * (head_dim as f32)).sqrt();
        let layer_refs: Vec<jero_kernels_rvv::DebertaMpsLayerRef<'_>> = cm
            .layers
            .iter()
            .map(|l| jero_kernels_rvv::DebertaMpsLayerRef {
                qkv_w: &l.qkv_w,
                qkv_b: l.qkv_b.as_deref(),
                attn_out_w: &l.attn_out_w,
                attn_out_b: l.attn_out_b.as_deref(),
                attn_norm_w: &l.attn_norm_w,
                attn_norm_b: l.attn_norm_b.as_deref(),
                ffn_dim: l.ffn_dim,
                ffn_up_w: &l.ffn_up_w,
                ffn_up_b: l.ffn_up_b.as_deref(),
                ffn_down_w: &l.ffn_down_w,
                ffn_down_b: l.ffn_down_b.as_deref(),
                ffn_norm_w: &l.ffn_norm_w,
                ffn_norm_b: l.ffn_norm_b.as_deref(),
            })
            .collect();
        if jero_kernels_rvv::try_mps_deberta_all_layers(
            seq_len,
            hidden_dim,
            n_heads,
            head_dim,
            DEBERTA_NORM_EPS,
            attn_scale,
            &rel_pos.q_pos_buf,
            &rel_pos.k_pos_buf,
            &rel_pos.rel_buckets_u32,
            &layer_refs,
            seq_hidden,
        ) {
            return Ok(true);
        }
    }
    scratch.qkv_buf.resize(fused_qkv_len, 0.0_f32);
    scratch.q_buf.resize(qkv_len, 0.0_f32);
    scratch.k_buf.resize(qkv_len, 0.0_f32);
    scratch.v_buf.resize(qkv_len, 0.0_f32);
    scratch.attn_out_buf.resize(qkv_len, 0.0_f32);

    if !jero_kernels_rvv::try_mps_deberta_qkv(
        seq_len,
        hidden_dim,
        seq_hidden,
        &cm.layers[0].qkv_w,
        &mut scratch.qkv_buf[..fused_qkv_len],
    ) {
        return Ok(false);
    }

    let last_idx = cm.layers.len() - 1;
    for (idx, layer) in cm.layers.iter().enumerate() {
        deberta_split_qkv_and_attend(
            layer.qkv_b.as_deref(),
            seq_len,
            n_heads,
            head_dim,
            rel_pos,
            scratch,
        )?;
        let (next_qkv_w, out_buf): (Option<&[f32]>, &mut [f32]) = if idx < last_idx {
            (
                Some(cm.layers[idx + 1].qkv_w.as_slice()),
                &mut scratch.qkv_buf[..fused_qkv_len],
            )
        } else {
            (None, &mut *seq_hidden)
        };
        if !jero_kernels_rvv::try_mps_deberta_post_attn_and_next_qkv(
            seq_len,
            hidden_dim,
            layer.ffn_dim,
            DEBERTA_NORM_EPS,
            &scratch.attn_out_buf[..qkv_len],
            &layer.attn_out_w,
            layer.attn_out_b.as_deref(),
            &layer.attn_norm_w,
            layer.attn_norm_b.as_deref(),
            &layer.ffn_up_w,
            layer.ffn_up_b.as_deref(),
            &layer.ffn_down_w,
            layer.ffn_down_b.as_deref(),
            &layer.ffn_norm_w,
            layer.ffn_norm_b.as_deref(),
            next_qkv_w,
            out_buf,
        ) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "executes one cached DeBERTa-v3 encoder layer across CPU/MPS paths"
)]
fn deberta_run_layer_cached(
    layer: &DebertaCachedLayer,
    seq_len: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
    rel_pos: &DebertaRelPosBuffers,
    seq_hidden: &mut [f32],
    _weights: &dyn ModelWeights,
    scratch: &mut DebertaLayerScratch,
) -> Result<(), K3Error> {
    let attn_dim = n_heads * head_dim;
    let qkv_len = seq_len * attn_dim;
    let fused_qkv_len = seq_len * 3 * attn_dim;
    let hidden_len = seq_len * hidden_dim;
    let ffn_len = seq_len * layer.ffn_dim;
    scratch.qkv_buf.resize(fused_qkv_len, 0.0_f32);
    scratch.q_buf.resize(qkv_len, 0.0_f32);
    scratch.k_buf.resize(qkv_len, 0.0_f32);
    scratch.v_buf.resize(qkv_len, 0.0_f32);
    scratch.attn_out_buf.resize(qkv_len, 0.0_f32);
    scratch.attn_proj_buf.resize(hidden_len, 0.0_f32);
    scratch.ffn_up_buf.resize(ffn_len, 0.0_f32);
    scratch.ffn_act_buf.resize(ffn_len, 0.0_f32);
    scratch.ffn_down_buf.resize(hidden_len, 0.0_f32);

    let qkv_buf = &mut scratch.qkv_buf[..fused_qkv_len];
    if !jero_kernels_rvv::sgemm_nt_accelerate_prevalidated(
        seq_len,
        3 * attn_dim,
        hidden_dim,
        seq_hidden,
        &layer.qkv_w,
        qkv_buf,
    ) {
        return Err(K3Error::CapabilityMismatch {
            architecture: "deberta-v3".to_owned(),
            reason: "cached QKV Accelerate SGEMM failed".to_owned(),
        });
    }
    deberta_split_qkv_and_attend(
        layer.qkv_b.as_deref(),
        seq_len,
        n_heads,
        head_dim,
        rel_pos,
        scratch,
    )?;

    let attn_proj_buf = &mut scratch.attn_proj_buf[..hidden_len];
    if !jero_kernels_rvv::sgemm_nt_accelerate_prevalidated(
        seq_len,
        hidden_dim,
        attn_dim,
        &scratch.attn_out_buf[..qkv_len],
        &layer.attn_out_w,
        attn_proj_buf,
    ) {
        return Err(K3Error::CapabilityMismatch {
            architecture: "deberta-v3".to_owned(),
            reason: "cached attn_output Accelerate SGEMM failed".to_owned(),
        });
    }
    deberta_add_bias_residual_layernorm_parallel(
        seq_hidden,
        attn_proj_buf,
        layer.attn_out_b.as_deref(),
        &layer.attn_norm_w,
        layer.attn_norm_b.as_deref(),
        seq_len,
        hidden_dim,
        DEBERTA_NORM_EPS,
    );

    let ffn_up_buf = &mut scratch.ffn_up_buf[..ffn_len];
    let ffn_act_buf = &mut scratch.ffn_act_buf[..ffn_len];
    let ffn_down_buf = &mut scratch.ffn_down_buf[..hidden_len];
    if !jero_kernels_rvv::sgemm_nt_accelerate_prevalidated(
        seq_len,
        layer.ffn_dim,
        hidden_dim,
        seq_hidden,
        &layer.ffn_up_w,
        ffn_up_buf,
    ) {
        return Err(K3Error::CapabilityMismatch {
            architecture: "deberta-v3".to_owned(),
            reason: "cached ffn_up Accelerate SGEMM failed".to_owned(),
        });
    }
    deberta_bias_gelu_parallel(
        ffn_act_buf,
        ffn_up_buf,
        layer.ffn_up_b.as_deref(),
        seq_len,
        layer.ffn_dim,
    );
    if !jero_kernels_rvv::sgemm_nt_accelerate_prevalidated(
        seq_len,
        hidden_dim,
        layer.ffn_dim,
        ffn_act_buf,
        &layer.ffn_down_w,
        ffn_down_buf,
    ) {
        return Err(K3Error::CapabilityMismatch {
            architecture: "deberta-v3".to_owned(),
            reason: "cached ffn_down Accelerate SGEMM failed".to_owned(),
        });
    }
    deberta_add_bias_residual_layernorm_parallel(
        seq_hidden,
        ffn_down_buf,
        layer.ffn_down_b.as_deref(),
        &layer.ffn_norm_w,
        layer.ffn_norm_b.as_deref(),
        seq_len,
        hidden_dim,
        DEBERTA_NORM_EPS,
    );
    Ok(())
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
fn deberta_bias_gelu_parallel(
    out: &mut [f32],
    input: &mut [f32],
    bias: Option<&[f32]>,
    seq_len: usize,
    dim: usize,
) {
    let out_addr = out.as_mut_ptr() as usize;
    let in_addr = input.as_mut_ptr() as usize;
    let run_row = |t: usize| {
        let off = t * dim;
        // SAFETY: Each `t` accesses a strictly disjoint `[off..off + dim]` slice.
        let src = unsafe { core::slice::from_raw_parts_mut((in_addr as *mut f32).add(off), dim) };
        // SAFETY: Each `t` accesses a strictly disjoint `[off..off + dim]` slice.
        let dst = unsafe { core::slice::from_raw_parts_mut((out_addr as *mut f32).add(off), dim) };
        if let Some(b) = bias {
            for (v, &bv) in src.iter_mut().zip(b.iter()) {
                *v += bv;
            }
        }
        jero_kernels_rvv::aarch64_m5::gelu_f32_neon(dst, src);
    };
    if seq_len.saturating_mul(dim) < 131_072 {
        for t in 0..seq_len {
            run_row(t);
        }
        return;
    }
    let rows_per_tile = seq_len.div_ceil(4).max(32);
    let num_tiles = seq_len.div_ceil(rows_per_tile);
    if num_tiles <= 1
        || !jero_kernels_rvv::try_parallel_for_m5(num_tiles, |tile| {
            let start = tile * rows_per_tile;
            let end = (start + rows_per_tile).min(seq_len);
            for t in start..end {
                run_row(t);
            }
        })
    {
        for t in 0..seq_len {
            run_row(t);
        }
    }
}

#[cfg(all(
    feature = "with-kernels",
    target_os = "macos",
    target_arch = "aarch64",
    not(miri)
))]
#[expect(
    clippy::too_many_arguments,
    reason = "fused DeBERTa residual+bias+LayerNorm"
)]
fn deberta_add_bias_residual_layernorm_parallel(
    seq_hidden: &mut [f32],
    delta: &[f32],
    delta_bias: Option<&[f32]>,
    norm_w: &[f32],
    norm_b: Option<&[f32]>,
    seq_len: usize,
    dim: usize,
    eps: f32,
) {
    let h_addr = seq_hidden.as_mut_ptr() as usize;
    let run_row = |t: usize| {
        let off = t * dim;
        // SAFETY: Each `t` modifies a strictly disjoint `[off..off + dim]` row.
        let row = unsafe { core::slice::from_raw_parts_mut((h_addr as *mut f32).add(off), dim) };
        let d_row = &delta[off..off + dim];
        if let Some(b) = delta_bias {
            for ((dst, &dv), &bv) in row.iter_mut().zip(d_row.iter()).zip(b.iter()) {
                *dst += dv + bv;
            }
        } else {
            for (dst, &dv) in row.iter_mut().zip(d_row.iter()) {
                *dst += dv;
            }
        }
        let mut stack_buf = [0.0_f32; 2048];
        if dim <= stack_buf.len() {
            let tmp = &mut stack_buf[..dim];
            tmp.copy_from_slice(row);
            jero_kernels_rvv::aarch64_m5::layernorm_f32_neon(row, tmp, Some(norm_w), norm_b, eps);
        } else {
            let tmp = row.to_vec();
            jero_kernels_rvv::aarch64_m5::layernorm_f32_neon(row, &tmp, Some(norm_w), norm_b, eps);
        }
    };
    if seq_len.saturating_mul(dim) < 262_144 {
        for t in 0..seq_len {
            run_row(t);
        }
        return;
    }
    let rows_per_tile = seq_len.div_ceil(4).max(32);
    let num_tiles = seq_len.div_ceil(rows_per_tile);
    if num_tiles <= 1
        || !jero_kernels_rvv::try_parallel_for_m5(num_tiles, |tile| {
            let start = tile * rows_per_tile;
            let end = (start + rows_per_tile).min(seq_len);
            for t in start..end {
                run_row(t);
            }
        })
    {
        for t in 0..seq_len {
            run_row(t);
        }
    }
}

#[derive(Default)]
#[expect(
    clippy::struct_field_names,
    reason = "scratch buffers explicitly use _buf suffix"
)]
struct DebertaLayerScratch {
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    qkv_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out_buf: Vec<f32>,
    attn_proj_buf: Vec<f32>,
    ffn_up_buf: Vec<f32>,
    ffn_act_buf: Vec<f32>,
    ffn_down_buf: Vec<f32>,
}

impl DebertaLayerScratch {
    fn new() -> Self {
        Self::default()
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "DeBERTa layer execution passes precomputed disentangled relative position buffers"
)]
fn deberta_run_layer(
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
    rel_pos: &DebertaRelPosBuffers,
    seq_hidden: &mut [f32],
    weights: &dyn ModelWeights,
    scratch: &mut DebertaLayerScratch,
) -> Result<(), K3Error> {
    deberta_run_attention_sublayer(
        layer, seq_len, hidden_dim, n_heads, head_dim, rel_pos, seq_hidden, weights, scratch,
    )?;
    deberta_run_ffn_sublayer(layer, seq_len, hidden_dim, seq_hidden, weights, scratch)
}

#[expect(
    clippy::too_many_arguments,
    reason = "DeBERTa disentangled attention sublayer takes geometry and relative position buffers"
)]
fn deberta_run_attention_sublayer(
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
    rel_pos: &DebertaRelPosBuffers,
    seq_hidden: &mut [f32],
    weights: &dyn ModelWeights,
    scratch: &mut DebertaLayerScratch,
) -> Result<(), K3Error> {
    let attn_dim = n_heads * head_dim;
    let qkv_len = seq_len * attn_dim;
    let hidden_len = seq_len * hidden_dim;
    scratch.q_buf.resize(qkv_len, 0.0_f32);
    scratch.k_buf.resize(qkv_len, 0.0_f32);
    scratch.v_buf.resize(qkv_len, 0.0_f32);
    scratch.attn_out_buf.resize(qkv_len, 0.0_f32);
    scratch.attn_proj_buf.resize(hidden_len, 0.0_f32);
    let q_buf = &mut scratch.q_buf[..qkv_len];
    let k_buf = &mut scratch.k_buf[..qkv_len];
    let v_buf = &mut scratch.v_buf[..qkv_len];
    let attn_out_buf = &mut scratch.attn_out_buf[..qkv_len];
    let attn_proj_buf = &mut scratch.attn_proj_buf[..hidden_len];

    let (attn_norm_w, attn_norm_b) = resolve_required_norm(
        weights,
        &attn_norm_candidates(layer),
        &format!("blk.{layer}.attn_norm.weight"),
        hidden_dim,
    )?;
    let q_w = resolve_required_tensor(
        weights,
        &attn_q_candidates(layer),
        &format!("blk.{layer}.attn_q.weight"),
    )?;
    let k_w = resolve_required_tensor(
        weights,
        &attn_k_candidates(layer),
        &format!("blk.{layer}.attn_k.weight"),
    )?;
    let v_w = resolve_required_tensor(
        weights,
        &attn_v_candidates(layer),
        &format!("blk.{layer}.attn_v.weight"),
    )?;
    let q_b = resolve_optional_bias(weights, q_w.name(), &[], attn_dim)?;
    let k_b = resolve_optional_bias(weights, k_w.name(), &[], attn_dim)?;
    let v_b = resolve_optional_bias(weights, v_w.name(), &[], attn_dim)?;

    matmul_any(q_buf, &q_w, seq_hidden, seq_len)?;
    add_bias_seq_inplace(q_buf, q_b.as_deref(), seq_len, attn_dim, q_w.name())?;
    matmul_any(k_buf, &k_w, seq_hidden, seq_len)?;
    add_bias_seq_inplace(k_buf, k_b.as_deref(), seq_len, attn_dim, k_w.name())?;
    matmul_any(v_buf, &v_w, seq_hidden, seq_len)?;
    add_bias_seq_inplace(v_buf, v_b.as_deref(), seq_len, attn_dim, v_w.name())?;

    deberta_disentangled_attention_compat(
        attn_out_buf,
        q_buf,
        k_buf,
        v_buf,
        &rel_pos.q_pos_buf,
        &rel_pos.k_pos_buf,
        &rel_pos.rel_pos_buckets,
        seq_len,
        n_heads,
        head_dim,
    )?;

    let attn_out_w = resolve_required_tensor(
        weights,
        &attn_output_candidates(layer),
        &format!("blk.{layer}.attn_output.weight"),
    )?;
    let attn_out_b = resolve_optional_bias(weights, attn_out_w.name(), &[], hidden_dim)?;
    matmul_any(attn_proj_buf, &attn_out_w, attn_out_buf, seq_len)?;
    add_bias_seq_inplace(
        attn_proj_buf,
        attn_out_b.as_deref(),
        seq_len,
        hidden_dim,
        attn_out_w.name(),
    )?;
    for (dst, &delta) in seq_hidden.iter_mut().zip(attn_proj_buf.iter()) {
        *dst += delta;
    }
    layernorm_seq_inplace(
        seq_hidden,
        seq_len,
        hidden_dim,
        &attn_norm_w,
        attn_norm_b.as_deref(),
        DEBERTA_NORM_EPS,
    )
}

fn deberta_run_ffn_sublayer(
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
    seq_hidden: &mut [f32],
    weights: &dyn ModelWeights,
    scratch: &mut DebertaLayerScratch,
) -> Result<(), K3Error> {
    let ffn_dim = hidden_dim.saturating_mul(4);
    let (ffn_norm_w, ffn_norm_b) = resolve_required_norm(
        weights,
        &ffn_norm_candidates(layer),
        &format!("blk.{layer}.ffn_norm.weight"),
        hidden_dim,
    )?;
    let ffn_up_w = resolve_required_tensor(
        weights,
        &ffn_up_candidates(layer),
        &format!("blk.{layer}.ffn_up.weight"),
    )?;
    let actual_ffn_dim = ffn_up_w
        .num_elements()
        .checked_div(hidden_dim)
        .filter(|&d| d > 0)
        .unwrap_or(ffn_dim);
    let ffn_up_b = resolve_optional_bias(weights, ffn_up_w.name(), &[], actual_ffn_dim)?;
    let ffn_down_w = resolve_required_tensor(
        weights,
        &ffn_down_candidates(layer),
        &format!("blk.{layer}.ffn_down.weight"),
    )?;
    let ffn_down_b = resolve_optional_bias(weights, ffn_down_w.name(), &[], hidden_dim)?;

    let ffn_len = seq_len * actual_ffn_dim;
    let hidden_len = seq_len * hidden_dim;
    scratch.ffn_up_buf.resize(ffn_len, 0.0_f32);
    scratch.ffn_act_buf.resize(ffn_len, 0.0_f32);
    scratch.ffn_down_buf.resize(hidden_len, 0.0_f32);
    let ffn_up_buf = &mut scratch.ffn_up_buf[..ffn_len];
    let ffn_act_buf = &mut scratch.ffn_act_buf[..ffn_len];
    let ffn_down_buf = &mut scratch.ffn_down_buf[..hidden_len];

    matmul_any(ffn_up_buf, &ffn_up_w, seq_hidden, seq_len)?;
    add_bias_seq_inplace(
        ffn_up_buf,
        ffn_up_b.as_deref(),
        seq_len,
        actual_ffn_dim,
        ffn_up_w.name(),
    )?;
    gelu_compat(ffn_act_buf, ffn_up_buf)?;
    matmul_any(ffn_down_buf, &ffn_down_w, ffn_act_buf, seq_len)?;
    add_bias_seq_inplace(
        ffn_down_buf,
        ffn_down_b.as_deref(),
        seq_len,
        hidden_dim,
        ffn_down_w.name(),
    )?;

    for (dst, &delta) in seq_hidden.iter_mut().zip(ffn_down_buf.iter()) {
        *dst += delta;
    }
    layernorm_seq_inplace(
        seq_hidden,
        seq_len,
        hidden_dim,
        &ffn_norm_w,
        ffn_norm_b.as_deref(),
        DEBERTA_NORM_EPS,
    )
}

impl ArchRecipe for DebertaV3Recipe {
    fn architecture_id(&self) -> &'static str {
        "deberta-v3"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        matches!(
            quant,
            QuantType::Q8_0 | QuantType::F16 | QuantType::BF16 | QuantType::F32
        )
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let prompt = ctx.prompt_tokens().to_vec();
        let seq_len = prompt.len();
        let hidden_dim = self.hidden_dim;
        let seq_hidden = self.encode_sequence(&prompt, None, ctx.n_ctx(), weights)?;

        let handled_embedding = maybe_finalize_embedding_output(
            ctx,
            &seq_hidden,
            seq_len,
            hidden_dim,
            EmbeddingPooling::Cls,
            weights,
        )?;
        if handled_embedding {
            if ctx.position() == 0 {
                ctx.advance_position(seq_len)?;
            }
            return Ok(());
        }

        let out_labels = self.num_labels.max(1);
        let logits_len = ctx.logits().len();
        if logits_len < out_labels {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "classifier_logits".to_owned(),
                offset: 0,
                byte_len: out_labels.saturating_mul(size_of::<f32>()),
                buffer_len: logits_len.saturating_mul(size_of::<f32>()),
                reason: format!(
                    "DeBERTa-v3 logits buffer length {logits_len} < required num_labels ({out_labels})"
                ),
            });
        }

        let cls_state = &seq_hidden[..hidden_dim];
        let mut class_probs = project_classifier_logits_with_options(
            weights,
            cls_state,
            Some(out_labels),
            true,
            DEBERTA_NORM_EPS,
        )?;
        softmax_probabilities_inplace(&mut class_probs)?;

        let out_logits = ctx.logits_mut();
        out_logits.fill(0.0);
        out_logits[..out_labels].copy_from_slice(&class_probs);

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
            architecture: "deberta-v3".to_owned(),
            reason:
                "DeBERTa-v3 encoder is single-pass and does not support autoregressive decode_step"
                    .to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modernbert::test_fixtures::{deterministic_f32_bytes, norm_ones_f32_bytes};
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::test_helpers::create_synthetic_gguf_v3;
    use jero_core::{GgufFile, SafeTensorsFile};

    fn build_complete_deberta_gguf(
        num_layers: usize,
        vocab_size: usize,
        hidden_dim: usize,
        max_rel: usize,
        num_labels: usize,
    ) -> Vec<u8> {
        let ffn_dim = hidden_dim * 4;
        let buckets = max_rel * 2;
        let mut specs: Vec<(String, QuantType, Vec<usize>)> = vec![
            (
                "token_embd.weight".to_owned(),
                QuantType::F32,
                vec![hidden_dim, vocab_size],
            ),
            (
                "rel_embeddings.weight".to_owned(),
                QuantType::F32,
                vec![hidden_dim, buckets],
            ),
        ];
        for l in 0..num_layers {
            specs.push((
                format!("blk.{l}.attn_norm.weight"),
                QuantType::F32,
                vec![hidden_dim],
            ));
            specs.push((
                format!("blk.{l}.attn_q.weight"),
                QuantType::F32,
                vec![hidden_dim, hidden_dim],
            ));
            specs.push((
                format!("blk.{l}.attn_k.weight"),
                QuantType::F32,
                vec![hidden_dim, hidden_dim],
            ));
            specs.push((
                format!("blk.{l}.attn_v.weight"),
                QuantType::F32,
                vec![hidden_dim, hidden_dim],
            ));
            specs.push((
                format!("blk.{l}.attn_output.weight"),
                QuantType::F32,
                vec![hidden_dim, hidden_dim],
            ));
            specs.push((
                format!("blk.{l}.ffn_norm.weight"),
                QuantType::F32,
                vec![hidden_dim],
            ));
            specs.push((
                format!("blk.{l}.ffn_up.weight"),
                QuantType::F32,
                vec![hidden_dim, ffn_dim],
            ));
            specs.push((
                format!("blk.{l}.ffn_down.weight"),
                QuantType::F32,
                vec![ffn_dim, hidden_dim],
            ));
        }
        specs.push((
            "classifier.weight".to_owned(),
            QuantType::F32,
            vec![hidden_dim, num_labels],
        ));
        specs.push((
            "classifier.bias".to_owned(),
            QuantType::F32,
            vec![num_labels],
        ));

        let mut chunks = Vec::with_capacity(specs.len());
        for (idx, (name, _, shape)) in specs.iter().enumerate() {
            let elems: usize = shape.iter().product();
            if name.ends_with("norm.weight") {
                chunks.push(norm_ones_f32_bytes(elems));
            } else {
                chunks.push(deterministic_f32_bytes(elems, idx + 1));
            }
        }

        let borrowed: Vec<(&str, QuantType, &[usize])> = specs
            .iter()
            .map(|(n, q, s)| (n.as_str(), *q, s.as_slice()))
            .collect();
        let mut bytes = create_synthetic_gguf_v3("deberta-v3", 64, &borrowed);
        let total_bytes: usize = chunks.iter().map(Vec::len).sum();
        let mut cursor = bytes.len() - total_bytes;
        for chunk in chunks {
            bytes[cursor..cursor + chunk.len()].copy_from_slice(&chunk);
            cursor += chunk.len();
        }
        bytes
    }

    #[test]
    fn test_deberta_v3_recipe_cls_logits_and_quant_floor() {
        let bytes = build_complete_deberta_gguf(1, 16, 8, 8, 3);
        let gguf = GgufFile::parse(&bytes).expect("parse complete deberta-v3 gguf");
        let mut recipe = DebertaV3Recipe::from_metadata(Some(gguf.metadata()));
        recipe.num_layers = 1;
        recipe.hidden_dim = 8;
        recipe.n_heads = 2;
        recipe.head_dim = 4;
        recipe.max_relative_positions = 8;
        recipe.num_labels = 3;

        assert!(!recipe.requires_kv_cache());
        assert_eq!(recipe.architecture_id(), "deberta-v3");
        assert_eq!(DebertaV3Recipe::default_cluster_mask(), X100_CLUSTER_MASK);
        assert!(recipe.supports_quant(QuantType::Q8_0));
        assert!(recipe.supports_quant(QuantType::F16));
        assert!(recipe.supports_quant(QuantType::BF16));
        assert!(recipe.supports_quant(QuantType::F32));
        assert!(!recipe.supports_quant(QuantType::Q4_0));
        assert!(!recipe.supports_quant(QuantType::Q4_K_M));
        assert!(!recipe.supports_quant(QuantType::Q5_K));
        assert!(!recipe.supports_quant(QuantType::Q6_K));

        let prompt_a = [1_u32, 3, 5, 7];
        let prompt_b = [2_u32, 4, 8, 12];
        let mut logits_a = [0.0_f32; 3];
        let mut logits_b = [0.0_f32; 3];

        let mut ctx_a =
            ExecutionContext::new(&prompt_a, 64, &mut logits_a, &mut []).expect("ctx_a");
        recipe
            .forward_classify(&mut ctx_a, &gguf)
            .expect("CLS classification pass A succeeds");
        assert_eq!(ctx_a.position(), prompt_a.len());
        assert!(matches!(
            recipe.decode_step(&mut ctx_a, &gguf),
            Err(K3Error::CapabilityMismatch { .. })
        ));
        let sum_a: f32 = logits_a.iter().sum();
        assert!((sum_a - 1.0).abs() < 1e-4);
        assert!(
            logits_a
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );

        let mut ctx_b =
            ExecutionContext::new(&prompt_b, 64, &mut logits_b, &mut []).expect("ctx_b");
        recipe
            .forward_classify(&mut ctx_b, &gguf)
            .expect("CLS classification pass B succeeds");
        let sum_b: f32 = logits_b.iter().sum();
        assert!((sum_b - 1.0).abs() < 1e-4);

        let diff = logits_a
            .iter()
            .zip(logits_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff > 1e-6);
    }

    #[test]
    fn test_deberta_v3_adr045_missing_rel_embeddings_fails_closed() {
        // Empty GGUF fails closed
        let empty = create_synthetic_gguf_v3("deberta-v3", 64, &[]);
        let empty_gguf = GgufFile::parse(&empty).expect("parse empty deberta");
        let mut recipe = DebertaV3Recipe::new();
        recipe.num_layers = 1;
        recipe.hidden_dim = 8;
        recipe.n_heads = 2;
        recipe.head_dim = 4;
        recipe.max_relative_positions = 8;
        let mut logits = [0.0_f32; 3];
        let mut ctx = ExecutionContext::new(&[1_u32, 2], 64, &mut logits, &mut []).expect("ctx");
        assert!(matches!(
            recipe.forward_classify(&mut ctx, &empty_gguf),
            Err(K3Error::TensorBoundsError { .. })
        ));

        // Token embedding present but missing rel_embeddings.weight fails closed
        let embd_only = create_synthetic_gguf_v3(
            "deberta-v3",
            64,
            &[("token_embd.weight", QuantType::F32, &[8, 16][..])],
        );
        let embd_gguf = GgufFile::parse(&embd_only).expect("parse embd-only deberta");
        let err = recipe
            .forward_classify(&mut ctx, &embd_gguf)
            .expect_err("ADR-045: missing rel_embeddings.weight must fail closed");
        assert!(matches!(err, K3Error::TensorBoundsError { .. }));
    }

    #[test]
    fn test_deberta_v3_safetensors_hydration() {
        let hidden_dim = 8_usize;
        let ffn_dim = hidden_dim * 4;
        let buckets = 16_usize;
        let payloads = [
            (
                "deberta.embeddings.word_embeddings.weight",
                vec![16, hidden_dim],
                deterministic_f32_bytes(16 * hidden_dim, 1),
            ),
            (
                "deberta.encoder.rel_embeddings.weight",
                vec![buckets, hidden_dim],
                deterministic_f32_bytes(buckets * hidden_dim, 2),
            ),
            (
                "deberta.encoder.layer.0.attention.output.LayerNorm.weight",
                vec![hidden_dim],
                norm_ones_f32_bytes(hidden_dim),
            ),
            (
                "deberta.encoder.layer.0.attention.self.query_proj.weight",
                vec![hidden_dim, hidden_dim],
                deterministic_f32_bytes(hidden_dim * hidden_dim, 3),
            ),
            (
                "deberta.encoder.layer.0.attention.self.key_proj.weight",
                vec![hidden_dim, hidden_dim],
                deterministic_f32_bytes(hidden_dim * hidden_dim, 4),
            ),
            (
                "deberta.encoder.layer.0.attention.self.value_proj.weight",
                vec![hidden_dim, hidden_dim],
                deterministic_f32_bytes(hidden_dim * hidden_dim, 5),
            ),
            (
                "deberta.encoder.layer.0.attention.output.dense.weight",
                vec![hidden_dim, hidden_dim],
                deterministic_f32_bytes(hidden_dim * hidden_dim, 6),
            ),
            (
                "deberta.encoder.layer.0.output.LayerNorm.weight",
                vec![hidden_dim],
                norm_ones_f32_bytes(hidden_dim),
            ),
            (
                "deberta.encoder.layer.0.intermediate.dense.weight",
                vec![ffn_dim, hidden_dim],
                deterministic_f32_bytes(ffn_dim * hidden_dim, 7),
            ),
            (
                "deberta.encoder.layer.0.output.dense.weight",
                vec![hidden_dim, ffn_dim],
                deterministic_f32_bytes(hidden_dim * ffn_dim, 8),
            ),
            (
                "classifier.weight",
                vec![3, hidden_dim],
                deterministic_f32_bytes(3 * hidden_dim, 9),
            ),
            ("classifier.bias", vec![3], deterministic_f32_bytes(3, 10)),
        ];
        let refs: Vec<(&str, QuantType, &[usize], &[u8])> = payloads
            .iter()
            .map(|(n, s, b)| (*n, QuantType::F32, s.as_slice(), b.as_slice()))
            .collect();
        let st_bytes = create_synthetic_safetensors(
            &[
                ("general.architecture", "deberta-v3"),
                ("num_hidden_layers", "1"),
                ("hidden_size", "8"),
                ("num_attention_heads", "2"),
            ],
            &refs,
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse deberta safetensors");
        let recipe = DebertaV3Recipe::from_metadata(Some(st.metadata()));
        assert_eq!(recipe.num_layers, 1);
        assert_eq!(recipe.hidden_dim, 8);
        assert_eq!(recipe.n_heads, 2);
        assert_eq!(recipe.head_dim, 4);
        assert_eq!(recipe.max_relative_positions, 8);
        assert_eq!(recipe.num_labels, 3);

        let mut logits = [0.0_f32; 3];
        let mut ctx = ExecutionContext::new(&[1_u32, 3, 5], 64, &mut logits, &mut []).expect("ctx");
        recipe
            .forward_classify(&mut ctx, &st)
            .expect("SafeTensors deberta-v3 forward_classify succeeds");
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }
}
