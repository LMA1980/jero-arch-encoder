//! Integration tests covering `jero-arch-encoder` M12 capabilities (`#25`–`#44`):
//! - Per-token BIO entity/PII classification & extractive QA span recipes
//! - Zero-shot 3-way NLI classification with swapped `label2id` and ADR-045 fail-closed checks
//! - `ArmoRM` multi-objective reward head, dialogue speaker attribution, prosody tagging, readability
//! - Bounded local `SASRec` sequential recommender & diversity/fatigue-aware calibrated reranker
//! - `AKT` mastery tracing, neural `FSRS`, Socratic giveaway head, `LogBERT`, and basic-block embeddings

use jero_arch_encoder::{
    AktConfig, AktModel, BasicBlockEncoder, CandidateDomain, DiversityRerankConfig,
    DiversityReranker, EmotionProsodyTagger, ExtractiveQaSpanRecipe, InteractionRecord,
    LogBertConfig, LogBertEncoder, NeuralFsrsHead, NliLabelMapping, NliNormalizationMode,
    NliZeroShotClassifierRecipe, ProsodyCueKind, ReadabilityBand, RerankCandidate, RewardModelHead,
    SasRecConfig, SasRecModel, SasRecState, SocraticGiveawayHead, SpeakerAttributionHead,
    TokenClassificationRecipe, TokenSpan, fsrs_half_life_days, fsrs_retrievability,
    merge_bio_entities, ndcg_at_k, normalize_asm_instruction, normalize_log_template,
    resolve_encoder_recipe, score_readability, segment_dialogue_spans,
};
use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;
use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, QuantType, SafeTensorsFile,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "bounded test index fits f32")]
            let raw = ((((i * 7 + seed * 13 + 3) % 29) as f32) - 14.0) * scale;
            raw
        })
        .collect()
}

fn ones_bytes(len: usize) -> Vec<u8> {
    f32_bytes(&vec![1.0_f32; len])
}

fn build_bert_safetensors(
    arch: &str,
    hidden: usize,
    ffn: usize,
    vocab: usize,
    extra_meta: &[(&str, &str)],
    extra_tensors: &[(&str, &[usize], Vec<u8>)],
) -> Vec<u8> {
    let mut meta = vec![
        ("general.architecture", arch),
        ("num_hidden_layers", "1"),
        ("num_attention_heads", "2"),
    ];
    let hidden_s = hidden.to_string();
    meta.push(("hidden_size", &hidden_s));
    meta.extend_from_slice(extra_meta);

    let emb = f32_bytes(&det_f32(vocab * hidden, 1, 0.05));
    let norm = ones_bytes(hidden);
    let q = f32_bytes(&det_f32(hidden * hidden, 2, 0.05));
    let k = f32_bytes(&det_f32(hidden * hidden, 3, 0.05));
    let v = f32_bytes(&det_f32(hidden * hidden, 4, 0.05));
    let o = f32_bytes(&det_f32(hidden * hidden, 5, 0.05));
    let up = f32_bytes(&det_f32(ffn * hidden, 6, 0.05));
    let down = f32_bytes(&det_f32(hidden * ffn, 7, 0.05));
    let rel = f32_bytes(&det_f32(16 * hidden, 8, 0.03));

    let emb_shape = [vocab, hidden];
    let norm_shape = [hidden];
    let proj_shape = [hidden, hidden];
    let ffn_h_shape = [ffn, hidden];
    let h_ffn_shape = [hidden, ffn];
    let rel_shape = [16_usize, hidden];
    let gate_shape = [ffn, hidden];

    let mut tensors: Vec<(&str, QuantType, &[usize], &[u8])> = vec![
        (
            "embeddings.word_embeddings.weight",
            QuantType::F32,
            &emb_shape,
            &emb,
        ),
        (
            "encoder.layer.0.attention.output.LayerNorm.weight",
            QuantType::F32,
            &norm_shape,
            &norm,
        ),
        (
            "encoder.layer.0.attention.self.query.weight",
            QuantType::F32,
            &proj_shape,
            &q,
        ),
        (
            "encoder.layer.0.attention.self.key.weight",
            QuantType::F32,
            &proj_shape,
            &k,
        ),
        (
            "encoder.layer.0.attention.self.value.weight",
            QuantType::F32,
            &proj_shape,
            &v,
        ),
        (
            "encoder.layer.0.attention.output.dense.weight",
            QuantType::F32,
            &proj_shape,
            &o,
        ),
        (
            "encoder.layer.0.output.LayerNorm.weight",
            QuantType::F32,
            &norm_shape,
            &norm,
        ),
        (
            "encoder.layer.0.intermediate.dense.weight",
            QuantType::F32,
            &ffn_h_shape,
            &up,
        ),
        (
            "encoder.layer.0.output.dense.weight",
            QuantType::F32,
            &h_ffn_shape,
            &down,
        ),
    ];
    if arch == "deberta-v3" {
        tensors.push(("rel_embeddings.weight", QuantType::F32, &rel_shape, &rel));
    }
    let gate_bytes = f32_bytes(&det_f32(ffn * hidden, 9, 0.05));
    if arch == "modernbert" {
        tensors.push((
            "blk.0.ffn_gate.weight",
            QuantType::F32,
            &gate_shape,
            &gate_bytes,
        ));
    }
    for (name, shape, bytes) in extra_tensors {
        tensors.push((name, QuantType::F32, shape, bytes.as_slice()));
    }
    create_synthetic_safetensors(&meta, &tensors)
}

fn build_nli_gguf_with_label2id(
    label2id_json: &str,
    head_rows_ordered: &[[f32; 4]; 3],
    head_bias: &[f32; 3],
) -> Vec<u8> {
    let hidden = 4_usize;
    let ffn = 8_usize;
    let vocab = 12_usize;
    let emb = f32_bytes(&det_f32(vocab * hidden, 1, 0.05));
    let norm = ones_bytes(hidden);
    let q = f32_bytes(&det_f32(hidden * hidden, 2, 0.05));
    let k = f32_bytes(&det_f32(hidden * hidden, 3, 0.05));
    let v = f32_bytes(&det_f32(hidden * hidden, 4, 0.05));
    let o = f32_bytes(&det_f32(hidden * hidden, 5, 0.05));
    let up = f32_bytes(&det_f32(ffn * hidden, 6, 0.05));
    let down = f32_bytes(&det_f32(hidden * ffn, 7, 0.05));
    let pooler_w = f32_bytes(&det_f32(hidden * hidden, 10, 0.05));
    let rel = f32_bytes(&det_f32(16 * hidden, 8, 0.03));

    let mut head_flat = Vec::with_capacity(12);
    for row in head_rows_ordered {
        head_flat.extend_from_slice(row);
    }
    let head_bytes = f32_bytes(&head_flat);
    let bias_bytes = f32_bytes(head_bias);

    let kvs: Vec<(&str, GgufValue<'_>)> = vec![
        ("deberta-v3.block_count", GgufValue::Uint32(1)),
        ("deberta-v3.embedding_length", GgufValue::Uint32(4)),
        ("deberta-v3.attention.head_count", GgufValue::Uint32(2)),
        ("deberta-v3.context_length", GgufValue::Uint32(32)),
        ("nli.label2id", GgufValue::String(label2id_json)),
    ];
    let s_emb = [4_usize, 12];
    let s_rel = [4_usize, 16];
    let s_h = [4_usize];
    let s_hh = [4_usize, 4];
    let s_up = [4_usize, 8];
    let s_down = [8_usize, 4];
    let s_cls = [4_usize, 3];
    let s_bias = [3_usize];
    let specs: Vec<(&str, QuantType, &[usize])> = vec![
        ("token_embd.weight", QuantType::F32, &s_emb),
        ("rel_embeddings.weight", QuantType::F32, &s_rel),
        ("blk.0.attn_norm.weight", QuantType::F32, &s_h),
        ("blk.0.attn_q.weight", QuantType::F32, &s_hh),
        ("blk.0.attn_k.weight", QuantType::F32, &s_hh),
        ("blk.0.attn_v.weight", QuantType::F32, &s_hh),
        ("blk.0.attn_output.weight", QuantType::F32, &s_hh),
        ("blk.0.ffn_norm.weight", QuantType::F32, &s_h),
        ("blk.0.ffn_up.weight", QuantType::F32, &s_up),
        ("blk.0.ffn_down.weight", QuantType::F32, &s_down),
        ("pooler.dense.weight", QuantType::F32, &s_hh),
        ("classifier.weight", QuantType::F32, &s_cls),
        ("classifier.bias", QuantType::F32, &s_bias),
    ];
    let chunks: [&[u8]; 13] = [
        &emb,
        &rel,
        &norm,
        &q,
        &k,
        &v,
        &o,
        &norm,
        &up,
        &down,
        &pooler_w,
        &head_bytes,
        &bias_bytes,
    ];
    let mut bytes = create_synthetic_gguf_v3_with_kvs("deberta-v3", 32, &kvs, &specs);
    let total_bytes: usize = chunks.iter().map(|c| c.len()).sum();
    let mut cursor = bytes.len() - total_bytes;
    for chunk in chunks {
        bytes[cursor..cursor + chunk.len()].copy_from_slice(chunk);
        cursor += chunk.len();
    }
    bytes
}

#[test]
fn m12_resolve_encoder_recipe_includes_new_architectures() {
    for arch in [
        "token-classifier",
        "ner",
        "pii",
        "qa-span",
        "extractive-qa",
        "nli",
        "zero-shot-nli",
        "deberta-nli",
        "modernbert-nli",
    ] {
        let recipe = resolve_encoder_recipe(arch, None).expect("supported m12 recipe");
        assert!(!recipe.requires_kv_cache());
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end BIO + UTF-8 + 3-backbone integration test"
)]
fn m12_token_classification_bio_utf8_and_all_backbones() {
    let text = "Café naïve 日本語";
    let labels = vec!["O".to_owned(), "B-LOC".to_owned(), "I-LOC".to_owned()];
    let spans = vec![
        TokenSpan {
            char_start: 0,
            char_end: 0,
            is_continuation: false,
            is_special: true,
        },
        TokenSpan {
            char_start: 0,
            char_end: 2,
            is_continuation: false,
            is_special: false,
        },
        TokenSpan {
            char_start: 2,
            char_end: 4,
            is_continuation: true,
            is_special: false,
        },
        TokenSpan {
            char_start: 5,
            char_end: 10,
            is_continuation: false,
            is_special: false,
        },
        TokenSpan {
            char_start: 11,
            char_end: 14,
            is_continuation: false,
            is_special: false,
        },
        TokenSpan {
            char_start: 0,
            char_end: 0,
            is_continuation: false,
            is_special: true,
        },
    ];
    let pred_ids = vec![0_u32, 1, 1, 2, 0, 0];
    let mut probs = vec![0.0_f32; spans.len() * labels.len()];
    for (i, &id) in pred_ids.iter().enumerate() {
        probs[i * 3 + id as usize] = 0.9;
    }
    let entities = merge_bio_entities(text, &spans, &pred_ids, &probs, &labels).expect("bio merge");
    assert_eq!(entities.len(), 1);
    assert_eq!(entities[0].entity_type, "LOC");
    assert_eq!(entities[0].text, "Café naïve");
    assert_eq!(
        &text[entities[0].byte_start as usize..entities[0].byte_end as usize],
        "Café naïve"
    );

    // Out-of-range UTF-8 offset fails closed.
    let bad_spans = vec![TokenSpan {
        char_start: 0,
        char_end: 99,
        is_continuation: false,
        is_special: false,
    }];
    let err = merge_bio_entities(text, &bad_spans, &[1], &[0.1, 0.8, 0.1], &labels)
        .expect_err("out-of-range offset must fail closed");
    assert!(matches!(err, K3Error::TensorBoundsError { .. }));

    // Verify execution across BERT, ModernBERT, and DeBERTa-v3 backbones.
    for arch in ["bert", "modernbert", "deberta-v3"] {
        let cls_w = f32_bytes(&det_f32(3 * 4, 21, 0.1));
        let cls_b = f32_bytes(&[0.0, 0.2, -0.1]);
        let st_bytes = build_bert_safetensors(
            arch,
            4,
            8,
            12,
            &[],
            &[
                ("classifier.weight", &[3, 4], cls_w),
                ("classifier.bias", &[3], cls_b),
            ],
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
        let recipe = TokenClassificationRecipe::from_safetensors(arch, &st)
            .expect("hydrate")
            .with_labels(labels.clone())
            .expect("labels");
        let out = recipe
            .classify_tokens(&[0, 1, 2, 3, 4, 5], None, Some(&spans), Some(text), 16, &st)
            .expect("classify tokens");
        let view = out.as_token_class_logits().expect("TokenClassLogits view");
        assert_eq!(view.dims(), (6, 3));
        for pos in 0..6 {
            let sum: f32 = out.probabilities[pos * 3..(pos + 1) * 3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
    }

    // Mismatched classifier head dimension fails closed.
    let bad_cls = f32_bytes(&det_f32(2 * 4, 22, 0.1));
    let bad_st_bytes = build_bert_safetensors(
        "bert",
        4,
        8,
        12,
        &[],
        &[("classifier.weight", &[2, 4], bad_cls)],
    );
    let bad_st = SafeTensorsFile::parse(&bad_st_bytes).expect("parse");
    let recipe = TokenClassificationRecipe::from_safetensors("bert", &bad_st)
        .expect("recipe")
        .with_labels(labels)
        .expect("labels");
    assert!(
        recipe
            .classify_tokens(&[1, 2], None, None, None, 16, &bad_st)
            .is_err()
    );
}

#[test]
fn m12_extractive_qa_span_clamping_and_null_calibration() {
    let qa_w = f32_bytes(&[0.0_f32; 2 * 4]);
    let qa_b = f32_bytes(&[0.5, 0.5]);
    let st_bytes = build_bert_safetensors(
        "bert",
        4,
        8,
        12,
        &[],
        &[
            ("qa_outputs.weight", &[2, 4], qa_w),
            ("qa_outputs.bias", &[2], qa_b),
        ],
    );
    let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
    let recipe = ExtractiveQaSpanRecipe::from_metadata("bert", Some(st.metadata()))
        .expect("hydrate")
        .with_max_answer_len(1)
        .with_null_score_diff_threshold(0.0);

    let offsets = vec![(0, 0), (0, 1), (2, 5), (6, 9), (10, 15)];
    let pred = recipe
        .predict_span(&[0, 1, 2, 3, 4], None, 2..5, Some(&offsets), 16, &st)
        .expect("predict span");
    assert!((2..5).contains(&(pred.start_token as usize)));
    assert!((2..5).contains(&(pred.end_token as usize)));
    assert!(pred.start_token <= pred.end_token);
    assert!(pred.end_token <= pred.start_token + 1);
    assert!(!pred.is_impossible);

    // Negative threshold forces abstention when null_score == best_score.
    let abstain_recipe = recipe.clone().with_null_score_diff_threshold(-0.5);
    let abstain = abstain_recipe
        .predict_span(&[0, 1, 2, 3, 4], None, 2..5, Some(&offsets), 16, &st)
        .expect("abstain");
    assert!(abstain.is_impossible);
    assert!(abstain.char_span.is_none());

    // Invalid context range fails closed.
    assert!(
        recipe
            .predict_span(&[0, 1, 2], None, 2..5, None, 16, &st)
            .is_err()
    );

    // Missing qa_outputs head fails closed.
    let no_head = build_bert_safetensors("bert", 4, 8, 12, &[], &[]);
    let st_no_head = SafeTensorsFile::parse(&no_head).expect("parse");
    assert!(
        recipe
            .predict_span(&[0, 1, 2], None, 1..3, None, 16, &st_no_head)
            .is_err()
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end NLI swapped label2id + normalization + ADR-045 test"
)]
fn m12_nli_swapped_label2id_normalization_and_adr045() {
    let row_c = [0.2_f32, -0.1, 0.3, 0.4];
    let row_n = [-0.2_f32, 0.5, 0.1, -0.3];
    let row_e = [0.6_f32, 0.2, -0.4, 0.1];

    let first_gguf_bytes = build_nli_gguf_with_label2id(
        r#"{"contradiction":0,"neutral":1,"entailment":2}"#,
        &[row_c, row_n, row_e],
        &[-0.5, 0.0, 0.7],
    );
    let swapped_gguf_bytes = build_nli_gguf_with_label2id(
        r#"{"entailment":0,"contradiction":1,"neutral":2}"#,
        &[row_e, row_c, row_n],
        &[0.7, -0.5, 0.0],
    );
    let gguf_a = GgufFile::parse(&first_gguf_bytes).expect("parse gguf a");
    let gguf_b = GgufFile::parse(&swapped_gguf_bytes).expect("parse gguf b");

    let nli_a = NliZeroShotClassifierRecipe::from_gguf("deberta-v3", &gguf_a)
        .expect("nli a")
        .with_special_tokens(Some(0), Some(1));
    let nli_b = NliZeroShotClassifierRecipe::from_gguf("deberta-v3", &gguf_b)
        .expect("nli b")
        .with_special_tokens(Some(0), Some(1));

    let raw_a = nli_a
        .score_pair_raw(&[2, 3], &[4, 5], 16, &gguf_a)
        .expect("raw a");
    let raw_b = nli_b
        .score_pair_raw(&[2, 3], &[4, 5], 16, &gguf_b)
        .expect("raw b");
    for i in 0..3 {
        assert!((raw_a[i] - raw_b[i]).abs() < 1e-6);
    }

    // Single-label normalization sums to 1.0.
    let single = nli_a
        .clone()
        .with_normalization(NliNormalizationMode::SingleLabel)
        .classify_hypotheses(
            &[2, 3],
            &[("science", &[4, 5]), ("sports", &[6, 7])],
            16,
            &gguf_a,
        )
        .expect("single label");
    let sum_single: f32 = single.scores.iter().map(|s| s.score).sum();
    assert!((sum_single - 1.0).abs() < 1e-6);

    // Multi-label independent entailment normalization matches exp(e)/(exp(e)+exp(c)).
    let multi = nli_a
        .clone()
        .with_normalization(NliNormalizationMode::MultiLabel)
        .classify_hypotheses(
            &[2, 3],
            &[("science", &[4, 5]), ("sports", &[6, 7])],
            16,
            &gguf_a,
        )
        .expect("multi label");
    for s in &multi.scores {
        let e = f64::from(s.entailment_logit);
        let c = f64::from(s.contradiction_logit);
        #[expect(clippy::cast_possible_truncation, reason = "probability in [0, 1]")]
        let expected = (e.exp() / (e.exp() + c.exp())) as f32;
        assert!((s.score - expected).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&s.score));
    }

    // SafeTensors NLI hydration + ADR-045 corrupt/missing checks.
    let mut head_flat = Vec::new();
    for row in [row_c, row_n, row_e] {
        head_flat.extend_from_slice(&row);
    }
    let st_bytes = build_bert_safetensors(
        "modernbert",
        4,
        8,
        12,
        &[(
            "label2id",
            r#"{"neutral":1,"entailment":2,"contradiction":0}"#,
        )],
        &[
            ("classifier.weight", &[3, 4], f32_bytes(&head_flat)),
            ("classifier.bias", &[3], f32_bytes(&[-0.2, 0.0, 0.4])),
        ],
    );
    let st = SafeTensorsFile::parse(&st_bytes).expect("parse nli st");
    let nli_st = NliZeroShotClassifierRecipe::from_safetensors("modernbert", &st).expect("nli st");
    let mut out_probs = [0.0_f32; 3];
    let mut ctx = ExecutionContext::new(&[1, 2, 3], 16, &mut out_probs, &mut []).expect("ctx");
    nli_st.forward_classify(&mut ctx, &st).expect("forward");
    let sum_p: f32 = out_probs.iter().sum();
    assert!((sum_p - 1.0).abs() < 1e-5);

    // Invalid label2id mappings fail closed.
    assert!(
        NliLabelMapping::from_label2id_json(r#"{"contradiction":0,"neutral":0,"entailment":2}"#)
            .is_err()
    );
    assert!(NliLabelMapping::from_label2id_json(r#"{"contradiction":0,"neutral":1}"#).is_err());
    assert!(
        NliLabelMapping::from_label2id_json(r#"{"contradiction":0,"neutral":1,"other":2}"#)
            .is_err()
    );

    // NaN classifier logits fail closed.
    let nan_bias = f32_bytes(&[f32::NAN, 0.0, 0.0]);
    let st_nan_bytes = build_bert_safetensors(
        "modernbert",
        4,
        8,
        12,
        &[(
            "label2id",
            r#"{"contradiction":0,"neutral":1,"entailment":2}"#,
        )],
        &[
            ("classifier.weight", &[3, 4], f32_bytes(&head_flat)),
            ("classifier.bias", &[3], nan_bias),
        ],
    );
    let st_nan = SafeTensorsFile::parse(&st_nan_bytes).expect("parse nan st");
    let nli_nan =
        NliZeroShotClassifierRecipe::from_safetensors("modernbert", &st_nan).expect("nli");
    assert!(nli_nan.score_pair_raw(&[1, 2], &[3], 16, &st_nan).is_err());
}

#[test]
fn m12_reward_dialogue_prosody_and_readability() {
    let digest = "a".repeat(64);
    let obj_w = f32_bytes(&[
        1.0, 0.0, 0.0, 0.0, // coherence
        0.0, 1.0, 0.0, 0.0, // literary voice
        0.0, 0.0, -1.0, 0.0, // verbosity (lower raw = less bloat)
        0.0, 0.0, 0.0, 1.0, // helpfulness
    ]);
    let gate_w = f32_bytes(&[0.0_f32; 16]);
    let spk_w = f32_bytes(&[
        2.0, 0.0, 0.0, 0.0, // narrator
        0.0, 3.0, 0.0, 0.0, // speaker 1
        0.0, 0.0, 3.0, 0.0, // speaker 2
    ]);
    let pros_w = f32_bytes(&[0.0_f32; 8 * 4]);
    let pros_b = f32_bytes(&[0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    let st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "bert")],
        &[
            ("reward_objectives.weight", QuantType::F32, &[4, 4], &obj_w),
            ("reward_gate.weight", QuantType::F32, &[4, 4], &gate_w),
            ("speaker_classifier.weight", QuantType::F32, &[3, 4], &spk_w),
            (
                "prosody_classifier.weight",
                QuantType::F32,
                &[8, 4],
                &pros_w,
            ),
            ("prosody_classifier.bias", QuantType::F32, &[8], &pros_b),
        ],
    );
    let st = SafeTensorsFile::parse(&st_bytes).expect("parse");

    let rm = RewardModelHead::new(4, digest, "v1.0", 0.5).expect("rm");
    let chosen = [2.0_f32, 2.0, 2.0, 2.0];
    let rejected = [-2.0_f32, -2.0, -2.0, -2.0];
    let eval = rm.score_hidden(&chosen, "doc-1", &st).expect("score");
    let gate_sum: f32 = eval.gate_weights.iter().sum();
    assert!((gate_sum - 1.0).abs() < 1e-6);
    eval.scorecard.validate().expect("valid scorecard");
    let pair = rm.rank_pair(&chosen, &rejected, &st).expect("rank pair");
    assert!(pair.chosen_preferred);
    assert!(pair.margin > 0.0);

    // Dialogue segmentation with nested quotes & multi-byte UTF-8.
    let story = "Café. \u{201C}Wait, \u{2018}run!\u{2019} now.\u{201D} She paused.";
    let spans = segment_dialogue_spans(story).expect("segment");
    assert!(spans.iter().any(|s| s.quote_depth == 2 && s.is_dialogue));
    for s in &spans {
        assert!(
            story
                .get(s.byte_start as usize..s.byte_end as usize)
                .is_some()
        );
    }

    let spk = SpeakerAttributionHead::new(4, 3, 0, 0.7).expect("spk");
    let attr_confident = spk
        .attribute_span(spans[1], &[0.0, 2.0, 0.0, 0.0], &st)
        .expect("attr");
    assert_eq!(attr_confident.speaker_id, 1);
    assert!(!attr_confident.is_narrator_fallback);
    let attr_fallback = spk
        .attribute_span(spans[1], &[0.0, 0.0, 0.0, 0.0], &st)
        .expect("fallback");
    assert_eq!(attr_fallback.speaker_id, 0);
    assert!(attr_fallback.is_narrator_fallback);

    let tagger = EmotionProsodyTagger { hidden_dim: 4 };
    let cue = tagger
        .tag_span(spans[1].byte_start, spans[1].byte_end, &[0.0; 4], &st)
        .expect("cue");
    assert_eq!(cue.cue, ProsodyCueKind::Joyful);

    // Readability monotonicity.
    let simple = score_readability("The cat sat. It ran fast.", None, None).expect("simple");
    let complex = score_readability(
        "Unquestionably, epistemological presuppositions extraordinarily complicate phenomenological interpretations throughout contemporary interdisciplinary scholarship.",
        None,
        None,
    )
    .expect("complex");
    assert!(complex.grade_level > simple.grade_level);
    assert_eq!(simple.complexity_band, ReadabilityBand::Elementary);
}

#[test]
fn m12_sasrec_causal_invariance_and_diversity_reranker() {
    let mut state = SasRecState::new(3, 10).expect("state");
    state.push(1).expect("p1");
    state.push(2).expect("p2");
    state.push(3).expect("p3");
    state.push(4).expect("p4");
    assert_eq!(state.items(), &[2, 3, 4]);
    state.clear();
    assert_eq!(state.items(), [0_u32; 0]);

    let hidden = 4_usize;
    let emb = f32_bytes(&det_f32(8 * hidden, 31, 0.1));
    let pos = f32_bytes(&det_f32(6 * hidden, 32, 0.05));
    let norm = ones_bytes(hidden);
    let w = f32_bytes(&det_f32(hidden * hidden, 33, 0.05));
    let st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "sasrec")],
        &[
            ("sasrec.item_embd.weight", QuantType::F32, &[8, 4], &emb),
            ("sasrec.pos_embd.weight", QuantType::F32, &[6, 4], &pos),
            ("sasrec.layer.0.norm1.weight", QuantType::F32, &[4], &norm),
            ("sasrec.layer.0.q.weight", QuantType::F32, &[4, 4], &w),
            ("sasrec.layer.0.k.weight", QuantType::F32, &[4, 4], &w),
            ("sasrec.layer.0.v.weight", QuantType::F32, &[4, 4], &w),
            ("sasrec.layer.0.o.weight", QuantType::F32, &[4, 4], &w),
            ("sasrec.layer.0.norm2.weight", QuantType::F32, &[4], &norm),
            ("sasrec.layer.0.fc1.weight", QuantType::F32, &[4, 4], &w),
            ("sasrec.layer.0.fc2.weight", QuantType::F32, &[4, 4], &w),
            ("sasrec.final_norm.weight", QuantType::F32, &[4], &norm),
        ],
    );
    let st = SafeTensorsFile::parse(&st_bytes).expect("parse");
    let model = SasRecModel::new(SasRecConfig {
        num_items: 8,
        max_seq_len: 6,
        hidden_dim: 4,
        num_layers: 1,
        num_heads: 2,
        norm_eps: 1e-5,
        max_param_bytes: 100 * 1024 * 1024,
    })
    .expect("model");

    // Causal mask prevents future-item leakage: positions 0..2 match regardless of item 2.
    let s1 = model.encode_sequence(&[1, 2, 3], &st).expect("s1");
    let s2 = model.encode_sequence(&[1, 2, 7], &st).expect("s2");
    for i in 0..(2 * hidden) {
        assert!((s1[i] - s2[i]).abs() < 1e-6);
    }

    let top = model.top_k(&[1, 2], &[3, 4, 5, 6], 2, &st).expect("top_k");
    assert_eq!(top.len(), 2);
    assert!(top[0].1 >= top[1].1);
    assert!((ndcg_at_k(&[10, 20], &[10], 2) - 1.0).abs() < 1e-6);

    // Diversity/fatigue reranker repeat suppression & tie-breaking.
    let reranker = DiversityReranker::new(DiversityRerankConfig {
        diversity_lambda: 0.7,
        cooldown_window: 2,
        repeat_penalty: 0.8,
        calibration_weight: 0.2,
        target_domain_shares: [0.25, 0.25, 0.25, 0.25],
    })
    .expect("reranker");
    let cands = vec![
        RerankCandidate {
            item_id: 20,
            domain: CandidateDomain::Anime,
            base_score: 0.9,
            tags: vec![1, 2],
            embedding: None,
        },
        RerankCandidate {
            item_id: 10,
            domain: CandidateDomain::Anime,
            base_score: 0.9,
            tags: vec![1, 2],
            embedding: None,
        },
        RerankCandidate {
            item_id: 30,
            domain: CandidateDomain::Music,
            base_score: 0.85,
            tags: vec![9],
            embedding: None,
        },
    ];
    let ranked = reranker.rerank(&cands, &[10], 3).expect("rerank");
    assert_eq!(ranked[0].0, 20); // 10 suppressed by cooldown
    assert_eq!(ranked[1].0, 30); // music boosted by diversity & calibration
    assert_eq!(ranked[2].0, 10);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end AKT + FSRS + Socratic + LogBERT + basic-block test"
)]
fn m12_akt_fsrs_socratic_logbert_and_basic_block() {
    let hidden = 4_usize;
    let emb_c = f32_bytes(&det_f32(6 * hidden, 41, 0.1));
    let emb_r = f32_bytes(&det_f32(2 * hidden, 42, 0.1));
    let norm = ones_bytes(hidden);
    let w = f32_bytes(&det_f32(hidden * hidden, 43, 0.05));
    let m_w = f32_bytes(&det_f32(hidden, 44, 0.2));
    let fsrs_w = f32_bytes(&[0.1, 0.2, -0.1, 0.3, 0.2, 0.5, 0.1, 0.4]);
    let soc_w = f32_bytes(&[3.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0]);
    let log_emb = f32_bytes(&det_f32(8 * hidden, 45, 0.1));
    let log_pos = f32_bytes(&det_f32(8 * hidden, 46, 0.05));
    let mlm_w = f32_bytes(&vec![0.0_f32; 8 * hidden]);
    let mlm_b = f32_bytes(&[5.0, 4.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0]);

    let st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "akt")],
        &[
            ("akt.concept_embd.weight", QuantType::F32, &[6, 4], &emb_c),
            ("akt.response_embd.weight", QuantType::F32, &[2, 4], &emb_r),
            ("akt.q.weight", QuantType::F32, &[4, 4], &w),
            ("akt.k.weight", QuantType::F32, &[4, 4], &w),
            ("akt.v.weight", QuantType::F32, &[4, 4], &w),
            ("akt.o.weight", QuantType::F32, &[4, 4], &w),
            ("akt.norm.weight", QuantType::F32, &[4], &norm),
            ("akt.mastery_head.weight", QuantType::F32, &[1, 4], &m_w),
            ("fsrs.weight", QuantType::F32, &[2, 4], &fsrs_w),
            ("socratic_rubric.weight", QuantType::F32, &[2, 4], &soc_w),
            (
                "logbert.token_embd.weight",
                QuantType::F32,
                &[8, 4],
                &log_emb,
            ),
            ("logbert.pos_embd.weight", QuantType::F32, &[8, 4], &log_pos),
            ("logbert.layer.0.norm1.weight", QuantType::F32, &[4], &norm),
            ("logbert.layer.0.q.weight", QuantType::F32, &[4, 4], &w),
            ("logbert.layer.0.k.weight", QuantType::F32, &[4, 4], &w),
            ("logbert.layer.0.v.weight", QuantType::F32, &[4, 4], &w),
            ("logbert.layer.0.o.weight", QuantType::F32, &[4, 4], &w),
            ("logbert.layer.0.norm2.weight", QuantType::F32, &[4], &norm),
            ("logbert.layer.0.fc1.weight", QuantType::F32, &[4, 4], &w),
            ("logbert.layer.0.fc2.weight", QuantType::F32, &[4, 4], &w),
            ("logbert.mlm_head.weight", QuantType::F32, &[8, 4], &mlm_w),
            ("logbert.mlm_head.bias", QuantType::F32, &[8], &mlm_b),
        ],
    );
    let st = SafeTensorsFile::parse(&st_bytes).expect("parse");

    // AKT causal mastery tracing.
    let akt = AktModel::new(AktConfig {
        num_concepts: 6,
        max_seq_len: 8,
        hidden_dim: 4,
        num_heads: 2,
        decay_rate: 0.5,
        norm_eps: 1e-5,
    })
    .expect("akt");
    let h1 = vec![
        InteractionRecord {
            concept_id: 0,
            correct: true,
            elapsed_secs: 0.0,
        },
        InteractionRecord {
            concept_id: 1,
            correct: false,
            elapsed_secs: 10.0,
        },
        InteractionRecord {
            concept_id: 2,
            correct: true,
            elapsed_secs: 20.0,
        },
    ];
    let h2 = vec![
        h1[0],
        h1[1],
        InteractionRecord {
            concept_id: 5,
            correct: false,
            elapsed_secs: 50.0,
        },
    ];
    let c1 = akt.trace_mastery_curve(&h1, &st).expect("c1");
    let c2 = akt.trace_mastery_curve(&h2, &st).expect("c2");
    assert!((c1[0] - c2[0]).abs() < 1e-6);
    assert!((c1[1] - c2[1]).abs() < 1e-6);
    assert!((0.0..=1.0).contains(&akt.predict_latest_mastery(&h1, &st).expect("latest")));

    // FSRS exact invariants and strict monotonicity.
    let stability = 5.0_f32;
    let r_s = fsrs_retrievability(stability, stability).expect("r(s,s)");
    assert!((r_s - 0.9).abs() < 1e-5);
    let half_life = fsrs_half_life_days(stability);
    let r_half = fsrs_retrievability(half_life, stability).expect("r(half)");
    assert!((r_half - 0.5).abs() < 1e-5);
    let fsrs = NeuralFsrsHead { input_dim: 4 };
    let mut prev_recall = 1.1_f32;
    for day in [0.0_f32, 1.0, 5.0, 20.0, 100.0] {
        let forecast = fsrs.predict(&[0.5, 0.2, 0.1, 0.4], day, &st).expect("fsrs");
        assert!(forecast.retrievability < prev_recall);
        prev_recall = forecast.retrievability;
    }

    // Socratic giveaway head.
    let soc = SocraticGiveawayHead {
        hidden_dim: 4,
        giveaway_threshold: 0.6,
    };
    let v_bad = soc.evaluate(&[2.0, 0.0, 0.0, 0.0], &st).expect("bad");
    assert!(v_bad.is_giveaway && v_bad.penalty > 0.0);
    let v_good = soc.evaluate(&[0.0, 2.0, 0.0, 0.0], &st).expect("good");
    assert!(!v_good.is_giveaway && v_good.penalty == 0.0);

    // LogBERT normalization + normal vs injected anomaly detection.
    let norm_log = normalize_log_template(
        "2026-04-01T12:00:00Z kernel [4211] pid=9981 addr 0xdeadbeef ip 192.0.2.10 count 42",
    );
    assert!(norm_log.contains("<TS>"));
    assert!(norm_log.contains("[<PID>]"));
    assert!(norm_log.contains("pid=<PID>"));
    assert!(norm_log.contains("<ADDR>"));
    assert!(norm_log.contains("<IP>"));
    assert!(norm_log.contains("<NUM>"));

    let logbert = LogBertEncoder::new(LogBertConfig {
        vocab_size: 8,
        max_seq_len: 8,
        hidden_dim: 4,
        num_heads: 2,
        num_layers: 1,
        top_k_normal: 2,
        anomaly_ratio_threshold: 0.25,
        norm_eps: 1e-5,
    })
    .expect("logbert");
    let normal_report = logbert.score_sequence(&[0, 1, 0, 1], &st).expect("normal");
    let anom_report = logbert.score_sequence(&[7, 6, 5, 4], &st).expect("anom");
    assert!(!normal_report.is_anomalous);
    assert!(anom_report.is_anomalous);
    assert!(anom_report.mean_nll > normal_report.mean_nll);

    // Basic-block normalization + L2-normalized similarity embeddings.
    assert_eq!(
        normalize_asm_instruction("MOV rax, 0x00401000"),
        "mov rax, <ADDR>"
    );
    assert_eq!(normalize_asm_instruction("ADD r0, #16"), "add r0, <IMM>");
    let bb = BasicBlockEncoder { encoder: logbert };
    let e1 = bb.embed_block(&[0, 1, 2], &st).expect("e1");
    let e2 = bb.embed_block(&[0, 1, 2], &st).expect("e2");
    let norm_sq: f32 = e1.iter().map(|v| v * v).sum();
    assert!((norm_sq - 1.0).abs() < 1e-5);
    assert!((BasicBlockEncoder::cosine_similarity(&e1, &e2).expect("cos") - 1.0).abs() < 1e-5);
}
