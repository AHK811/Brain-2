use crate::model::ModelSpec;
use anyhow::{ensure, Result};

/// A segment in the final causal sequence. Media must already be encoded and projected
/// into the shared Brain hidden dimension before it reaches the Rust inference runtime.
#[derive(Debug, Clone, Copy)]
pub enum InputSegment<'a> {
    TextTokens(&'a [u32]),
    ImageEmbeddings(&'a [f32]),
    AudioEmbeddings(&'a [f32]),
}

pub fn assemble_embeddings(
    spec: &ModelSpec,
    token_embeddings: &[f32],
    segments: &[InputSegment<'_>],
) -> Result<Vec<f32>> {
    let width = spec.d_model;
    ensure!(width > 0, "d_model must be positive");
    let expected_table_len = spec
        .vocab_size
        .checked_mul(width)
        .ok_or_else(|| anyhow::anyhow!("token embedding table shape overflows usize"))?;
    ensure!(
        token_embeddings.len() == expected_table_len,
        "token embedding table has {} floats; expected {}",
        token_embeddings.len(),
        expected_table_len
    );
    ensure!(
        !segments.is_empty(),
        "multimodal input needs at least one segment"
    );

    let mut output = Vec::new();
    let mut sequence = 0usize;
    for segment in segments {
        match segment {
            InputSegment::TextTokens(ids) => {
                ensure!(!ids.is_empty(), "text segment cannot be empty");
                for &raw_id in *ids {
                    ensure!(
                        sequence < spec.context_len,
                        "multimodal sequence exceeds context_len {}",
                        spec.context_len
                    );
                    let id = raw_id as usize;
                    ensure!(
                        id < spec.vocab_size,
                        "token id {id} outside vocab {}",
                        spec.vocab_size
                    );
                    let start = id * width;
                    output.extend_from_slice(&token_embeddings[start..start + width]);
                    sequence += 1;
                }
            }
            InputSegment::ImageEmbeddings(values) | InputSegment::AudioEmbeddings(values) => {
                ensure!(
                    !values.is_empty(),
                    "media embedding segment cannot be empty"
                );
                ensure!(
                    values.len().is_multiple_of(width),
                    "media embedding length {} is not divisible by d_model {width}",
                    values.len()
                );
                ensure!(
                    values.iter().all(|value| value.is_finite()),
                    "media embeddings must contain only finite values"
                );
                ensure!(
                    sequence <= spec.context_len,
                    "multimodal sequence exceeds context_len {}",
                    spec.context_len
                );
                let media_tokens = values.len() / width;
                ensure!(
                    media_tokens <= spec.context_len - sequence,
                    "multimodal sequence exceeds context_len {}",
                    spec.context_len
                );
                sequence += media_tokens;
                output.extend_from_slice(values);
            }
        }
        ensure!(
            sequence <= spec.context_len,
            "multimodal sequence length {sequence} exceeds context_len {}",
            spec.context_len
        );
    }
    ensure!(sequence > 0, "multimodal input cannot be empty");
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> ModelSpec {
        ModelSpec {
            name: "test".to_string(),
            d_model: 4,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 2,
            vocab_size: 4,
            context_len: 4,
            mlp_hidden: 64,
            n_experts: 1,
            experts_per_token: 1,
            router_aux_loss_coef: 0.0,
            router_z_loss_coef: 0.0,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            dropout: 0.0,
            tie_embeddings: false,
            qkv_fused: true,
            init_std: 0.02,
            residual_scale_layers: 1,
            param_budget: 1,
            param_tolerance: 1.0,
        }
    }

    #[test]
    fn assembles_text_and_projected_media_in_segment_order() {
        let spec = spec();
        let table: Vec<f32> = (0..16).map(|value| value as f32).collect();
        let image = [100.0, 101.0, 102.0, 103.0];
        let audio = [200.0, 201.0, 202.0, 203.0];
        let got = assemble_embeddings(
            &spec,
            &table,
            &[
                InputSegment::TextTokens(&[1]),
                InputSegment::ImageEmbeddings(&image),
                InputSegment::AudioEmbeddings(&audio),
                InputSegment::TextTokens(&[3]),
            ],
        )
        .unwrap();
        assert_eq!(
            got,
            vec![
                4.0, 5.0, 6.0, 7.0, 100.0, 101.0, 102.0, 103.0, 200.0, 201.0, 202.0, 203.0, 12.0,
                13.0, 14.0, 15.0,
            ]
        );
    }

    #[test]
    fn rejects_bad_media_width_and_nonfinite_values() {
        let spec = spec();
        let table = vec![0.0; 16];
        assert!(assemble_embeddings(
            &spec,
            &table,
            &[InputSegment::ImageEmbeddings(&[1.0, 2.0, 3.0])]
        )
        .is_err());
        assert!(assemble_embeddings(
            &spec,
            &table,
            &[InputSegment::AudioEmbeddings(&[1.0, f32::NAN, 3.0, 4.0])]
        )
        .is_err());
    }

    #[test]
    fn rejects_overlong_sequences_and_unknown_tokens() {
        let spec = spec();
        let table = vec![0.0; 16];
        assert!(
            assemble_embeddings(&spec, &table, &[InputSegment::TextTokens(&[0, 1, 2, 3, 0])])
                .is_err()
        );
        assert!(assemble_embeddings(&spec, &table, &[InputSegment::TextTokens(&[4])]).is_err());
    }
}
