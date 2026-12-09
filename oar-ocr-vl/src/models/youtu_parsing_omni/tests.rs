use super::{config::Config, text::TextModel, vision::VisionModel};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Module, VarBuilder, linear_no_bias};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    config: Config,
    pixels: Vec<f32>,
    embeddings: Vec<f32>,
    vision: Vec<f32>,
    logits: Vec<f32>,
}

fn assert_close(actual: &Tensor, expected: &[f32]) {
    let actual = actual.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(error < 2e-5, "reference max absolute error {error}");
}

#[test]
fn encoder_and_latent_decoder_match_python_reference() -> candle_core::Result<()> {
    // The fixture comes from the checkpoint's Python model definition with
    // deterministic tiny weights; encoder flash attention is replaced by SDPA.
    let reference: Reference =
        serde_json::from_str(include_str!("fixtures/reference.json")).unwrap();
    reference.config.validate().unwrap();
    let device = Device::Cpu;
    let vb = VarBuilder::from_slice_safetensors(
        include_bytes!("fixtures/tiny.safetensors"),
        DType::F32,
        &device,
    )?;
    let vision = VisionModel::load(&reference.config.omni_config, vb.pp("model.omni_model"))?;
    let pixels = Tensor::from_vec(reference.pixels, (16, 12), &device)?;
    assert_close(&vision.forward(&pixels, 4, 4)?, &reference.vision);

    let config = &reference.config.text_config;
    let text = TextModel::load(
        config,
        vb.pp("model.language_model"),
        crate::Quantization::None,
    )?;
    let head = linear_no_bias(config.hidden_size, config.vocab_size, vb.pp("lm_head"))?;
    let embeds = Tensor::from_vec(reference.embeddings, (1, 7, 8), &device)?;
    let full = head.forward(&text.forward(&embeds, 0)?)?;
    assert_close(&full, &reference.logits);
    text.clear_cache();
    let mut parts = vec![head.forward(&text.forward(&embeds.narrow(1, 0, 4)?, 0)?)?];
    for offset in 4..7 {
        parts.push(head.forward(&text.forward(&embeds.narrow(1, offset, 1)?, offset)?)?);
    }
    assert_close(&Tensor::cat(&parts, 1)?, &reference.logits);
    text.clear_cache();
    assert_close(
        &head.forward(&text.forward(&embeds, 0)?)?,
        &reference.logits,
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_graph_mla_decode_matches_eager_and_grows_buckets() -> candle_core::Result<()> {
    let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
        return Ok(());
    };
    let reference: Reference =
        serde_json::from_str(include_str!("fixtures/reference.json")).unwrap();
    let config = &reference.config.text_config;

    // 1. F32 graph decode matches the Python reference logits.
    {
        let _drain = crate::runtime::decoder_graph::CudaGraphDrainGuard::new(&device);
        let vb = VarBuilder::from_slice_safetensors(
            include_bytes!("fixtures/tiny.safetensors"),
            DType::F32,
            &device,
        )?;
        let text = TextModel::load(
            config,
            vb.pp("model.language_model"),
            crate::Quantization::None,
        )?;
        let head = linear_no_bias(config.hidden_size, config.vocab_size, vb.pp("lm_head"))?;
        let embeds = Tensor::from_vec(reference.embeddings.clone(), (1, 7, 8), &device)?;

        let mut graph = super::graph::Graph::default();
        let mut parts = vec![head.forward(&text.forward(&embeds.narrow(1, 0, 4)?, 0)?)?];
        for offset in 4..7 {
            let step = embeds.narrow(1, offset, 1)?;
            let hidden = graph
                .forward(&text, &step, offset, 7)
                .expect("F32 graph forward")
                .expect("F32 graph captured");
            assert_eq!(graph.captured_cache_len(), Some(7));
            parts.push(head.forward(&hidden)?);
        }
        assert_close(&Tensor::cat(&parts, 1)?, &reference.logits);
        drop(graph);
        text.clear_cache();
    }

    // 2. F32 graph decode spans bucket growth (8 -> 12) and eager fallback (offset 12).
    {
        let _drain = crate::runtime::decoder_graph::CudaGraphDrainGuard::new(&device);
        let vb = VarBuilder::from_slice_safetensors(
            include_bytes!("fixtures/tiny.safetensors"),
            DType::F32,
            &device,
        )?;
        let eager = TextModel::load(
            config,
            vb.pp("model.language_model"),
            crate::Quantization::None,
        )?;
        let graphed = TextModel::load(
            config,
            vb.pp("model.language_model"),
            crate::Quantization::None,
        )?;
        let total = 13usize;
        let data: Vec<f32> = (0..total * config.hidden_size)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let embeds = Tensor::from_vec(data, (1, total, config.hidden_size), &device)?;

        let mut eager_out = vec![eager.forward(&embeds.narrow(1, 0, 4)?, 0)?];
        for offset in 4..total {
            eager_out.push(eager.forward(&embeds.narrow(1, offset, 1)?, offset)?);
        }

        let mut graph = super::graph::Graph::default();
        let mut graph_out = vec![graphed.forward(&embeds.narrow(1, 0, 4)?, 0)?];
        let capacity = 12usize;
        for offset in 4..total {
            let step = embeds.narrow(1, offset, 1)?;
            let captured = graph
                .forward(&graphed, &step, offset, capacity)
                .expect("F32 multi-bucket graph forward");
            let hidden = match captured {
                Some(h) => {
                    let expected_bucket = if offset < 8 { 8 } else { 12 };
                    assert_eq!(graph.captured_cache_len(), Some(expected_bucket));
                    h
                }
                None => {
                    assert_eq!(
                        offset, 12,
                        "only step past capacity should fall back to eager"
                    );
                    assert_eq!(graph.captured_cache_len(), None);
                    graphed.forward(&step, offset)?
                }
            };
            graph_out.push(hidden.copy()?);
        }
        for (idx, (e, g)) in eager_out.iter().zip(&graph_out).enumerate() {
            let step_err = (e - g)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                step_err < 2e-5,
                "F32 multi-bucket diverged at step_idx={idx}: step_err={step_err}"
            );
        }
        drop(graph);
        graphed.clear_cache();
        eager.clear_cache();
    }

    // 3. BF16 graph decode spans bucket growth (8 -> 12) and eager fallback (offset 12).
    {
        let _drain = crate::runtime::decoder_graph::CudaGraphDrainGuard::new(&device);
        let vb = VarBuilder::from_slice_safetensors(
            include_bytes!("fixtures/tiny.safetensors"),
            DType::BF16,
            &device,
        )?;
        let eager = TextModel::load(
            config,
            vb.pp("model.language_model"),
            crate::Quantization::None,
        )?;
        let graphed = TextModel::load(
            config,
            vb.pp("model.language_model"),
            crate::Quantization::None,
        )?;
        let total = 13usize;
        let data: Vec<f32> = (0..total * config.hidden_size)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let embeds = Tensor::from_vec(data, (1, total, config.hidden_size), &device)?
            .to_dtype(DType::BF16)?;

        let mut eager_out = vec![
            eager
                .forward(&embeds.narrow(1, 0, 4)?, 0)?
                .to_dtype(DType::F32)?,
        ];
        for offset in 4..total {
            eager_out.push(
                eager
                    .forward(&embeds.narrow(1, offset, 1)?, offset)?
                    .to_dtype(DType::F32)?,
            );
        }

        let mut graph = super::graph::Graph::default();
        let mut graph_out = vec![
            graphed
                .forward(&embeds.narrow(1, 0, 4)?, 0)?
                .to_dtype(DType::F32)?,
        ];
        let capacity = 12usize;
        for offset in 4..total {
            let step = embeds.narrow(1, offset, 1)?;
            let captured = graph
                .forward(&graphed, &step, offset, capacity)
                .expect("BF16 graph forward");
            let hidden = match captured {
                Some(h) => {
                    let expected_bucket = if offset < 8 { 8 } else { 12 };
                    assert_eq!(graph.captured_cache_len(), Some(expected_bucket));
                    h
                }
                None => {
                    assert_eq!(
                        offset, 12,
                        "only step past capacity should fall back to eager"
                    );
                    assert_eq!(graph.captured_cache_len(), None);
                    graphed.forward(&step, offset)?
                }
            };
            // Materialize an owned copy before the next replay overwrites the graph output buffer.
            graph_out.push(hidden.to_dtype(DType::F32)?);
        }
        for (idx, (e, g)) in eager_out.iter().zip(&graph_out).enumerate() {
            let step_err = (e - g)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                step_err < 1e-3,
                "BF16 graph decode diverged at step_idx={idx}: step_err={step_err}"
            );
        }
        drop(graph);
        graphed.clear_cache();
        eager.clear_cache();
    }

    Ok(())
}
