//! Alignment checks for the OvisOCR2 configuration of the Qwen3-VL tower.
use super::OvisOcr2VisionConfig;
use crate::Error;
use crate::backbones::qwen3_5::vlm::validate_patch_count;
use crate::backbones::qwen3_vl::Qwen3VlVisionModel;
use candle_core::Tensor;
use candle_core::{DType, Device};
use candle_nn::Activation;
use candle_nn::VarBuilder;
use std::collections::HashMap;

fn tiny_config() -> OvisOcr2VisionConfig {
    OvisOcr2VisionConfig {
        model_type: "qwen3_5".to_string(),
        depth: 2,
        hidden_size: 4,
        intermediate_size: 8,
        num_heads: 1,
        in_channels: 3,
        patch_size: 1,
        spatial_merge_size: 1,
        temporal_patch_size: 1,
        out_hidden_size: 4,
        num_position_embeddings: 4,
        hidden_act: Activation::GeluPytorchTanh,
        initializer_range: 0.02,
        deepstack_visual_indexes: Vec::new(),
    }
}

#[test]
fn converts_to_backbone_config_field_by_field() {
    let cfg = tiny_config();
    let backbone = cfg.to_qwen3_vl();
    assert_eq!(backbone.model_type, "qwen3_vl");
    assert_eq!(backbone.depth, cfg.depth);
    assert_eq!(backbone.hidden_size, cfg.hidden_size);
    assert_eq!(backbone.intermediate_size, cfg.intermediate_size);
    assert_eq!(backbone.num_heads, cfg.num_heads);
    assert_eq!(backbone.in_channels, cfg.in_channels);
    assert_eq!(backbone.patch_size, cfg.patch_size);
    assert_eq!(backbone.spatial_merge_size, cfg.spatial_merge_size);
    assert_eq!(backbone.temporal_patch_size, cfg.temporal_patch_size);
    assert_eq!(backbone.out_hidden_size, cfg.out_hidden_size);
    assert_eq!(
        backbone.num_position_embeddings,
        cfg.num_position_embeddings
    );
    assert_eq!(backbone.hidden_act, cfg.hidden_act);
    assert_eq!(
        backbone.deepstack_visual_indexes,
        cfg.deepstack_visual_indexes
    );
    backbone.validate().unwrap();
}

#[test]
fn loads_and_forwards_through_the_model_load_path() -> Result<(), Error> {
    let cfg = tiny_config();
    let device = Device::Cpu;
    let prefix = "model.visual";
    let mut tensors = HashMap::new();
    let mut add = |name: String, shape: &[usize], ones| -> candle_core::Result<()> {
        let tensor = if ones {
            Tensor::ones(shape, DType::F32, &device)?
        } else {
            Tensor::zeros(shape, DType::F32, &device)?
        };
        tensors.insert(name, tensor);
        Ok(())
    };
    add(
        format!("{prefix}.patch_embed.proj.weight"),
        &[4, 3, 1, 1, 1],
        false,
    )?;
    add(format!("{prefix}.patch_embed.proj.bias"), &[4], false)?;
    add(format!("{prefix}.pos_embed.weight"), &[4, 4], false)?;
    let mut layers = vec![
        (format!("{prefix}.merger.norm"), 4, None),
        (format!("{prefix}.merger.linear_fc1"), 4, Some(4)),
        (format!("{prefix}.merger.linear_fc2"), 4, Some(4)),
    ];
    for layer in 0..cfg.depth {
        for (name, output, input) in [
            ("norm1", 4, None),
            ("norm2", 4, None),
            ("attn.qkv", 12, Some(4)),
            ("attn.proj", 4, Some(4)),
            ("mlp.linear_fc1", 8, Some(4)),
            ("mlp.linear_fc2", 4, Some(8)),
        ] {
            layers.push((format!("{prefix}.blocks.{layer}.{name}"), output, input));
        }
    }
    for (name, output, input) in layers {
        if let Some(input) = input {
            add(format!("{name}.weight"), &[output, input], false)?;
        } else {
            add(format!("{name}.weight"), &[output], true)?;
        }
        add(format!("{name}.bias"), &[output], false)?;
    }
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
    let model = Qwen3VlVisionModel::load(&cfg.to_qwen3_vl(), vb.pp("model").pp("visual"))?;
    let output = model
        .forward(&Tensor::zeros((4, 3), DType::F32, &device)?, &[(1, 2, 2)])?
        .0;
    assert_eq!(output.dims(), &[4, 4]);
    Ok(())
}

#[test]
fn rejects_patch_count_mismatch() {
    let device = Device::Cpu;
    let error = validate_patch_count(
        "OvisOCR2",
        &Tensor::zeros((3, 3), DType::F32, &device).unwrap(),
        (1, 2, 2),
    )
    .unwrap_err();
    assert!(error.to_string().contains("does not match grid"));
    validate_patch_count(
        "OvisOCR2",
        &Tensor::zeros((4, 3), DType::F32, &device).unwrap(),
        (1, 2, 2),
    )
    .unwrap();
}
