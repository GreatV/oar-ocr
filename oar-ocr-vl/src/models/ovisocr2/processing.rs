use super::config::{OvisOcr2ImageProcessorConfig, OvisOcr2VisionConfig};
use crate::backbones::qwen_vl_processing::QwenVlImageProcessorConfig;
use crate::backbones::qwen3_5::vlm_config::Qwen35VlProcessorConfig;
pub use crate::backbones::qwen3_5::vlm_processing::Qwen35VlImageInputs as OvisOcr2ImageInputs;
use crate::backbones::qwen3_5::vlm_processing::{Qwen35VlResize, preprocess_validated};
use crate::error::Error;
use candle_core::{DType, Device};
use image::RgbImage;

impl OvisOcr2ImageProcessorConfig {
    pub(super) fn processor(
        &self,
        vision: &OvisOcr2VisionConfig,
    ) -> Result<Qwen35VlProcessorConfig, Error> {
        self.validate()?;
        vision.validate()?;
        let (min, max) = self.runtime_pixel_bounds();
        let processor = Qwen35VlProcessorConfig {
            processor_class: self.processor_class.clone(),
            image_processor: QwenVlImageProcessorConfig {
                size: None,
                min_pixels: Some(min),
                max_pixels: Some(max),
                do_resize: self.do_resize,
                do_rescale: self.do_rescale,
                do_normalize: self.do_normalize,
                do_convert_rgb: self.do_convert_rgb,
                patch_size: self.patch_size,
                temporal_patch_size: self.temporal_patch_size,
                merge_size: self.merge_size,
                resample: self.resample,
                rescale_factor: self.rescale_factor,
                image_mean: self.image_mean.clone(),
                image_std: self.image_std.clone(),
            },
        };
        processor.validate_vision_compatibility_for(vision, "OvisOCR2")?;
        Ok(processor)
    }
}

pub fn preprocess_image(
    image: &RgbImage,
    cfg: &OvisOcr2ImageProcessorConfig,
    vision_cfg: &OvisOcr2VisionConfig,
    device: &Device,
    dtype: DType,
) -> Result<OvisOcr2ImageInputs, Error> {
    let processor = cfg.processor(vision_cfg)?;
    preprocess_validated(
        image,
        &processor,
        Qwen35VlResize::Pillow,
        "OvisOCR2",
        device,
        dtype,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ovisocr2::config::OvisOcr2ImageProcessorSize;
    use candle_nn::Activation;
    use image::Rgb;

    fn processor_config() -> OvisOcr2ImageProcessorConfig {
        OvisOcr2ImageProcessorConfig {
            size: OvisOcr2ImageProcessorSize {
                shortest_edge: 256 * 256,
                longest_edge: 4096 * 4096,
            },
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            do_resize: true,
            do_rescale: true,
            do_normalize: true,
            do_convert_rgb: true,
            rescale_factor: 1.0 / 255.0,
            resample: None,
            processor_class: None,
            image_processor_type: None,
        }
    }

    fn vision_config() -> OvisOcr2VisionConfig {
        OvisOcr2VisionConfig {
            model_type: "qwen3_5".to_string(),
            depth: 12,
            hidden_size: 768,
            intermediate_size: 3072,
            num_heads: 12,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 1024,
            num_position_embeddings: 2304,
            hidden_act: Activation::GeluPytorchTanh,
            initializer_range: 0.02,
            deepstack_visual_indexes: Vec::new(),
        }
    }

    #[test]
    fn preprocess_uses_official_minimum_area_and_merge_order()
    -> Result<(), Box<dyn std::error::Error>> {
        let image = RgbImage::from_pixel(32, 32, Rgb([255, 255, 255]));
        let inputs = preprocess_image(
            &image,
            &processor_config(),
            &vision_config(),
            &Device::Cpu,
            DType::F32,
        )?;

        assert_eq!(inputs.grid_thw, (1, 28, 28));
        assert_eq!(inputs.num_image_tokens, 196);
        assert_eq!(inputs.pixel_values.dims(), &[784, 1536]);
        let first_patch = inputs.pixel_values.narrow(0, 0, 1)?.flatten_all()?;
        assert!(
            first_patch
                .to_vec1::<f32>()?
                .into_iter()
                .all(|value| (value - 1.0).abs() < 1e-6)
        );
        Ok(())
    }

    #[test]
    fn preprocess_rejects_processor_vision_mismatch() {
        let image = RgbImage::new(448, 448);
        let mut vision = vision_config();
        vision.patch_size = 14;
        let error = preprocess_image(
            &image,
            &processor_config(),
            &vision,
            &Device::Cpu,
            DType::F32,
        )
        .unwrap_err();
        assert!(error.to_string().contains("patch_size mismatch"));
    }

    #[test]
    fn preprocess_rejects_empty_image() {
        let error = preprocess_image(
            &RgbImage::new(0, 0),
            &processor_config(),
            &vision_config(),
            &Device::Cpu,
            DType::F32,
        )
        .unwrap_err();
        assert!(error.to_string().contains("must be non-empty"));
    }
}
