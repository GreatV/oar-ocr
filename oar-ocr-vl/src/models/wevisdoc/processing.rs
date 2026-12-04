//! Image preprocessing for WeVisDoc (Qwen2VLImageProcessorFast semantics).

use super::config::Qwen3VlVisionConfig;
use crate::backbones::qwen_vl_processing::{QwenVlImageProcessorConfig, preprocess_images};
use crate::error::Error;
use crate::runtime::checkpoint::load_json_config;
use crate::utils::image::qwen_vl_resize;
use candle_core::{DType, Device, Tensor};
use image::RgbImage;
use std::path::Path;

/// Preprocessed inputs for one page image.
#[derive(Debug, Clone)]
pub struct WeVisDocImageInputs {
    pub pixel_values: Tensor,
    pub grid_thw: (usize, usize, usize),
    pub num_image_tokens: usize,
}

pub(crate) fn load_image_processor_config(
    path: impl AsRef<Path>,
) -> Result<QwenVlImageProcessorConfig, Error> {
    let cfg: QwenVlImageProcessorConfig =
        load_json_config(path, "WeVisDoc", "preprocessor_config.json")?;
    cfg.validate()?;
    Ok(cfg)
}

/// CPU-only planning for one page image: mirrors the upscale + resize the
/// real preprocessing performs and returns the resulting image-token count.
/// Lets callers know the decode bucket — and release stale fixed KV —
/// before anything is uploaded to the device.
pub fn plan_num_image_tokens(
    image: &RgbImage,
    cfg: &QwenVlImageProcessorConfig,
) -> Result<usize, Error> {
    cfg.validate()?;
    // Mirror preprocess_image's exact sequence through the pure dims
    // functions: pad to the ratio limit, upscale the short edge, then
    // resize. No pixel buffers are touched.
    let factor = (cfg.merge_size * cfg.patch_size) as u32;
    let (w, h) = {
        let (pw, ph) = padded_dims(image.width(), image.height(), SMART_RESIZE_MAX_RATIO);
        upscaled_dims(pw, ph, factor)
    };
    let (min_pixels, max_pixels) = if cfg.do_resize {
        cfg.pixel_bounds()?
    } else {
        (0, 0)
    };
    let (rh, rw) = if cfg.do_resize {
        crate::runtime::image::smart_resize(h, w, factor, min_pixels, max_pixels)?
    } else {
        (h, w)
    };
    if rh % cfg.patch_size as u32 != 0 || rw % cfg.patch_size as u32 != 0 {
        return Err(Error::InvalidInput {
            message: format!(
                "WeVisDoc preprocessing plan: {rh}x{rw} not divisible by patch {}",
                cfg.patch_size
            ),
        });
    }
    let grid_h = rh / cfg.patch_size as u32;
    let grid_w = rw / cfg.patch_size as u32;
    let merge_group = cfg.merge_size * cfg.merge_size;
    Ok(grid_h as usize * grid_w as usize / merge_group)
}

pub(crate) fn validate_processor_vision_compatibility(
    cfg: &QwenVlImageProcessorConfig,
    vision: &Qwen3VlVisionConfig,
) -> Result<(), Error> {
    if cfg.patch_size != vision.patch_size {
        return Err(Error::Config {
            message: format!(
                "WeVisDoc patch_size mismatch: processor {} != vision {}",
                cfg.patch_size, vision.patch_size
            ),
        });
    }
    if cfg.temporal_patch_size != vision.temporal_patch_size {
        return Err(Error::Config {
            message: format!(
                "WeVisDoc temporal_patch_size mismatch: processor {} != vision {}",
                cfg.temporal_patch_size, vision.temporal_patch_size
            ),
        });
    }
    if cfg.merge_size != vision.spatial_merge_size {
        return Err(Error::Config {
            message: format!(
                "WeVisDoc merge_size mismatch: processor {} != vision {}",
                cfg.merge_size, vision.spatial_merge_size
            ),
        });
    }
    if vision.in_channels != 3 {
        return Err(Error::Config {
            message: format!(
                "WeVisDoc image preprocessing supports three RGB channels, got {}",
                vision.in_channels
            ),
        });
    }
    Ok(())
}

/// Resize, rescale, normalize, and patchify one page image.
///
/// The processor's `size.shortest_edge`/`longest_edge` entries are minimum /
/// maximum pixel *areas* (65536..=16777216 for WeVisDoc), matching the
/// `Qwen2VLImageProcessorFast` checkpoint metadata.
pub fn preprocess_image(
    image: &RgbImage,
    cfg: &QwenVlImageProcessorConfig,
    vision: &Qwen3VlVisionConfig,
    device: &Device,
    dtype: DType,
) -> Result<WeVisDocImageInputs, Error> {
    validate_processor_vision_compatibility(cfg, vision)?;
    // Document-parser crops can be narrower than the patch grid on one
    // side (for example a 10x200 rule). Pad the aspect ratio first, then
    // scale up to the patch grid: the other order lets a 1x4096 rule
    // upscale into 32x131072 before the pad multiplies it into ~86M
    // pixels, blowing up peak memory.
    let image = pad_to_ratio(image, SMART_RESIZE_MAX_RATIO);
    let min_edge = (cfg.merge_size * cfg.patch_size) as u32;
    let image = upscale_min_edge(&image, min_edge)?;
    let inputs = preprocess_images(std::slice::from_ref(&image), cfg, device, dtype, "WeVisDoc")?;
    let grid_thw = *inputs
        .image_grid_thw
        .first()
        .ok_or_else(|| Error::InvalidInput {
            message: "WeVisDoc preprocessing produced no image grid".to_string(),
        })?;
    let merge_group = cfg.merge_size * cfg.merge_size;
    let num_image_tokens = grid_thw.0 * grid_thw.1 * grid_thw.2 / merge_group;
    Ok(WeVisDocImageInputs {
        pixel_values: inputs.pixel_values,
        grid_thw,
        num_image_tokens,
    })
}

/// `smart_resize` rejects aspect ratios above 200.
const SMART_RESIZE_MAX_RATIO: f32 = 200.0;

/// Target dims after padding the short side so the aspect ratio is within
/// the processor's limit. Pure arithmetic — no pixel buffers touched.
fn padded_dims(w: u32, h: u32, max_ratio: f32) -> (u32, u32) {
    if w == 0 || h == 0 {
        return (w, h);
    }
    let ratio = w.max(h) as f32 / w.min(h) as f32;
    if ratio <= max_ratio {
        return (w, h);
    }
    if w > h {
        (w, ((w as f32 / max_ratio).ceil() as u32).max(1))
    } else {
        (((h as f32 / max_ratio).ceil() as u32).max(1), h)
    }
}

/// Target dims after scaling until the shorter edge reaches `min_edge`.
/// Pure arithmetic — no pixel buffers touched.
fn upscaled_dims(w: u32, h: u32, min_edge: u32) -> (u32, u32) {
    let min_dim = w.min(h);
    if min_dim == 0 || min_dim >= min_edge {
        return (w, h);
    }
    let scale = min_edge as f32 / min_dim as f32;
    (
        ((w as f32 * scale).ceil() as u32).max(min_edge),
        ((h as f32 * scale).ceil() as u32).max(min_edge),
    )
}

/// Pad the short side (centered, white) until the aspect ratio is within
/// the processor's limit, so extreme crops — a 1x4096 rule, say — survive
/// `smart_resize`'s ratio bound. Runs before any upscaling: padding the
/// already-upscaled image would multiply the pad into the upscale.
use image::Rgb;

fn pad_to_ratio(image: &RgbImage, max_ratio: f32) -> RgbImage {
    let (w, h) = image.dimensions();
    let (new_w, new_h) = padded_dims(w, h, max_ratio);
    if (new_w, new_h) == (w, h) {
        return image.clone();
    }
    let mut canvas = RgbImage::from_pixel(new_w, new_h, Rgb([255, 255, 255]));
    let x = ((new_w - w) / 2) as i64;
    let y = ((new_h - h) / 2) as i64;
    image::imageops::overlay(&mut canvas, image, x, y);
    canvas
}

/// Scale an image up until its shorter edge reaches `min_edge`, keeping the
/// aspect ratio. Images already at or above `min_edge` pass through
/// untouched. We use Pillow bicubic; the reference Qwen-family fast processor
/// uses torchvision antialiased bicubic and can round uint8 pixels differently.
fn upscale_min_edge(image: &RgbImage, min_edge: u32) -> Result<RgbImage, Error> {
    let (w, h) = image.dimensions();
    let (new_w, new_h) = upscaled_dims(w, h, min_edge);
    if (new_w, new_h) == (w, h) {
        return Ok(image.clone());
    }
    qwen_vl_resize(image, new_w, new_h, None)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::CONFIG;
    use super::*;

    fn processor_config() -> QwenVlImageProcessorConfig {
        serde_json::from_str(
            r#"{
              "size": {"longest_edge": 16777216, "shortest_edge": 65536},
              "patch_size": 16,
              "temporal_patch_size": 2,
              "merge_size": 2,
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5],
              "processor_class": "Qwen3VLProcessor",
              "image_processor_type": "Qwen2VLImageProcessorFast"
            }"#,
        )
        .unwrap()
    }

    fn vision_config() -> Qwen3VlVisionConfig {
        serde_json::from_str::<super::super::config::WeVisDocConfig>(CONFIG)
            .unwrap()
            .vision_config
    }

    #[test]
    fn preprocess_and_plan_handle_normal_narrow_and_extreme_crops() -> Result<(), Error> {
        let cfg = processor_config();
        cfg.validate()?;
        assert_eq!(cfg.pixel_bounds()?, (65536, 16_777_216));
        let vision = vision_config();

        // In-range 512x512 keeps exact grid (1, 32, 32) -> 256 tokens.
        let in_range = preprocess_image(
            &RgbImage::from_pixel(512, 512, Rgb([255; 3])),
            &cfg,
            &vision,
            &Device::Cpu,
            DType::F32,
        )?;
        assert_eq!(
            (
                in_range.grid_thw,
                in_range.num_image_tokens,
                in_range.pixel_values.dims()
            ),
            ((1, 32, 32), 256, &[1024, 1536][..])
        );

        // Below minimum area scales up to >= 65536 pixels with merge-aligned grid.
        let small = preprocess_image(
            &RgbImage::from_pixel(64, 64, Rgb([0; 3])),
            &cfg,
            &vision,
            &Device::Cpu,
            DType::F32,
        )?;
        let (t, h, w) = small.grid_thw;
        assert!(t == 1 && h * 16 * w * 16 >= 65536 && h.is_multiple_of(2) && w.is_multiple_of(2));

        // Pure dim helpers match pixel helpers and plan_num_image_tokens matches preprocess_image,
        // including extreme strips where padding must precede upscaling.
        let min_edge = (cfg.merge_size * cfg.patch_size) as u32;
        for (w, h) in [(80, 60), (10, 200), (200, 10), (31, 31), (1, 400), (400, 1)] {
            let img = RgbImage::from_pixel(w, h, Rgb([120, 140, 160]));
            let (pw, ph) = padded_dims(w, h, SMART_RESIZE_MAX_RATIO);
            let padded = pad_to_ratio(&img, SMART_RESIZE_MAX_RATIO);
            assert_eq!((pw, ph), padded.dimensions());
            let (uw, uh) = upscaled_dims(pw, ph, min_edge);
            let upscaled = upscale_min_edge(&padded, min_edge)?;
            assert_eq!((uw, uh), upscaled.dimensions());
            assert!(uw >= min_edge && uh >= min_edge && (uw as u64 * uh as u64) < 4_000_000);
            let planned = plan_num_image_tokens(&img, &cfg)?;
            let actual =
                preprocess_image(&img, &cfg, &vision, &Device::Cpu, DType::F32)?.num_image_tokens;
            assert_eq!(planned, actual, "{w}x{h}");
        }

        let mut bad_vision = vision;
        bad_vision.patch_size = 14;
        let err = preprocess_image(
            &RgbImage::from_pixel(512, 512, Rgb([255; 3])),
            &cfg,
            &bad_vision,
            &Device::Cpu,
            DType::F32,
        )
        .unwrap_err();
        assert!(err.to_string().contains("patch_size mismatch"));
        Ok(())
    }
}
