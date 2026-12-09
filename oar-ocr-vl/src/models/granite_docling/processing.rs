use crate::{
    Error,
    runtime::image::{image_to_chw, torch_bicubic_aa_resize},
};
use image::RgbImage;
use serde::Deserialize;
use std::fmt::Write;

const TILE: u32 = 512;
pub(super) const SEQ: usize = 256;

#[derive(Deserialize)]
pub(super) struct Processor {
    pub image_seq_len: usize,
    pub image_processor: ImageProcessor,
}
#[derive(Deserialize)]
#[serde(default)]
pub(super) struct ImageProcessor {
    pub size: Size,
    crop_to_patches: bool,
    min_patches: u32,
    max_patches: u32,
    max_tiles_per_side: u32,
    dense_max_patches: u32,
    dense_max_scale: f64,
    dense_min_aspect: f64,
    dense_max_aspect: f64,
    image_mean: [f64; 3],
    image_std: [f64; 3],
    rescale_factor: f64,
}
#[derive(Deserialize)]
pub(super) struct Size {
    pub width: u32,
    pub height: u32,
}
impl Default for ImageProcessor {
    fn default() -> Self {
        Self {
            size: Size {
                width: TILE,
                height: TILE,
            },
            crop_to_patches: true,
            min_patches: 1,
            max_patches: 32,
            max_tiles_per_side: 16,
            dense_max_patches: 0,
            dense_max_scale: 0.,
            dense_min_aspect: 0.,
            dense_max_aspect: 0.,
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954, 0.26130258, 0.27577711],
            rescale_factor: 1. / 255.,
        }
    }
}
impl ImageProcessor {
    pub fn validate(&self, image_size: usize) -> Result<(), Error> {
        if self.size.width as usize != image_size || self.size.height as usize != image_size {
            return Err(Error::config(
                "Granite Docling processor tile dimensions must match the vision encoder",
            ));
        }
        if !(1..=16).contains(&self.max_tiles_per_side)
            || self.min_patches == 0
            || self.max_patches < self.min_patches
            || self.min_patches > self.max_tiles_per_side.pow(2)
            || self.image_std.contains(&0.)
            || self.rescale_factor <= 0.
        {
            return Err(Error::config(
                "invalid Granite Docling image processor tiling or normalization parameters",
            ));
        }
        Ok(())
    }
    fn grid(&self, w: u32, h: u32, budget: u32) -> (u32, u32) {
        let aspect = f64::from(w) / f64::from(h);
        let area = f64::from(w) * f64::from(h);
        let mut candidates: Vec<_> = (1..=self.max_tiles_per_side)
            .flat_map(|cols| (1..=self.max_tiles_per_side).map(move |rows| (cols, rows)))
            .filter(|(cols, rows)| (self.min_patches..=budget).contains(&(cols * rows)))
            .collect();
        candidates.sort_by_key(|(cols, rows)| cols * rows);
        let mut best = (1, 1);
        let mut diff = f64::INFINITY;
        for (cols, rows) in candidates {
            let d = (aspect - f64::from(cols) / f64::from(rows)).abs();
            if d < diff
                || (d == diff
                    && area
                        > 0.5
                            * f64::from(self.size.width)
                            * f64::from(self.size.height)
                            * f64::from(cols * rows))
            {
                best = (cols, rows);
                diff = d;
            }
        }
        best
    }

    fn tile_grid(&self, w: u32, h: u32) -> (u32, u32) {
        if !self.crop_to_patches || self.max_patches <= 1 {
            return (1, 1);
        }
        let base = self.grid(w, h, self.max_patches);
        let aspect = f64::from(w) / f64::from(h);
        let scale = f64::from(base.0 * self.size.width) / f64::from(w);
        if self.dense_max_patches > 0
            && (self.dense_max_scale > 0. || self.dense_min_aspect > 0.)
            && (self.dense_max_scale <= 0. || scale < self.dense_max_scale)
            && aspect > self.dense_min_aspect
            && (self.dense_max_aspect <= 0. || aspect <= self.dense_max_aspect)
        {
            self.grid(w, h, self.dense_max_patches)
        } else {
            base
        }
    }

    pub fn tiles(&self, image: &RgbImage) -> Result<(Vec<f32>, String), Error> {
        let (w, h) = image.dimensions();
        if w == 0 || h == 0 {
            return Err(Error::invalid_input(
                "Granite Docling needs a nonempty image",
            ));
        }
        let (cols, rows) = self.tile_grid(w, h);
        let Size { width, height } = self.size;
        // The torchvision processor fuses rescaling into its float32 normalization constants.
        let scale = (1. / self.rescale_factor) as f32;
        let mean = self.image_mean.map(|v| v as f32 * scale);
        let std = self.image_std.map(|v| v as f32 * scale);
        let canvas = torch_bicubic_aa_resize(image, cols * width, rows * height)?;
        let count = cols * rows + u32::from(cols * rows > 1);
        let mut pixels = Vec::with_capacity((count * width * height * 3) as usize);
        for row in 0..rows {
            for col in 0..cols {
                let tile =
                    image::imageops::crop_imm(&canvas, col * width, row * height, width, height)
                        .to_image();
                pixels.extend(image_to_chw(&tile, &mean, &std, None));
            }
        }
        if rows * cols > 1 {
            pixels.extend(image_to_chw(
                &torch_bicubic_aa_resize(image, width, height)?,
                &mean,
                &std,
                None,
            ));
        }
        Ok((pixels, image_prompt(cols, rows, 1)))
    }
}
fn image_prompt(cols: u32, rows: u32, tokens_per_tile: usize) -> String {
    let mut out = String::new();
    let tokens = "<image>".repeat(tokens_per_tile);
    for row in 1..=rows {
        for col in 1..=cols {
            write!(
                out,
                "<fake_token_around_image><row_{row}_col_{col}>{tokens}"
            )
            .unwrap();
        }
        out.push('\n');
    }
    if rows * cols > 1 {
        write!(
            out,
            "\n<fake_token_around_image><global-img>{tokens}<fake_token_around_image>"
        )
        .unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tile_budget_and_prompt_share_the_same_grid() {
        let config = ImageProcessor {
            dense_max_patches: 54,
            dense_max_scale: 0.75,
            dense_max_aspect: 2.5,
            ..Default::default()
        };
        assert_eq!(config.tile_grid(512, 512), (1, 1));
        assert_eq!(config.tile_grid(4096, 4096), (7, 7));
        assert_eq!(config.tile_grid(16000, 400), (16, 1));
        let custom: ImageProcessor = serde_json::from_str(
            r#"{"max_tiles_per_side":2,"max_patches":4,"dense_max_patches":0}"#,
        )
        .unwrap();
        assert_eq!(custom.tile_grid(4096, 4096), (2, 2));
        let single = ImageProcessor {
            crop_to_patches: false,
            ..custom
        };
        assert_eq!(single.tile_grid(4096, 4096), (1, 1));
        assert!(image_prompt(1, 1, 1).ends_with("<image>\n"));
        let prompt = image_prompt(2, 1, 1);
        assert!(prompt.contains("<image>\n\n<fake_token_around_image><global-img>"));
        assert_eq!(prompt.matches("<image>").count(), 3);
        assert_eq!(image_prompt(2, 1, SEQ).matches("<image>").count(), 3 * SEQ);
    }
}
