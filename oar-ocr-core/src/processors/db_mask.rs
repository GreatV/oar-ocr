use image::GrayImage;

/// Dilate a binary mask by one pixel in the Chebyshev metric.
pub(super) fn dilate_mask_img(mask: &GrayImage) -> GrayImage {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 {
        return GrayImage::new(width, height);
    }
    let w = width as usize;
    let mut horizontal = GrayImage::new(width, height);
    for (src, row) in mask
        .as_raw()
        .chunks_exact(w)
        .zip(horizontal.chunks_exact_mut(w))
    {
        for (x, p) in row.iter_mut().enumerate() {
            *p = src[x.saturating_sub(1)]
                .max(src[x])
                .max(src[(x + 1).min(w - 1)]);
        }
    }
    let mut out = GrayImage::new(width, height);
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let above = y.saturating_sub(1) * w;
        let below = (y + 1).min(height as usize - 1) * w;
        for (x, p) in row.iter_mut().enumerate() {
            *p = horizontal.as_raw()[above + x]
                .max(horizontal.as_raw()[y * w + x])
                .max(horizontal.as_raw()[below + x]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn dilation_clips_at_edges_and_preserves_empty_masks() {
        let mut mask = GrayImage::new(6, 5);
        assert_eq!(dilate_mask_img(&mask), mask);
        mask.put_pixel(0, 0, Luma([255]));
        mask.put_pixel(4, 3, Luma([255]));
        let expected = GrayImage::from_fn(6, 5, |x, y| {
            Luma([if (x < 2 && y < 2) || (x >= 3 && y >= 2) {
                255
            } else {
                0
            }])
        });
        assert_eq!(dilate_mask_img(&mask), expected);
        for (w, h) in [(0, 3), (3, 0), (0, 0)] {
            assert_eq!(dilate_mask_img(&GrayImage::new(w, h)).dimensions(), (w, h));
        }
    }
}
