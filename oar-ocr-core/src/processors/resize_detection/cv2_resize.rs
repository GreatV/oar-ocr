use image::RgbImage;
use rayon::prelude::*;

/// OpenCV's generic uint8 `INTER_CUBIC` path, without antialiasing.
/// Optimized OpenCV SIMD/IPP paths can round some pixels differently.
pub(super) fn cv2_cubic_resize(image: &RgbImage, width: u32, height: u32) -> Option<RgbImage> {
    if image.width() == 0 || image.height() == 0 || width == 0 || height == 0 {
        return None;
    }
    if image.dimensions() == (width, height) {
        return Some(image.clone());
    }
    let vertical = cv2_cubic_taps(image.height(), height);
    let stride = width as usize * 3;
    let rows = horizontal_pass(image, width, &vertical);
    let mut output = RgbImage::new(width, height);
    output
        .as_mut()
        .par_chunks_mut(stride)
        .zip(vertical.par_iter())
        .for_each(|(row, tap)| vertical_row(&rows, stride, tap, |index, value| row[index] = value));
    Some(output)
}

/// [`cv2_cubic_resize`] written straight into planar `out` (`3 * width *
/// height`): plane `c` holds `lut[c][pixel[src_channels[c]]]`, so resizing,
/// channel order and normalization take one pass with no intermediate image.
pub(super) fn cv2_cubic_resize_to_chw(
    image: &RgbImage,
    width: u32,
    height: u32,
    lut: &[[f32; 256]; 3],
    src_channels: [usize; 3],
    out: &mut [f32],
) -> bool {
    let plane = width as usize * height as usize;
    if image.width() == 0 || image.height() == 0 || plane == 0 || out.len() != 3 * plane {
        return false;
    }
    let (r, rest) = out.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let w = width as usize;
    let planes = r
        .par_chunks_mut(w)
        .zip(g.par_chunks_mut(w))
        .zip(b.par_chunks_mut(w))
        .enumerate();
    if image.dimensions() == (width, height) {
        let raw = image.as_raw();
        planes.for_each(|(y, ((r, g), b))| {
            let row = &raw[y * w * 3..(y + 1) * w * 3];
            for (x, pixel) in row.as_chunks::<3>().0.iter().enumerate() {
                r[x] = lut[0][pixel[src_channels[0]] as usize];
                g[x] = lut[1][pixel[src_channels[1]] as usize];
                b[x] = lut[2][pixel[src_channels[2]] as usize];
            }
        });
        return true;
    }
    let vertical = cv2_cubic_taps(image.height(), height);
    let stride = w * 3;
    let rows = horizontal_pass(image, width, &vertical);
    // Output plane receiving each interleaved source channel.
    let mut plane_of = [0usize; 3];
    for (c, &src) in src_channels.iter().enumerate() {
        plane_of[src] = c;
    }
    planes.for_each(|(y, ((r, g), b))| {
        let mut planes = [r, g, b];
        vertical_row(&rows, stride, &vertical[y], |index, value| {
            let (x, channel) = (index / 3, index % 3);
            let c = plane_of[channel];
            planes[c][x] = lut[c][value as usize];
        });
    });
    true
}

/// Horizontal taps of every source row a vertical tap reads, as `i32` sums
/// with 11 fractional bits. Rows no output row reads stay zero.
fn horizontal_pass(image: &RgbImage, width: u32, vertical: &[Cv2CubicTap]) -> Vec<i32> {
    let horizontal = cv2_cubic_taps(image.width(), width);
    let stride = width as usize * 3;
    let src_stride = image.width() as usize * 3;
    let raw = image.as_raw();
    let mut used = vec![false; image.height() as usize];
    for tap in vertical {
        for &sy in &tap.indices {
            used[sy] = true;
        }
    }
    let mut rows = vec![0i32; stride * image.height() as usize];
    rows.par_chunks_mut(stride)
        .zip(raw.par_chunks(src_stride))
        .zip(used.par_iter())
        .filter(|(_, used)| **used)
        .for_each(|((row, src), _)| {
            for (out, tap) in row.as_chunks_mut::<3>().0.iter_mut().zip(&horizontal) {
                let [i0, i1, i2, i3] = tap.indices.map(|sx| sx * 3);
                let [w0, w1, w2, w3] = tap.weights;
                for (channel, value) in out.iter_mut().enumerate() {
                    *value = src[i0 + channel] as i32 * w0
                        + src[i1 + channel] as i32 * w1
                        + src[i2 + channel] as i32 * w2
                        + src[i3 + channel] as i32 * w3;
                }
            }
        });
    rows
}

/// One output row of the vertical pass, rounded from 22 fractional bits.
#[inline]
fn vertical_row(rows: &[i32], stride: usize, tap: &Cv2CubicTap, mut store: impl FnMut(usize, u8)) {
    let row = |k: usize| &rows[tap.indices[k] * stride..(tap.indices[k] + 1) * stride];
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let [w0, w1, w2, w3] = tap.weights;
    for index in 0..stride {
        let sum = r0[index] * w0 + r1[index] * w1 + r2[index] * w2 + r3[index] * w3;
        store(index, ((sum + (1 << 21)) >> 22).clamp(0, 255) as u8);
    }
}

struct Cv2CubicTap {
    indices: [usize; 4],
    weights: [i32; 4],
}

fn cv2_cubic_taps(input: u32, output: u32) -> Vec<Cv2CubicTap> {
    // Adapted from OpenCV 4.13.0 imgproc/src/resize.cpp (Apache-2.0):
    // interpolateCubic, HResizeCubic and FixedPtCast. Coefficients are f32,
    // quantized to 11 bits with cvRound's ties-to-even; pixels round at 22 bits.
    let scale = 1. / (output as f64 / input as f64);
    (0..output)
        .map(|position| {
            let center = ((position as f64 + 0.5) * scale - 0.5) as f32;
            let base = center.floor() as i64;
            let x = center - base as f32;
            let a = -0.75f32;
            let c0 = ((a * (x + 1.) - 5. * a) * (x + 1.) + 8. * a) * (x + 1.) - 4. * a;
            let c1 = ((a + 2.) * x - (a + 3.)) * x * x + 1.;
            let c2 = ((a + 2.) * (1. - x) - (a + 3.)) * (1. - x) * (1. - x) + 1.;
            Cv2CubicTap {
                indices: std::array::from_fn(|k| {
                    (base + k as i64 - 1).clamp(0, input as i64 - 1) as usize
                }),
                weights: [c0, c1, c2, 1. - c0 - c1 - c2]
                    .map(|weight| (weight * 2048.).round_ties_even() as i32),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_opencv_generic_cubic_pixels() {
        // cv2 4.13.0 INTER_CUBIC, setUseOptimized(False): borders, clipping,
        // coefficient quantization and downsampling without an antialias pass.
        let sample = |width, height| {
            RgbImage::from_fn(width, height, |x, y| {
                image::Rgb(std::array::from_fn(|channel| {
                    let i = ((y * width + x) * 3) as usize + channel;
                    ((i * 37 + i / 11 * 19) % 256) as u8
                }))
            })
        };
        let up = cv2_cubic_resize(&sample(4, 3), 7, 5).unwrap();
        assert_eq!(
            up.as_raw(),
            &[
                0, 4, 68, 19, 74, 127, 103, 153, 191, 198, 68, 101, 223, 0, 21, 138, 61, 112, 67,
                130, 190, 83, 120, 27, 81, 128, 87, 90, 134, 164, 168, 109, 156, 202, 86, 123, 105,
                97, 141, 25, 108, 158, 221, 255, 14, 151, 188, 56, 65, 102, 124, 118, 153, 214,
                170, 208, 245, 84, 134, 171, 14, 72, 109, 208, 245, 153, 129, 165, 125, 33, 69, 99,
                67, 128, 177, 146, 193, 230, 162, 109, 145, 165, 38, 73, 168, 205, 255, 97, 134,
                187, 11, 48, 87, 36, 99, 134, 133, 154, 191, 229, 80, 117, 255, 18, 55,
            ]
        );
        let down = cv2_cubic_resize(&sample(12, 9), 3, 2).unwrap();
        assert_eq!(
            down.as_raw(),
            &[
                139, 142, 101, 91, 141, 177, 195, 55, 129, 115, 124, 161, 164, 90, 112, 117, 154,
                74,
            ]
        );

        // The fused planar path agrees with resize-then-normalize, including
        // a BGR channel swap and the identity-size copy.
        let lut: [[f32; 256]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|v| v as f32 * (c + 1) as f32));
        for (source, (width, height)) in [(sample(12, 9), (3, 2)), (sample(4, 3), (4, 3))] {
            let resized = cv2_cubic_resize(&source, width, height).unwrap();
            let mut planes = vec![0f32; 3 * (width * height) as usize];
            assert!(cv2_cubic_resize_to_chw(
                &source,
                width,
                height,
                &lut,
                [2, 1, 0],
                &mut planes
            ));
            let expected: Vec<f32> = (0..3)
                .flat_map(|c| resized.pixels().map(move |p| lut[c][p[2 - c] as usize]))
                .collect();
            assert_eq!(planes, expected);
        }
    }
}
