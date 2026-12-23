//! Suzuki–Abe border following on the nonzero pixels of a binary mask.
use image::GrayImage;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BorderType {
    Outer,
    Hole,
}

#[derive(Debug)]
pub(crate) struct Contour {
    pub points: Vec<[u32; 2]>,
    pub border_type: BorderType,
    pub parent: Option<usize>,
}

/// Return borders in scan order, keeping repeated points on thin strokes.
pub(crate) fn find_contours(mask: &GrayImage) -> Vec<Contour> {
    find_contours_limited(mask, usize::MAX)
}

/// Return up to `limit` borders in scan order, stopping once the cap is reached.
pub(crate) fn find_contours_limited(mask: &GrayImage, limit: usize) -> Vec<Contour> {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 || limit == 0 {
        return Vec::new();
    }
    let width = width as usize;
    let stride = width + 2;
    // The sentinel ring makes all eight neighbor reads valid even at image corners.
    let mut labels = vec![0i32; stride * (height as usize + 2)];
    for (y, row) in mask
        .as_raw()
        .chunks_exact(width)
        .take(height as usize)
        .enumerate()
    {
        let start = (y + 1) * stride + 1;
        for (dst, &src) in labels[start..start + width].iter_mut().zip(row) {
            *dst = i32::from(src != 0);
        }
    }
    let pitch = stride as isize;
    // Clockwise from west, with east at index 4.
    let steps = [
        -1,
        -pitch - 1,
        -pitch,
        1 - pitch,
        1,
        pitch + 1,
        pitch,
        pitch - 1,
    ];
    let mut contours: Vec<Contour> = Vec::new();
    'scan: for y in 0..height as usize {
        let mut enclosing = 1;
        for x in 0..width {
            let start = (y + 1) * stride + x + 1;
            let value = labels[start];
            if value == 0 {
                continue;
            }
            // Only transitions inside the source image start borders. OpenCV-style
            // callers explicitly pad their image when they want an exterior frame.
            let boundary = if value == 1 && x > 0 && labels[start - 1] == 0 {
                Some((BorderType::Outer, 0))
            } else if value > 0 && x + 1 < width && labels[start + 1] == 0 {
                if value > 1 {
                    enclosing = value as usize;
                }
                Some((BorderType::Hole, 4))
            } else {
                None
            };
            if let Some((border_type, back)) = boundary {
                let parent = enclosing.checked_sub(2).and_then(|i| {
                    let border = &contours[i];
                    if border.border_type == border_type {
                        border.parent
                    } else {
                        Some(i)
                    }
                });
                let id = (contours.len() + 2) as i32;
                let points = trace(&mut labels, stride, &steps, start, back, id);
                contours.push(Contour {
                    points,
                    border_type,
                    parent,
                });
                if contours.len() >= limit {
                    break 'scan;
                }
            }
            if labels[start] != 1 {
                enclosing = labels[start].unsigned_abs() as usize;
            }
        }
    }
    contours
}

fn trace(
    labels: &mut [i32],
    stride: usize,
    steps: &[isize; 8],
    start: usize,
    back: usize,
    id: i32,
) -> Vec<[u32; 2]> {
    let point = |p: usize| [(p % stride - 1) as u32, (p / stride - 1) as u32];
    let neighbor = |p: usize, d: usize| p.wrapping_add_signed(steps[d]);
    let first = (0..8)
        .map(|i| (back + i) % 8)
        .find(|&d| labels[neighbor(start, d)] != 0);
    let Some(mut incoming) = first else {
        labels[start] = -id;
        return vec![point(start)];
    };
    let first_neighbor = neighbor(start, incoming);
    let mut current = start;
    let mut points = Vec::new();
    loop {
        points.push(point(current));
        // Walk counterclockwise, starting just past the incoming edge.
        let mut east_background = false;
        let mut direction = (incoming + 7) % 8;
        while labels[neighbor(current, direction)] == 0 {
            east_background |= direction == 4;
            direction = (direction + 7) % 8;
        }
        let next = neighbor(current, direction);
        if east_background || current % stride == stride - 2 {
            labels[current] = -id;
        } else if labels[current] == 1 {
            labels[current] = id;
        }
        if current == first_neighbor && next == start {
            break;
        }
        current = next;
        incoming = (direction + 4) % 8;
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn mask(rows: &[&str]) -> GrayImage {
        GrayImage::from_fn(rows[0].len() as u32, rows.len() as u32, |x, y| {
            Luma([if rows[y as usize].as_bytes()[x as usize] == b'1' {
                255
            } else {
                0
            }])
        })
    }

    #[test]
    fn traces_in_scan_order_including_edges_and_thin_strokes() {
        use BorderType::{Hole, Outer};
        let check = |rows: &[&str], kind, points: &[[u32; 2]]| {
            let contours = find_contours(&mask(rows));
            assert_eq!(contours.len(), 1);
            assert_eq!(contours[0].border_type, kind);
            assert_eq!(contours[0].parent, None);
            assert_eq!(contours[0].points, points);
        };
        check(
            &["00000", "01110", "01110", "00000"],
            Outer,
            &[[1, 1], [1, 2], [2, 2], [3, 2], [3, 1], [2, 1]],
        );
        check(
            &["0000", "0100", "0110", "0000"],
            Outer,
            &[[1, 1], [1, 2], [2, 2]],
        );
        check(&["000", "010", "000"], Outer, &[[1, 1]]);
        check(
            &["00000", "01110", "00000"],
            Outer,
            &[[1, 1], [2, 1], [3, 1], [2, 1]],
        );
        check(
            &["1100", "1100", "0000"],
            Hole,
            &[[1, 0], [0, 0], [0, 1], [1, 1]],
        );
        assert!(find_contours(&mask(&["111", "111", "111"])).is_empty());
    }

    #[test]
    fn nested_borders_record_the_immediate_parent() {
        use BorderType::{Hole, Outer};
        let contours = find_contours(&mask(&[
            "000000000",
            "011111110",
            "010000010",
            "010111010",
            "010101010",
            "010111010",
            "010000010",
            "011111110",
            "000000000",
        ]));
        let borders: Vec<_> = contours
            .iter()
            .map(|c| (c.border_type, c.parent, c.points[0], c.points.len()))
            .collect();
        assert_eq!(
            borders,
            [
                (Outer, None, [1, 1], 24),
                (Hole, Some(0), [1, 2], 20),
                (Outer, Some(1), [3, 3], 8),
                (Hole, Some(2), [3, 4], 4)
            ]
        );
    }

    #[test]
    fn limited_contours_match_exact_prefix_of_full_scan() {
        let nested = mask(&[
            "000000000",
            "011111110",
            "010000010",
            "010111010",
            "010101010",
            "010111010",
            "010000010",
            "011111110",
            "000000000",
        ]);
        let checkerboard = GrayImage::from_fn(21, 21, |x, y| {
            Luma([
                if x > 0 && x < 20 && y > 0 && y < 20 && (x % 2 == 1) && (y % 2 == 1) {
                    255
                } else {
                    0
                },
            ])
        });
        let mixed_edge = mask(&["1100000", "1101110", "0001010", "0101110", "0000000"]);

        for img in [&nested, &checkerboard, &mixed_edge] {
            let full = find_contours(img);
            for limit in [0, 1, 2, 3, 5, full.len(), full.len() + 5] {
                let limited = find_contours_limited(img, limit);
                let expected_len = full.len().min(limit);
                assert_eq!(limited.len(), expected_len);
                for (a, b) in limited.iter().zip(&full[..expected_len]) {
                    assert_eq!(a.border_type, b.border_type);
                    assert_eq!(a.parent, b.parent);
                    assert_eq!(a.points, b.points);
                }
            }
        }
    }
}
