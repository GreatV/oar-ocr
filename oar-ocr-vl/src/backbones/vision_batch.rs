//! Keep image boundaries intact while sharing vision projections across crops.
use crate::Error;
use candle_core::{Device, Tensor};

// Measured on the 16 GiB M1 Pro. Windowed attention needs a smaller
// working set, while a Qwen3 page pair typically exceeds 2,048 patches.
pub(crate) const REGION_PATCH_BUDGET: usize = 2048;
pub(crate) const QWEN25_PATCH_BUDGET: usize = 512;
pub(crate) const QWEN3_PATCH_BUDGET: usize = 4096;

type Grid = (usize, usize, usize);

pub(crate) struct VisionChunk<'a> {
    pub(crate) grids: &'a [Grid],
    pub(crate) start: usize,
    pub(crate) len: usize,
    /// (Start, length) pairs relative to the beginning of this chunk.
    pub(crate) segments: Vec<(usize, usize)>,
}

/// Off Metal each chunk is exactly one image. An image larger than the Metal
/// budget also runs alone, so its attention still sees the complete image.
pub(crate) fn vision_chunks<'a>(
    grids: &'a [Grid],
    device: &Device,
    metal_budget: usize,
) -> Result<Vec<VisionChunk<'a>>, Error> {
    let budget = if device.is_metal() { metal_budget } else { 0 };
    let mut chunks = Vec::new();
    let mut first = 0;
    let mut start = 0usize;
    let mut len = 0usize;
    let mut segments = Vec::new();
    for (i, &(t, h, w)) in grids.iter().enumerate() {
        let patches = t
            .checked_mul(h)
            .and_then(|n| n.checked_mul(w))
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::invalid_input("invalid vision patch grid"))?;
        if len > 0 && patches > budget.saturating_sub(len) {
            chunks.push(VisionChunk {
                grids: &grids[first..i],
                start,
                len,
                segments: std::mem::take(&mut segments),
            });
            start = start
                .checked_add(len)
                .ok_or_else(|| Error::invalid_input("vision patch count overflow"))?;
            first = i;
            len = 0;
        }
        segments.push((len, patches));
        len += patches;
    }
    if len > 0 {
        chunks.push(VisionChunk {
            grids: &grids[first..],
            start,
            len,
            segments,
        });
    }
    Ok(chunks)
}

pub(crate) fn segmented_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    segments: &[(usize, usize)],
) -> candle_core::Result<Tensor> {
    let outputs = segments
        .iter()
        .map(|&(start, len)| {
            crate::runtime::attention::global_vision_attention(
                &q.narrow(2, start, len)?,
                &k.narrow(2, start, len)?,
                &v.narrow(2, start, len)?,
            )
        })
        .collect::<candle_core::Result<Vec<_>>>()?;
    Tensor::cat(&outputs, 2)
}

impl VisionChunk<'_> {
    pub(crate) fn positions(
        &self,
        merge: usize,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u32>), Error> {
        if let &[grid] = self.grids {
            return crate::runtime::tensor::merge_grouped_positions(grid, merge, name);
        }
        let mut heights = Vec::with_capacity(self.len);
        let mut widths = Vec::with_capacity(self.len);
        for &grid in self.grids {
            let (h, w) = crate::runtime::tensor::merge_grouped_positions(grid, merge, name)?;
            heights.extend(h);
            widths.extend(w);
        }
        Ok((heights, widths))
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[test]
fn chunks_preserve_boundaries_and_oversize_images() -> Result<(), Error> {
    let Ok(device) = Device::new_metal(0) else {
        return Ok(());
    };
    let n = REGION_PATCH_BUDGET;
    let grids = [
        (1, 1, 1),
        (1, 1, n - 1),
        (1, 1, 1),
        (1, 1, n + 1),
        (1, 1, 3),
    ];
    let chunks = vision_chunks(&grids, &device, n)?;
    assert_eq!(
        chunks.iter().map(|c| (c.start, c.len)).collect::<Vec<_>>(),
        [(0, n), (n, 1), (n + 1, n + 1), (2 * n + 2, 3)]
    );
    assert_eq!(chunks[0].segments, [(0, 1), (1, n - 1)]);
    assert_eq!(chunks[1].segments, [(0, 1)]);
    assert_eq!(vision_chunks(&grids, &Device::Cpu, n)?.len(), grids.len());
    assert!(vision_chunks(&[(2, usize::MAX, 2)], &device, n).is_err());
    Ok(())
}
