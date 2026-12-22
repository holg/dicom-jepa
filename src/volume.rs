//! A stack of slices as a block of values in modality units, and what a
//! model needs from it: a window to `0..=1`, fixed-depth tubelets, and
//! resampling to the encoder's input size.

use crate::study::{Stack, Study};
use std::ops::Range;

/// `depth` slices of `rows * cols` values (HU for CT), slice by slice in
/// position order, each row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Volume {
    pub cols: usize,
    pub rows: usize,
    pub depth: usize,
    pub data: Vec<f32>,
}

impl Volume {
    /// Decode every slice of a stack. Memory is four bytes per voxel.
    pub fn load(study: &Study, stack: &Stack) -> Result<Volume, String> {
        let (rows, cols) = (stack.series.rows, stack.series.cols);
        let mut data = Vec::with_capacity(rows * cols * stack.slices.len());
        for slice in &stack.slices {
            data.extend(study.decode(slice, rows, cols)?);
        }
        Ok(Volume {
            cols,
            rows,
            depth: stack.slices.len(),
            data,
        })
    }

    pub fn slice(&self, z: usize) -> &[f32] {
        let n = self.cols * self.rows;
        &self.data[z * n..(z + 1) * n]
    }

    /// Smallest and largest value.
    pub fn range(&self) -> (f32, f32) {
        self.data
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)))
    }

    /// Share of voxels at or below `value`.
    pub fn fraction_at_or_below(&self, value: f32) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().filter(|v| **v <= value).count() as f32 / self.data.len() as f32
    }

    /// The slices of `range`, windowed to `0..=1` and resampled to
    /// `size * size`: `range.len() * size * size` values.
    pub fn tubelet(&self, range: Range<usize>, window: Window, size: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(range.len() * size * size);
        for z in range {
            let resized = resize_bilinear(self.slice(z), self.cols, self.rows, size, size);
            out.extend(resized.into_iter().map(|v| window.normalize(v)));
        }
        out
    }
}

impl Volume {
    /// The slices of `range` resampled to `size * size` and windowed once
    /// per window: for each slice, one `size * size` plane per window, in
    /// the order of `windows`.
    pub fn tubelet_windows(&self, range: Range<usize>, windows: &[Window], size: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(range.len() * windows.len() * size * size);
        for z in range {
            let resized = resize_bilinear(self.slice(z), self.cols, self.rows, size, size);
            for window in windows {
                out.extend(resized.iter().map(|v| window.normalize(*v)));
            }
        }
        out
    }
}

/// A window in modality units: `center - width / 2 ..= center + width / 2`
/// maps linearly to `0..=1`, everything outside is clamped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub center: f32,
    pub width: f32,
}

impl Window {
    /// Abdomen and mediastinum: 40 / 400 HU.
    pub const SOFT_TISSUE: Window = Window { center: 40.0, width: 400.0 };
    /// Lung parenchyma: -600 / 1500 HU.
    pub const LUNG: Window = Window { center: -600.0, width: 1500.0 };
    /// Bone: 400 / 1800 HU.
    pub const BONE: Window = Window { center: 400.0, width: 1800.0 };

    /// `soft`, `lung`, `bone`, or `center,width`.
    pub fn parse(text: &str) -> Option<Window> {
        match text {
            "soft" => Some(Window::SOFT_TISSUE),
            "lung" => Some(Window::LUNG),
            "bone" => Some(Window::BONE),
            other => {
                let (c, w) = other.split_once(',')?;
                let (center, width) = (c.trim().parse().ok()?, w.trim().parse::<f32>().ok()?);
                (width > 0.0).then_some(Window { center, width })
            }
        }
    }

    pub fn normalize(self, value: f32) -> f32 {
        ((value - (self.center - self.width / 2.0)) / self.width).clamp(0.0, 1.0)
    }
}

/// Fixed-depth windows over `len` slices, `stride` apart. Whole windows
/// only; `len - last.end` slices are left over at the end.
pub fn tubelets(len: usize, depth: usize, stride: usize) -> Vec<Range<usize>> {
    if depth == 0 || stride == 0 || len < depth {
        return Vec::new();
    }
    (0..=len - depth)
        .step_by(stride)
        .map(|start| start..start + depth)
        .collect()
}

/// Bilinear resampling with pixel centres aligned. Halving a side is the
/// mean of each 2x2 block.
pub fn resize_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == 0 || sh == 0 || src.len() < sw * sh {
        return vec![0.0; dw * dh];
    }
    if (sw, sh) == (dw, dh) {
        return src[..sw * sh].to_vec();
    }
    let axis = |d: usize, s: usize, n: usize| -> (usize, usize, f32) {
        let pos = ((d as f32 + 0.5) * s as f32 / n as f32 - 0.5).clamp(0.0, (s - 1) as f32);
        let lo = pos.floor() as usize;
        (lo, (lo + 1).min(s - 1), pos - lo as f32)
    };
    let xs: Vec<_> = (0..dw).map(|x| axis(x, sw, dw)).collect();
    let mut out = Vec::with_capacity(dw * dh);
    for y in 0..dh {
        let (y0, y1, fy) = axis(y, sh, dh);
        for &(x0, x1, fx) in &xs {
            let top = src[y0 * sw + x0] * (1.0 - fx) + src[y0 * sw + x1] * fx;
            let bottom = src[y1 * sw + x0] * (1.0 - fx) + src[y1 * sw + x1] * fx;
            out.push(top * (1.0 - fy) + bottom * fy);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tubelets_are_whole_windows() {
        assert_eq!(tubelets(10, 4, 4), vec![0..4, 4..8]);
        assert_eq!(tubelets(10, 4, 2), vec![0..4, 2..6, 4..8, 6..10]);
        assert!(tubelets(3, 4, 4).is_empty());
        assert!(tubelets(8, 0, 1).is_empty());
    }

    #[test]
    fn window_maps_edges_to_zero_and_one() {
        let w = Window::SOFT_TISSUE;
        assert_eq!(w.normalize(-160.0), 0.0);
        assert_eq!(w.normalize(240.0), 1.0);
        assert_eq!(w.normalize(40.0), 0.5);
        assert_eq!(Window::parse("50,350"), Some(Window { center: 50.0, width: 350.0 }));
        assert_eq!(Window::parse("50,0"), None);
    }

    #[test]
    fn halving_averages_blocks() {
        let src = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 1.0, 1.0, 3.0, 3.0, 1.0, 1.0, 3.0, 3.0];
        assert_eq!(resize_bilinear(&src, 4, 4, 2, 2), vec![5.0, 9.0, 1.0, 3.0]);
    }
}
