//! Augmentations for training clips of CT, applied to HU before the
//! windows: a square in-plane crop resized back, a small in-plane
//! rotation, a shift of all HU and noise per voxel. Every slice of a clip
//! gets the same crop and rotation. No flips: head and feet, left and
//! right are not interchangeable in a thorax.
//!
//! Only `train --augment` uses this; `align` and `probe` never do.

use crate::mini::Rng;
use crate::volume::Window;

/// Smallest side of the crop, as a share of the image side.
pub const SCALE_MIN: f32 = 0.85;
/// Largest rotation either way, in degrees.
pub const ROTATE_DEG: f32 = 10.0;
/// Largest shift of all HU of a clip either way.
pub const SHIFT_HU: f32 = 20.0;
/// Standard deviation of the noise per voxel, in HU.
pub const NOISE_HU: f32 = 10.0;
/// What the rotation brings in from outside the image.
pub const AIR_HU: f32 = -1024.0;

/// One clip's augmentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Augment {
    /// Side of the crop as a share of the image side.
    pub scale: f32,
    /// Where the crop starts, as a share of the room left: `0..=1` each.
    pub left: f32,
    pub top: f32,
    /// Rotation in degrees.
    pub degrees: f32,
    /// Added to every voxel, in HU.
    pub shift: f32,
    /// Standard deviation of the noise in HU, and the seed it is drawn from.
    pub noise: f32,
    pub noise_seed: u64,
}

impl Augment {
    /// Changes nothing.
    #[cfg(test)]
    pub const IDENTITY: Augment = Augment { scale: 1.0, left: 0.0, top: 0.0, degrees: 0.0, shift: 0.0, noise: 0.0, noise_seed: 1 };

    /// Six draws from `rng`: scale, the crop's two offsets, the angle, the
    /// shift and the seed of the noise.
    pub fn draw(rng: &mut Rng) -> Augment {
        Augment {
            scale: SCALE_MIN + (1.0 - SCALE_MIN) * rng.unit(),
            left: rng.unit(),
            top: rng.unit(),
            degrees: ROTATE_DEG * (2.0 * rng.unit() - 1.0),
            shift: SHIFT_HU * (2.0 * rng.unit() - 1.0),
            noise: NOISE_HU,
            noise_seed: rng.below(usize::MAX) as u64 | 1,
        }
    }
}

/// Where one output pixel reads the source slice: the four neighbours and
/// their weights, or nothing when the rotation brought it in from outside.
type Tap = Option<(usize, usize, usize, usize, f32, f32)>;

/// The reading place of every pixel of a `size * size` slice: the crop is
/// resized to the full slice, and the result turned about its centre.
fn taps(size: usize, a: &Augment) -> Vec<Tap> {
    let n = size as f32;
    let (sin, cos) = a.degrees.to_radians().sin_cos();
    let (left, top) = (a.left * (1.0 - a.scale) * n, a.top * (1.0 - a.scale) * n);
    let mut out = Vec::with_capacity(size * size);
    for y in 0..size {
        for x in 0..size {
            // The pixel's centre, turned back about the image centre: its
            // place in the cropped and resized slice.
            let (px, py) = (x as f32 + 0.5 - n / 2.0, y as f32 + 0.5 - n / 2.0);
            let (qx, qy) = (n / 2.0 + cos * px + sin * py, n / 2.0 - sin * px + cos * py);
            if qx < 0.0 || qy < 0.0 || qx > n || qy > n {
                out.push(None);
                continue;
            }
            // That place in the source slice, pixel centres at halves.
            let sx = (left + qx * a.scale - 0.5).clamp(0.0, n - 1.0);
            let sy = (top + qy * a.scale - 0.5).clamp(0.0, n - 1.0);
            let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
            out.push(Some((x0, (x0 + 1).min(size - 1), y0, (y0 + 1).min(size - 1), sx - x0 as f32, sy - y0 as f32)));
        }
    }
    out
}

/// `frames` slices of `size * size` HU, augmented: still HU, slice by slice.
pub fn augment_hu(hu: &[i16], frames: usize, size: usize, a: &Augment) -> Vec<f32> {
    let taps = taps(size, a);
    let mut rng = Rng(a.noise_seed.max(1));
    let mut out = Vec::with_capacity(frames * size * size);
    for slice in hu.chunks_exact(size * size).take(frames) {
        for tap in &taps {
            let value = match *tap {
                None => AIR_HU,
                Some((x0, x1, y0, y1, fx, fy)) => {
                    let at = |x: usize, y: usize| slice[y * size + x] as f32;
                    let upper = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                    let lower = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                    upper * (1.0 - fy) + lower * fy
                }
            };
            out.push(value + a.shift);
        }
    }
    if a.noise > 0.0 {
        // Box and Muller: two normal values from two uniform ones.
        for pair in out.chunks_mut(2) {
            let radius = (-2.0 * rng.unit().ln()).sqrt() * a.noise;
            let (sin, cos) = (std::f32::consts::TAU * rng.unit()).sin_cos();
            pair[0] += radius * cos;
            if let Some(second) = pair.get_mut(1) {
                *second += radius * sin;
            }
        }
    }
    out
}

/// HU windowed as `Volume::tubelet_windows` lays it out: for each slice,
/// one plane per window.
pub fn windowed(hu: &[f32], size: usize, windows: &[Window]) -> Vec<f32> {
    let mut out = Vec::with_capacity(hu.len() * windows.len());
    for slice in hu.chunks_exact(size * size) {
        for window in windows {
            out.extend(slice.iter().map(|v| window.normalize(*v)));
        }
    }
    out
}

/// One training clip from HU: augmented, then windowed.
pub fn clip(hu: &[i16], frames: usize, size: usize, windows: &[Window], a: &Augment) -> Vec<f32> {
    windowed(&augment_hu(hu, frames, size, a), size, windows)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAMES: usize = 16;
    const SIZE: usize = 32;

    /// A body of soft tissue in air, a bright bar off centre, and a value
    /// that grows by 5 HU per slice inside the body.
    fn phantom() -> Vec<i16> {
        let mut hu = Vec::new();
        for z in 0..FRAMES {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let inside = (6..26).contains(&x) && (8..24).contains(&y);
                    let bar = (9..12).contains(&x) && (10..20).contains(&y);
                    hu.push(if bar { 700 } else if inside { 20 + 5 * z as i16 + x as i16 } else { -1000 });
                }
            }
        }
        hu
    }

    #[test]
    fn identity_is_the_plain_windowing_bit_for_bit() {
        let hu = phantom();
        let windows = [Window::SOFT_TISSUE, Window::LUNG, Window::BONE];
        let plain: Vec<f32> = hu
            .chunks_exact(SIZE * SIZE)
            .flat_map(|slice| windows.iter().flat_map(move |w| slice.iter().map(move |v| w.normalize(*v as f32))))
            .collect();
        let made = clip(&hu, FRAMES, SIZE, &windows, &Augment::IDENTITY);
        assert_eq!(made.len(), FRAMES * 3 * SIZE * SIZE);
        assert!(made.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn draws_stay_in_range_and_repeat_with_the_seed() {
        let mut rng = Rng(7);
        let mut seen = Vec::new();
        for _ in 0..2000 {
            let a = Augment::draw(&mut rng);
            assert!((SCALE_MIN..=1.0).contains(&a.scale));
            assert!((0.0..=1.0).contains(&a.left) && (0.0..=1.0).contains(&a.top));
            assert!(a.degrees.abs() <= ROTATE_DEG && a.shift.abs() <= SHIFT_HU);
            assert_eq!(a.noise, NOISE_HU);
            seen.push(a);
        }
        // The whole range is used, both ways.
        let range = |f: fn(&Augment) -> f32| seen.iter().map(f).fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let (lo, hi) = range(|a| a.scale);
        assert!(lo < 0.86 && hi > 0.99);
        let (lo, hi) = range(|a| a.degrees);
        assert!(lo < -9.0 && hi > 9.0);
        let (lo, hi) = range(|a| a.shift);
        assert!(lo < -18.0 && hi > 18.0);

        // The same seed gives the same augmentations and the same clips;
        // the next step of the same seed, and another seed, give others.
        let hu = phantom();
        let windows = [Window::SOFT_TISSUE, Window::LUNG];
        let make = |seed: u64, skip: usize| {
            let mut rng = Rng(seed);
            let mut a = Augment::draw(&mut rng);
            for _ in 0..skip {
                a = Augment::draw(&mut rng);
            }
            (a, clip(&hu, FRAMES, SIZE, &windows, &a))
        };
        assert_eq!(make(11, 0), make(11, 0));
        assert_ne!(make(11, 0).1, make(11, 1).1);
        assert_ne!(make(11, 0).1, make(12, 0).1);
    }

    #[test]
    fn values_stay_plausible_and_slices_stay_aligned() {
        let hu = phantom();
        let mut rng = Rng(3);
        for _ in 0..50 {
            let a = Augment::draw(&mut rng);
            let out = augment_hu(&hu, FRAMES, SIZE, &a);
            assert_eq!(out.len(), hu.len());
            assert!(out.iter().all(|v| v.is_finite()));
            // Shift 20 and noise of 10 (eight standard deviations at most
            // from this generator) around values from -1024 to 700.
            assert!(out.iter().all(|v| (-1024.0 - 110.0..=700.0 + 110.0).contains(v)));

            // Without noise and shift: every slice has the same geometry.
            let still = Augment { noise: 0.0, shift: 0.0, ..a };
            let out = augment_hu(&hu, FRAMES, SIZE, &still);
            let first = &out[..SIZE * SIZE];
            for (z, slice) in out.chunks_exact(SIZE * SIZE).enumerate() {
                for (v, v0) in slice.iter().zip(first) {
                    // Air and the bar are the same in every slice; inside
                    // the body a slice is 5 HU per slice above the first,
                    // less where it is mixed with air or bar at an edge.
                    let d = v - v0;
                    assert!((-0.01..=5.0 * z as f32 + 0.01).contains(&d), "slice {z}: {v} against {v0}");
                }
            }
            // A corner that the rotation brought in is air (from 3 degrees on
            // one corner pixel of a 32-pixel slice has left the picture).
            let corner = out[0].min(out[SIZE - 1]);
            if a.degrees.abs() > 3.0 {
                assert_eq!(corner, AIR_HU);
            }
            assert!((AIR_HU..=-1000.0).contains(&corner));
        }
    }

    #[test]
    fn crop_enlarges_and_rotation_turns_about_the_centre() {
        let hu = phantom();
        let body = |out: &[f32]| out[..SIZE * SIZE].iter().filter(|v| **v > -500.0).count();
        let plain = body(&augment_hu(&hu, FRAMES, SIZE, &Augment::IDENTITY));
        // A centred crop of 85 % shows the body larger by 1 / 0.85^2.
        let cropped = body(&augment_hu(&hu, FRAMES, SIZE, &Augment { scale: 0.85, left: 0.5, top: 0.5, ..Augment::IDENTITY }));
        let ratio = cropped as f32 / plain as f32;
        assert!((ratio - 1.0 / (0.85 * 0.85)).abs() < 0.12, "{ratio}");
        // A rotation keeps the body's area and the centre pixel's value.
        let turned = augment_hu(&hu, FRAMES, SIZE, &Augment { degrees: 10.0, ..Augment::IDENTITY });
        assert!((body(&turned) as f32 / plain as f32 - 1.0).abs() < 0.05);
        // The bar, left of centre, moves: the two differ there.
        let plain_slice = augment_hu(&hu, FRAMES, SIZE, &Augment::IDENTITY);
        assert!(turned.iter().zip(&plain_slice).any(|(a, b)| (a - b).abs() > 300.0));
        // Opposite angles are mirror turns, not the same picture.
        let back = augment_hu(&hu, FRAMES, SIZE, &Augment { degrees: -10.0, ..Augment::IDENTITY });
        assert_ne!(turned, back);
    }

    #[test]
    fn noise_and_shift_have_the_stated_size() {
        let hu = vec![0i16; FRAMES * SIZE * SIZE];
        let a = Augment { shift: 12.0, noise: NOISE_HU, noise_seed: 99, ..Augment::IDENTITY };
        let out = augment_hu(&hu, FRAMES, SIZE, &a);
        let n = out.len() as f64;
        let mean = out.iter().map(|v| *v as f64).sum::<f64>() / n;
        let sd = (out.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
        assert!((mean - 12.0).abs() < 0.3, "{mean}");
        assert!((sd - 10.0).abs() < 0.3, "{sd}");
        // Not the same noise in every slice.
        assert_ne!(out[..SIZE * SIZE], out[SIZE * SIZE..2 * SIZE * SIZE]);
    }
}
