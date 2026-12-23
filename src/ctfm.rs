//! The CT-FM feature extractor (Pai et al., arXiv:2501.09001): the encoder
//! of a SegResNet, a 3-D residual CNN pretrained on CT, inference only,
//! written against the checkpoint `project-lighter/ct_fm_feature_extractor`
//! and following MONAI's `SegResEncoder` (`networks/nets/segresnet_ds.py`).
//!
//! Five levels at strides 1, 2, 4, 8 and 16 with 32 to 512 channels. A
//! level is a row of residual blocks (norm, ReLU, 3 x 3 x 3 convolution,
//! twice, plus the input); between levels a 3 x 3 x 3 convolution of stride
//! 2 doubles the channels. No convolution has a bias. The batch norms run
//! on their stored statistics, so each is one scale and one shift per
//! channel, computed once at load.
//!
//! Input: one channel, HU from -1024 to 2048 mapped to 0..1 and clamped,
//! axes slice (towards the head), row (towards the back), column (towards
//! the patient's left).

use crate::volume::Window;
use crate::weights::Checkpoint;
use burn::tensor::activation::relu;
use burn::tensor::module::conv3d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor, TensorData};

/// Residual blocks per level.
const BLOCKS: [usize; 5] = [1, 2, 2, 4, 4];
/// Channels of the first level.
const FILTERS: usize = 32;
const EPS: f32 = 1e-5;

/// The HU range the model was trained on, as a window.
pub const WINDOW: Window = Window { center: 512.0, width: 3072.0 };
/// Channels of the three deepest levels, the ones [`Encoder::bricks`] reads.
pub const DEEP: [usize; 3] = [FILTERS * 4, FILTERS * 8, FILTERS * 16];
/// Width of one row of [`Encoder::bricks`].
pub const WIDE: usize = DEEP[0] + DEEP[1] + DEEP[2];

struct Norm {
    scale: Tensor<5>,
    shift: Tensor<5>,
}

struct Block {
    norms: [Norm; 2],
    convs: [Tensor<5>; 2],
}

struct Level {
    blocks: Vec<Block>,
    down: Option<Tensor<5>>,
}

pub struct Encoder {
    first: Tensor<5>,
    levels: Vec<Level>,
    device: Device,
}

fn kernel(checkpoint: &mut Checkpoint, name: &str, input: usize, output: usize, device: &Device) -> Result<Tensor<5>, String> {
    let values = checkpoint.read(name, &[output, input, 3, 3, 3])?;
    Ok(Tensor::from_data(TensorData::new(values, [output, input, 3, 3, 3]), device))
}

fn norm(checkpoint: &mut Checkpoint, name: &str, width: usize, device: &Device) -> Result<Norm, String> {
    let weight = checkpoint.read(&format!("{name}.weight"), &[width])?;
    let bias = checkpoint.read(&format!("{name}.bias"), &[width])?;
    let mean = checkpoint.read(&format!("{name}.running_mean"), &[width])?;
    let variance = checkpoint.read(&format!("{name}.running_var"), &[width])?;
    let scale: Vec<f32> = weight.iter().zip(&variance).map(|(w, v)| w / (v + EPS).sqrt()).collect();
    let shift: Vec<f32> = bias.iter().zip(&mean).zip(&scale).map(|((b, m), s)| b - m * s).collect();
    let shape = [1, width, 1, 1, 1];
    Ok(Norm {
        scale: Tensor::from_data(TensorData::new(scale, shape), device),
        shift: Tensor::from_data(TensorData::new(shift, shape), device),
    })
}

fn options(stride: usize) -> ConvOptions<3> {
    ConvOptions::new([stride; 3], [1; 3], [1; 3], 1)
}

impl Encoder {
    pub fn load(checkpoint: &mut Checkpoint, device: &Device) -> Result<Encoder, String> {
        let first = kernel(checkpoint, "conv_init.weight", 1, FILTERS, device)?;
        let mut levels = Vec::new();
        let mut width = FILTERS;
        for (index, count) in BLOCKS.iter().enumerate() {
            let mut blocks = Vec::new();
            for b in 0..*count {
                let at = format!("layers.{index}.blocks.{b}");
                blocks.push(Block {
                    norms: [norm(checkpoint, &format!("{at}.norm1"), width, device)?, norm(checkpoint, &format!("{at}.norm2"), width, device)?],
                    convs: [
                        kernel(checkpoint, &format!("{at}.conv1.weight"), width, width, device)?,
                        kernel(checkpoint, &format!("{at}.conv2.weight"), width, width, device)?,
                    ],
                });
            }
            let down = match index + 1 < BLOCKS.len() {
                true => Some(kernel(checkpoint, &format!("layers.{index}.downsample.weight"), width, width * 2, device)?),
                false => None,
            };
            levels.push(Level { blocks, down });
            width *= 2;
        }
        Ok(Encoder { first, levels, device: device.clone() })
    }

    /// The output of every level for one volume of `[depth, rows, cols]`
    /// values in 0..1, each as `[1, channels, depth, rows, cols]` at its
    /// own stride.
    pub fn forward(&self, values: &[f32], shape: [usize; 3]) -> Vec<Tensor<5>> {
        let [d, h, w] = shape;
        let input = Tensor::<5>::from_data(TensorData::new(values.to_vec(), [1, 1, d, h, w]), &self.device);
        let mut x = conv3d(input, self.first.clone(), None, options(1));
        let mut out = Vec::new();
        for level in &self.levels {
            for block in &level.blocks {
                let mut y = x.clone();
                for (norm, conv) in block.norms.iter().zip(&block.convs) {
                    y = conv3d(relu(y * norm.scale.clone() + norm.shift.clone()), conv.clone(), None, options(1));
                }
                x = x + y;
            }
            out.push(x.clone());
            if let Some(down) = &level.down {
                x = conv3d(x, down.clone(), None, options(2));
            }
        }
        out
    }

    /// One row of [`WIDE`] values per brick of `tubelet` slices and
    /// `1 / grid` of each image side, bricks in the order slice, row,
    /// column: the mean over the brick of the levels at strides 4, 8 and
    /// 16, one after the other. A level coarser than the brick along the
    /// slices gives the same values to the bricks it spans.
    pub fn bricks(&self, values: &[f32], shape: [usize; 3], tubelet: usize, grid: usize) -> Result<Vec<f32>, String> {
        let [d, h, w] = shape;
        if d % 16 != 0 || h % (16 * grid) != 0 || w % (16 * grid) != 0 || d % tubelet != 0 {
            return Err(format!("CT-FM bricks need {d} x {h} x {w} to divide by 16 and by the brick grid"));
        }
        let layers = d / tubelet;
        let levels = self.forward(values, shape);
        let mut out = vec![0f32; layers * grid * grid * WIDE];
        let mut column = 0;
        for (level, channels) in levels.into_iter().skip(2).zip(DEEP) {
            let [_, c, ld, lh, lw] = level.dims();
            debug_assert_eq!(c, channels);
            let pooled: Vec<f32> = level
                .reshape([c, ld, grid, lh / grid, grid, lw / grid])
                .mean_dim(5)
                .mean_dim(3)
                .reshape([c, ld * grid * grid])
                .into_data()
                .try_to_vec()
                .map_err(|e| format!("{e:?}"))?;
            for layer in 0..layers {
                let from = layer * ld / layers;
                for cell in 0..grid * grid {
                    let row = &mut out[((layer * grid * grid) + cell) * WIDE + column..][..channels];
                    for (k, value) in row.iter_mut().enumerate() {
                        *value = pooled[k * ld * grid * grid + from * grid * grid + cell];
                    }
                }
            }
            column += channels;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../fixtures/ct-fm.reference.txt");

    /// `((x*x + 3*y + 17*t*x + 5*t*y) mod 251) / 250` for slice t, row y,
    /// column x.
    fn volume(d: usize, h: usize, w: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(d * h * w);
        for t in 0..d {
            for y in 0..h {
                for x in 0..w {
                    out.push(((x * x + 3 * y + 17 * t * x + 5 * t * y) % 251) as f32 / 250.0);
                }
            }
        }
        out
    }

    /// Needs the checkpoint: `scripts/fetch-weights.sh ct-fm`, or
    /// `DICOM_JEPA_CTFM` naming it.
    #[test]
    #[ignore]
    fn ct_fm_matches_the_reference_implementation() {
        let path = std::env::var("DICOM_JEPA_CTFM").unwrap_or("tmp/weights/ct-fm-feature-extractor.safetensors".into());
        let device = Device::default();
        let encoder = Encoder::load(&mut Checkpoint::open(&path).unwrap(), &device).unwrap();
        let shape = [32, 64, 96];
        let levels = encoder.forward(&volume(32, 64, 96), shape);
        let mut seen = 0;
        for (index, level) in levels.into_iter().enumerate() {
            let [_, c, d, h, w] = level.dims();
            let values: Vec<f32> = level.into_data().try_to_vec().unwrap();
            let n = values.len() as f64;
            let mean = values.iter().map(|v| *v as f64).sum::<f64>() / n;
            let squares = values.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            let ours = [mean, (squares / n - mean * mean).sqrt(), squares.sqrt()];
            let mut worst = 0f64;
            for line in FIXTURE.lines() {
                let mut words = line.split_whitespace();
                match words.next() {
                    Some("shape") if words.next() == Some(&index.to_string()) => {
                        let theirs: Vec<usize> = words.map(|v| v.parse().unwrap()).collect();
                        assert_eq!(theirs, [c, d, h, w]);
                        seen += 1;
                    }
                    Some("all") if words.next() == Some(&index.to_string()) => {
                        for (ours, theirs) in ours.iter().zip(words) {
                            let theirs: f64 = theirs.parse().unwrap();
                            println!("level {index}: ours {ours:.6}, reference {theirs:.6}");
                            assert!((ours - theirs).abs() <= 1e-4 * theirs.abs().max(1.0), "{ours} against {theirs}");
                            seen += 1;
                        }
                    }
                    // "at L z y x": the first eight channels at one place.
                    Some("at") if words.next() == Some(&index.to_string()) => {
                        let place: Vec<usize> = words.by_ref().take(3).map(|v| v.parse().unwrap()).collect();
                        for (k, theirs) in words.enumerate() {
                            let theirs: f64 = theirs.parse().unwrap();
                            let ours = values[((k * d + place[0]) * h + place[1]) * w + place[2]] as f64;
                            worst = worst.max((ours - theirs).abs() / theirs.abs().max(1.0));
                            seen += 1;
                        }
                    }
                    _ => {}
                }
            }
            println!("level {index}: largest relative difference at the listed places {worst:.2e}");
            assert!(worst < 1e-3, "level {index}: {worst}");
        }
        assert_eq!(seen, 5 * (1 + 3 + 4 * 8), "the fixture is incomplete");
    }
}
