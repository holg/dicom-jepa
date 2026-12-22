//! The V-JEPA 2 video encoder (ViT with 3-D rotary position embeddings),
//! inference only, written against the Hugging Face checkpoint layout
//! (`facebook/vjepa2-vit*-fpc64-256`, `encoder.*` tensors) and following
//! `transformers/models/vjepa2/modeling_vjepa2.py`.
//!
//! The batch is always one clip, so every activation is a 2-D `[tokens,
//! width]` tensor. Patch embedding is a strided convolution whose stride
//! equals its kernel, which is a matrix product over flattened patches; the
//! patches are cut on the CPU.

use crate::weights::Checkpoint;
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub mlp_ratio: usize,
    pub patch: usize,
    pub tubelet: usize,
    pub image: usize,
    pub channels: usize,
    pub eps: f32,
}

impl Config {
    /// `facebook/vjepa2-vitl-fpc64-256`.
    pub const VIT_L_256: Config = Config {
        hidden: 1024,
        layers: 24,
        heads: 16,
        mlp_ratio: 4,
        patch: 16,
        tubelet: 2,
        image: 256,
        channels: 3,
        eps: 1e-6,
    };

    pub fn grid(&self) -> usize {
        self.image / self.patch
    }

    pub fn patch_len(&self) -> usize {
        self.channels * self.tubelet * self.patch * self.patch
    }

    pub fn tokens(&self, frames: usize) -> usize {
        frames / self.tubelet * self.grid() * self.grid()
    }
}

struct Linear {
    /// `[in, out]`: the checkpoint's `[out, in]` transposed once at load.
    weight: Tensor<2>,
    bias: Tensor<2>,
}

impl Linear {
    fn load(ck: &mut Checkpoint, name: &str, input: usize, output: usize, device: &Device) -> Result<Linear, String> {
        let w = ck.read(&format!("{name}.weight"), &[output, input])?;
        let mut t = vec![0f32; w.len()];
        for o in 0..output {
            for i in 0..input {
                t[i * output + o] = w[o * input + i];
            }
        }
        let b = ck.read(&format!("{name}.bias"), &[output])?;
        Ok(Linear {
            weight: Tensor::from_data(TensorData::new(t, [input, output]), device),
            bias: Tensor::from_data(TensorData::new(b, [1, output]), device),
        })
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.weight.clone()) + self.bias.clone()
    }
}

struct LayerNorm {
    gain: Tensor<2>,
    bias: Tensor<2>,
    eps: f32,
}

impl LayerNorm {
    fn load(ck: &mut Checkpoint, name: &str, width: usize, eps: f32, device: &Device) -> Result<LayerNorm, String> {
        let g = ck.read(&format!("{name}.weight"), &[width])?;
        let b = ck.read(&format!("{name}.bias"), &[width])?;
        Ok(LayerNorm {
            gain: Tensor::from_data(TensorData::new(g, [1, width]), device),
            bias: Tensor::from_data(TensorData::new(b, [1, width]), device),
            eps,
        })
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let centred = x.clone() - x.mean_dim(1);
        let variance = (centred.clone() * centred.clone()).mean_dim(1);
        centred / (variance + self.eps).sqrt() * self.gain.clone() + self.bias.clone()
    }
}

struct Layer {
    norm1: LayerNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl Layer {
    fn load(ck: &mut Checkpoint, p: &str, h: usize, mlp: usize, eps: f32, device: &Device) -> Result<Layer, String> {
        Ok(Layer {
            norm1: LayerNorm::load(ck, &format!("{p}.norm1"), h, eps, device)?,
            query: Linear::load(ck, &format!("{p}.attention.query"), h, h, device)?,
            key: Linear::load(ck, &format!("{p}.attention.key"), h, h, device)?,
            value: Linear::load(ck, &format!("{p}.attention.value"), h, h, device)?,
            proj: Linear::load(ck, &format!("{p}.attention.proj"), h, h, device)?,
            norm2: LayerNorm::load(ck, &format!("{p}.norm2"), h, eps, device)?,
            fc1: Linear::load(ck, &format!("{p}.mlp.fc1"), h, mlp, device)?,
            fc2: Linear::load(ck, &format!("{p}.mlp.fc2"), mlp, h, device)?,
        })
    }

    /// One transformer block on `[tokens, width]`.
    fn forward(&self, x: Tensor<2>, heads: usize, cos: &Tensor<3>, sin: &Tensor<3>, head_chunk: usize) -> Tensor<2> {
        let y = attention(self, self.norm1.forward(x.clone()), heads, cos, sin, head_chunk);
        let x = x + y;
        let y = self.norm2.forward(x.clone());
        x + self.fc2.forward(gelu(self.fc1.forward(y)))
    }
}

pub struct Encoder {
    pub config: Config,
    patch: Linear,
    layers: Vec<Layer>,
    norm: LayerNorm,
    device: Device,
}

impl Encoder {
    pub fn load(ck: &mut Checkpoint, config: Config, device: &Device) -> Result<Encoder, String> {
        let c = config;
        let h = c.hidden;
        // Conv3d weight [out, channels, tubelet, patch, patch]: flattening the
        // last four axes gives the row a flattened patch is multiplied with.
        let name = "encoder.embeddings.patch_embeddings.proj";
        let w = ck.read(&format!("{name}.weight"), &[h, c.channels, c.tubelet, c.patch, c.patch])?;
        let n = c.patch_len();
        let mut t = vec![0f32; w.len()];
        for o in 0..h {
            for i in 0..n {
                t[i * h + o] = w[o * n + i];
            }
        }
        let b = ck.read(&format!("{name}.bias"), &[h])?;
        let patch = Linear {
            weight: Tensor::from_data(TensorData::new(t, [n, h]), device),
            bias: Tensor::from_data(TensorData::new(b, [1, h]), device),
        };
        let mut layers = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            layers.push(Layer::load(ck, &format!("encoder.layer.{i}"), h, h * c.mlp_ratio, c.eps, device)?);
        }
        Ok(Encoder {
            config,
            patch,
            layers,
            norm: LayerNorm::load(ck, "encoder.layernorm", h, c.eps, device)?,
            device: device.clone(),
        })
    }

    /// Encode one clip. `clip` is `frames * image * image` values in `0..=1`,
    /// frame by frame, row-major; each is copied to the three colour channels
    /// and normalised with `mean` and `std`. A clip three times as long holds
    /// three planes per frame, one for each colour channel. Returns
    /// `[tokens, hidden]`.
    ///
    /// `head_chunk` bounds memory: attention weights are `heads * tokens^2`
    /// floats per layer, computed for this many heads at a time.
    pub fn forward(&self, clip: &[f32], frames: usize, mean: [f32; 3], std: [f32; 3], head_chunk: usize) -> Tensor<2> {
        let c = self.config;
        let tokens = c.tokens(frames);
        let patches = patchify(clip, frames, &c, mean, std);
        let x = self.patch.forward(Tensor::from_data(
            TensorData::new(patches, [tokens, c.patch_len()]),
            &self.device,
        ));
        let ids: Vec<usize> = (0..tokens).collect();
        self.layers(x, &ids, head_chunk)
    }

    /// The transformer blocks and the final norm on embedded patches; `ids`
    /// are the tokens' positions in the full clip (frame pair, row, column
    /// in one number), which is all the blocks know about position.
    fn layers(&self, mut x: Tensor<2>, ids: &[usize], head_chunk: usize) -> Tensor<2> {
        let c = self.config;
        let (cos, sin) = rotary_tables(ids, c.grid(), c.hidden / c.heads, &self.device);
        for layer in &self.layers {
            x = layer.forward(x, c.heads, &cos, &sin, head_chunk);
        }
        self.norm.forward(x)
    }
}

fn attention(layer: &Layer, x: Tensor<2>, heads: usize, cos: &Tensor<3>, sin: &Tensor<3>, head_chunk: usize) -> Tensor<2> {
    let [tokens, hidden] = x.dims();
    let head = hidden / heads;
    // [tokens, hidden] -> [heads, tokens, head]
    let split = |t: Tensor<2>| t.reshape([tokens, heads, head]).swap_dims(0, 1);
    let rotate = |t: Tensor<3>| -> Tensor<3> {
        // Pairs (a, b) -> (-b, a), then x * cos + pairs * sin.
        let pairs: Tensor<4> = t.clone().reshape([heads, tokens, head / 2, 2]);
        let a = pairs.clone().slice([0..heads, 0..tokens, 0..head / 2, 0..1]);
        let b = pairs.slice([0..heads, 0..tokens, 0..head / 2, 1..2]);
        let turned: Tensor<3> = Tensor::cat(vec![b.neg(), a], 3).reshape([heads, tokens, head]);
        t * cos.clone() + turned * sin.clone()
    };
    let q = rotate(split(layer.query.forward(x.clone())));
    let k = rotate(split(layer.key.forward(x.clone())));
    let v = split(layer.value.forward(x));
    let scale = (head as f32).powf(-0.5);
    let mut parts = Vec::new();
    let mut start = 0;
    while start < heads {
        let end = (start + head_chunk.max(1)).min(heads);
        let part = |t: &Tensor<3>| t.clone().slice([start..end, 0..tokens, 0..head]);
        let weights = softmax(part(&q).matmul(part(&k).swap_dims(1, 2)) * scale, 2);
        parts.push(weights.matmul(part(&v)));
        start = end;
    }
    let out: Tensor<3> = Tensor::cat(parts, 0);
    layer.proj.forward(out.swap_dims(0, 1).reshape([tokens, hidden]))
}

/// The V-JEPA 2 predictor: from the encoder's tokens at some positions of a
/// clip, the encoder's tokens at other positions. `predictor.*` tensors of
/// the same checkpoint; twelve blocks of width 384.
/// Checked against the reference; not yet used outside the tests.
#[allow(dead_code)]
pub struct Predictor {
    grid: usize,
    heads: usize,
    input: Linear,
    /// `[mask tokens, width]`.
    mask_tokens: Tensor<2>,
    layers: Vec<Layer>,
    norm: LayerNorm,
    output: Linear,
    device: Device,
}

#[allow(dead_code)]
impl Predictor {
    /// Width, blocks, heads and mask tokens of `vjepa2-vitl-fpc64-256`.
    const SIZES: (usize, usize, usize, usize) = (384, 12, 12, 10);

    pub fn load(ck: &mut Checkpoint, config: Config, device: &Device) -> Result<Predictor, String> {
        let (w, depth, heads, masks) = Self::SIZES;
        let tokens = ck.read("predictor.embeddings.mask_tokens", &[masks, 1, 1, w])?;
        let mut layers = Vec::with_capacity(depth);
        for i in 0..depth {
            layers.push(Layer::load(ck, &format!("predictor.layer.{i}"), w, w * 4, config.eps, device)?);
        }
        Ok(Predictor {
            grid: config.grid(),
            heads,
            input: Linear::load(ck, "predictor.embeddings.predictor_embeddings", config.hidden, w, device)?,
            mask_tokens: Tensor::from_data(TensorData::new(tokens, [masks, w]), device),
            layers,
            norm: LayerNorm::load(ck, "predictor.layernorm", w, config.eps, device)?,
            output: Linear::load(ck, "predictor.proj", w, config.hidden, device)?,
            device: device.clone(),
        })
    }

    /// Predict the encoder's tokens at `wanted` from its tokens `context`
    /// (`[given.len(), hidden]`) at `given`; both are positions in the full
    /// clip. `mask_token` chooses among the learned mask tokens. Returns
    /// `[wanted.len(), hidden]`.
    pub fn forward(&self, context: Tensor<2>, given: &[usize], wanted: &[usize], mask_token: usize, head_chunk: usize) -> Tensor<2> {
        let [masks, width] = self.mask_tokens.dims();
        let token = self.mask_tokens.clone().slice([mask_token % masks..mask_token % masks + 1, 0..width]);
        let x = Tensor::cat(vec![self.input.forward(context), token.expand([wanted.len(), width])], 0);
        // The blocks see the tokens in the order of their positions.
        let ids: Vec<usize> = given.iter().chain(wanted).copied().collect();
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by_key(|i| ids[*i]);
        let mut back = vec![0usize; ids.len()];
        for (place, from) in order.iter().enumerate() {
            back[*from] = place;
        }
        let index = |v: &[usize]| {
            Tensor::<1, Int>::from_data(TensorData::new(v.iter().map(|i| *i as i64).collect::<Vec<_>>(), [v.len()]), &self.device)
        };
        let sorted: Vec<usize> = order.iter().map(|i| ids[*i]).collect();
        let mut x = x.select(0, index(&order));
        let (cos, sin) = rotary_tables(&sorted, self.grid, width / self.heads, &self.device);
        for layer in &self.layers {
            x = layer.forward(x, self.heads, &cos, &sin, head_chunk);
        }
        let x = self.norm.forward(x).select(0, index(&back[given.len()..]));
        self.output.forward(x)
    }
}

/// Cut a clip into flattened tubelet patches, `[tokens, channels * tubelet *
/// patch * patch]`, token order frame-pair, then row, then column: the order
/// `Conv3d(...).flatten(2)` gives and the rotary positions assume.
pub fn patchify(clip: &[f32], frames: usize, c: &Config, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let (p, g, s) = (c.patch, c.grid(), c.image);
    let planes = clip.len() / (frames * s * s);
    assert!(clip.len() == frames * planes * s * s && (planes == 1 || planes == c.channels), "clip of the wrong length");
    let mut out = Vec::with_capacity(c.tokens(frames) * c.patch_len());
    for t in 0..frames / c.tubelet {
        for gy in 0..g {
            for gx in 0..g {
                for ch in 0..c.channels {
                    for kt in 0..c.tubelet {
                        let plane = (t * c.tubelet + kt) * planes + if planes == 1 { 0 } else { ch };
                        let frame = &clip[plane * s * s..];
                        for ky in 0..p {
                            let row = (gy * p + ky) * s + gx * p;
                            out.extend(frame[row..row + p].iter().map(|v| (v - mean[ch]) / std[ch]));
                        }
                    }
                }
            }
        }
    }
    out
}

/// Per-token, per-head-dimension cosine and sine factors, `[1, tokens,
/// head]`. A third of the head dimensions (rounded down to even) rotate with
/// the frame-pair index, a third with the row, a third with the column; the
/// remainder is left alone (cos 1, sin 0). Within each third the frequency
/// table is laid out twice end to end, as the reference does, rather than
/// repeated per pair.
fn rotary_tables(ids: &[usize], g: usize, head: usize, device: &Device) -> (Tensor<3>, Tensor<3>) {
    let axis = 2 * ((head / 3) / 2);
    let half = axis / 2;
    let tokens = ids.len();
    let mut cos = vec![1f32; tokens * head];
    let mut sin = vec![0f32; tokens * head];
    for (row, id) in ids.iter().enumerate() {
        let positions = [id / (g * g), id % (g * g) / g, id % g];
        for (a, pos) in positions.iter().enumerate() {
            for j in 0..axis {
                let omega = 1.0 / 10000f32.powf((j % half) as f32 / half as f32);
                let angle = *pos as f32 * omega;
                cos[row * head + a * axis + j] = angle.cos();
                sin[row * head + a * axis + j] = angle.sin();
            }
        }
    }
    (
        Tensor::from_data(TensorData::new(cos, [1, tokens, head]), device),
        Tensor::from_data(TensorData::new(sin, [1, tokens, head]), device),
    )
}

#[cfg(test)]
mod reference_tests {
    use super::*;

    fn checkpoint() -> Checkpoint {
        let path = std::env::var("DICOM_JEPA_VJEPA").unwrap_or("tmp/weights/vjepa2-vitl-fpc64-256.safetensors".into());
        Checkpoint::open(&path).unwrap()
    }

    /// The synthetic clip of the fixture.
    fn clip(frames: usize, size: usize) -> Vec<f32> {
        let mut clip = Vec::with_capacity(frames * size * size);
        for t in 0..frames {
            for y in 0..size {
                for x in 0..size {
                    clip.push(((x * x + 3 * y + 17 * t * x + 5 * t * y) % 251) as f32 / 250.0);
                }
            }
        }
        clip
    }

    /// Compare `values` (rows of `width`) with the fixture's lines: `all`
    /// holds mean, standard deviation and norm, `row` the first values of
    /// one row. Returns the largest difference over the row values.
    fn compare(values: &[f32], width: usize, all: &str, row: &str, expected: usize) -> f64 {
        let n = values.len() as f64;
        let mean = values.iter().map(|v| *v as f64).sum::<f64>() / n;
        let squares = values.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        let ours = [mean, (squares / n - mean * mean).sqrt(), squares.sqrt()];
        let (mut worst, mut seen) = (0f64, 0);
        for line in include_str!("../fixtures/vjepa2-vitl-fpc64-256.reference.txt").lines() {
            let mut words = line.split_whitespace();
            match words.next() {
                Some(word) if word == all => {
                    for (ours, theirs) in ours.iter().zip(words) {
                        let theirs: f64 = theirs.parse().unwrap();
                        println!("{all}: ours {ours:.6}, reference {theirs:.6}");
                        assert!((ours - theirs).abs() <= 1e-4 * theirs.abs().max(1.0), "{ours} against {theirs}");
                        seen += 1;
                    }
                }
                Some(word) if word == row => {
                    let at: usize = words.next().unwrap().parse().unwrap();
                    for (i, theirs) in words.enumerate() {
                        let theirs: f64 = theirs.parse().unwrap();
                        worst = worst.max((values[at * width + i] as f64 - theirs).abs());
                        seen += 1;
                    }
                }
                _ => {}
            }
        }
        println!("largest difference over the listed {row} values: {worst:.2e}");
        assert_eq!(seen, expected);
        worst
    }

    fn dump(values: &[f32], variable: &str) {
        if let Ok(path) = std::env::var(variable) {
            std::fs::write(path, values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }

    /// The port against the reference implementation, on the synthetic clip
    /// described in the fixture. Needs the 1.3 GB checkpoint, so it only
    /// runs on request: `cargo test --release -- --ignored reference`.
    #[test]
    #[ignore = "needs tmp/weights/vjepa2-vitl-fpc64-256.safetensors (scripts/fetch-weights.sh)"]
    fn encoder_matches_the_reference_implementation() {
        let (device, _) = crate::device();
        let config = Config::VIT_L_256;
        let encoder = Encoder::load(&mut checkpoint(), config, &device).unwrap();
        let out = encoder.forward(&clip(16, config.image), 16, crate::MEAN, crate::STD, 4);
        assert_eq!(out.dims(), [2048, config.hidden]);
        let values: Vec<f32> = out.into_data().try_to_vec().unwrap();
        dump(&values, "DICOM_JEPA_DUMP");
        assert!(compare(&values, config.hidden, "all", "token", 3 + 64) < TOLERANCE);
    }

    /// The predictor on the encoder's tokens, with the masks of the fixture.
    #[test]
    #[ignore = "needs tmp/weights/vjepa2-vitl-fpc64-256.safetensors (scripts/fetch-weights.sh)"]
    fn predictor_matches_the_reference_implementation() {
        let (device, _) = crate::device();
        let config = Config::VIT_L_256;
        let mut ck = checkpoint();
        let encoder = Encoder::load(&mut ck, config, &device).unwrap();
        let predictor = Predictor::load(&mut ck, config, &device).unwrap();
        let g = config.grid();
        let inside = |id: &usize| (2..6).contains(&(id / (g * g))) && (4..12).contains(&(id % (g * g) / g)) && (4..12).contains(&(id % g));
        let wanted: Vec<usize> = (0..2048).filter(inside).collect();
        let given: Vec<usize> = (0..2048).filter(|id| !inside(id) && id % 2 == 0).collect();
        assert_eq!((given.len(), wanted.len()), (896, 256));

        let tokens = encoder.forward(&clip(16, config.image), 16, crate::MEAN, crate::STD, 4);
        let index = Tensor::<1, Int>::from_data(TensorData::new(given.iter().map(|i| *i as i64).collect::<Vec<_>>(), [given.len()]), &device);
        let out = predictor.forward(tokens.select(0, index), &given, &wanted, 1, 4);
        assert_eq!(out.dims(), [256, config.hidden]);
        let values: Vec<f32> = out.into_data().try_to_vec().unwrap();
        dump(&values, "DICOM_JEPA_DUMP_PREDICTOR");
        assert!(compare(&values, config.hidden, "predicted", "prediction", 3 + 56) < TOLERANCE);
    }

    const TOLERANCE: f64 = 1e-3;

    #[test]
    fn three_planes_per_frame_become_the_colour_channels() {
        let c = Config::VIT_L_256;
        let (frames, s) = (2usize, c.image);
        // Plane k of every frame holds the value k.
        let clip: Vec<f32> = (0..frames * 3 * s * s).map(|i| ((i / (s * s)) % 3) as f32).collect();
        let out = patchify(&clip, frames, &c, [0.0; 3], [1.0; 3]);
        let per_channel = c.tubelet * c.patch * c.patch;
        assert_eq!(out.len(), c.tokens(frames) * c.patch_len());
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, ((i % c.patch_len()) / per_channel) as f32);
        }
        // One plane per frame is copied to all three.
        let grey = patchify(&vec![0.5; frames * s * s], frames, &c, [0.0; 3], [1.0; 3]);
        assert!(grey.iter().all(|v| *v == 0.5));
    }
}
