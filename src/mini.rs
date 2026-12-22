//! MiniJepa3D: a small joint-embedding predictive architecture over CT
//! tubelets, trainable on one study in minutes.
//!
//! It exists to prove the training loop, not to produce a useful encoder:
//! DICOM -> HU -> window -> tubelet -> 3-D patches -> context encoder,
//! predictor and an exponential-moving-average target encoder, with the
//! loss in latent space.
//!
//! One step:
//!
//! 1. cut a batch of tubelets into 3-D patches (tokens);
//! 2. hide one 3-D block of tokens, the same block for the whole batch;
//! 3. the context encoder sees only the visible tokens;
//! 4. the predictor gets the encoded context plus one mask token per hidden
//!    position and predicts the hidden tokens' embeddings;
//! 5. the target is what the target encoder makes of the *whole* tubelet at
//!    those positions, normalised per token, no gradient;
//! 6. L1 loss; AdamW on encoder and predictor; the target encoder moves a
//!    small step towards the context encoder.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData};

/// Sizes. Token grids are `frames / tubelet` deep and `image / patch` wide.
#[derive(Debug, Clone, Copy)]
pub struct MiniConfig {
    /// Input planes per slice: one per HU window.
    pub channels: usize,
    pub frames: usize,
    pub image: usize,
    pub tubelet: usize,
    pub patch: usize,
    pub width: usize,
    pub depth: usize,
    pub heads: usize,
    pub predictor_width: usize,
    pub predictor_depth: usize,
    /// The hidden block, in tokens: (deep, high, wide).
    pub mask: (usize, usize, usize),
}

impl MiniConfig {
    /// ViT-Tiny proportions on 16 x 128 x 128 tubelets: 512 tokens.
    pub const DEFAULT: MiniConfig = MiniConfig {
        channels: 1,
        frames: 16,
        image: 128,
        tubelet: 2,
        patch: 16,
        width: 192,
        depth: 6,
        heads: 3,
        predictor_width: 96,
        predictor_depth: 3,
        mask: (6, 6, 6),
    };

    /// Token grid as (deep, high, wide).
    pub fn grid(&self) -> (usize, usize, usize) {
        (self.frames / self.tubelet, self.image / self.patch, self.image / self.patch)
    }

    pub fn tokens(&self) -> usize {
        let (d, h, w) = self.grid();
        d * h * w
    }

    pub fn patch_len(&self) -> usize {
        self.channels * self.tubelet * self.patch * self.patch
    }

    /// Values per slice of prepared input: one plane per channel.
    pub fn frame_len(&self) -> usize {
        self.channels * self.image * self.image
    }
}

#[derive(Module, Debug)]
pub struct Block {
    norm1: LayerNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl Block {
    fn new(width: usize, device: &Device) -> Block {
        let linear = |i, o| LinearConfig::new(i, o).init(device);
        Block {
            norm1: LayerNormConfig::new(width).init(device),
            query: linear(width, width),
            key: linear(width, width),
            value: linear(width, width),
            proj: linear(width, width),
            norm2: LayerNormConfig::new(width).init(device),
            fc1: linear(width, width * 4),
            fc2: linear(width * 4, width),
        }
    }

    /// `[batch, tokens, width]` in and out.
    fn forward(&self, x: Tensor<3>, heads: usize) -> Tensor<3> {
        let [batch, tokens, width] = x.dims();
        let head = width / heads;
        let y = self.norm1.forward(x.clone());
        let split = |t: Tensor<3>| t.reshape([batch, tokens, heads, head]).swap_dims(1, 2);
        let q = split(self.query.forward(y.clone()));
        let k = split(self.key.forward(y.clone()));
        let v = split(self.value.forward(y));
        let weights = softmax(q.matmul(k.swap_dims(2, 3)) * (head as f32).powf(-0.5), 3);
        let y = weights.matmul(v).swap_dims(1, 2).reshape([batch, tokens, width]);
        let x = x + self.proj.forward(y);
        let y = self.fc2.forward(gelu(self.fc1.forward(self.norm2.forward(x.clone()))));
        x + y
    }
}

/// Patches to embeddings. Positions are added by the caller, so the same
/// encoder runs on all tokens (target) or on a subset (context).
#[derive(Module, Debug)]
pub struct Encoder {
    embed: Linear,
    blocks: Vec<Block>,
    norm: LayerNorm,
}

impl Encoder {
    pub fn new(c: &MiniConfig, device: &Device) -> Encoder {
        Encoder {
            embed: LinearConfig::new(c.patch_len(), c.width).init(device),
            blocks: (0..c.depth).map(|_| Block::new(c.width, device)).collect(),
            norm: LayerNormConfig::new(c.width).init(device),
        }
    }

    /// `patches` is `[batch, tokens, patch_len]`, `positions` is
    /// `[1, tokens, width]`; `keep` selects tokens before the blocks.
    pub fn forward(&self, patches: Tensor<3>, positions: Tensor<3>, keep: Option<Tensor<1, Int>>, heads: usize) -> Tensor<3> {
        let mut x = self.embed.forward(patches) + positions;
        if let Some(keep) = keep {
            x = x.select(1, keep);
        }
        for block in &self.blocks {
            x = block.forward(x, heads);
        }
        self.norm.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct Predictor {
    input: Linear,
    mask_token: Param<Tensor<3>>,
    blocks: Vec<Block>,
    norm: LayerNorm,
    output: Linear,
    /// For the loss on visible tokens: the predictor's own estimate of the
    /// target at the positions it was given. Absent unless asked for.
    context: Option<Linear>,
}

impl Predictor {
    pub fn new(c: &MiniConfig, device: &Device, context: bool) -> Predictor {
        Predictor {
            input: LinearConfig::new(c.width, c.predictor_width).init(device),
            mask_token: Param::from_tensor(Tensor::random(
                [1, 1, c.predictor_width],
                Distribution::Normal(0.0, 0.02),
                device,
            )),
            blocks: (0..c.predictor_depth)
                .map(|_| Block::new(c.predictor_width, device))
                .collect(),
            norm: LayerNormConfig::new(c.predictor_width).init(device),
            output: LinearConfig::new(c.predictor_width, c.width).init(device),
            context: context.then(|| LinearConfig::new(c.predictor_width, c.width).init(device)),
        }
    }

    /// `context` is the encoded visible tokens; `positions` is `[1, tokens,
    /// predictor_width]`. Returns predictions for the hidden tokens, `[batch,
    /// hidden, width]`, and with a context head its estimates for the visible
    /// tokens, `[batch, visible, width]`.
    pub fn forward(&self, context: Tensor<3>, positions: Tensor<3>, visible: Tensor<1, Int>, hidden: Tensor<1, Int>, heads: usize) -> (Tensor<3>, Option<Tensor<3>>) {
        let [batch, seen, _] = context.dims();
        let [_, _, width] = positions.dims();
        let [count] = hidden.dims();
        let context = self.input.forward(context) + positions.clone().select(1, visible);
        let queries = self.mask_token.val().expand([batch, count, width]) + positions.select(1, hidden);
        let mut x = Tensor::cat(vec![context, queries], 1);
        for block in &self.blocks {
            x = block.forward(x, heads);
        }
        let x = self.norm.forward(x);
        let given = self.context.as_ref().map(|head| head.forward(x.clone().slice([0..batch, 0..seen, 0..width])));
        (self.output.forward(x.slice([0..batch, seen..seen + count, 0..width])), given)
    }
}

/// What the optimizer trains. The target encoder lives outside it.
#[derive(Module, Debug)]
pub struct MiniJepa {
    pub encoder: Encoder,
    pub predictor: Predictor,
}

/// Fixed sine-cosine position embeddings over a 3-D token grid, `[1, tokens,
/// width]`: a third of the width per axis, rounded down to even, zero padded.
pub fn positions(c: &MiniConfig, width: usize, device: &Device) -> Tensor<3> {
    let (_, gh, gw) = c.grid();
    let axis = 2 * ((width / 3) / 2);
    let half = axis / 2;
    let mut data = vec![0f32; c.tokens() * width];
    for id in 0..c.tokens() {
        let at = [id / (gh * gw), id % (gh * gw) / gw, id % gw];
        for (a, pos) in at.iter().enumerate() {
            for j in 0..half {
                let angle = *pos as f32 / 10000f32.powf(j as f32 / half as f32);
                data[id * width + a * axis + j] = angle.sin();
                data[id * width + a * axis + half + j] = angle.cos();
            }
        }
    }
    Tensor::from_data(TensorData::new(data, [1, c.tokens(), width]), device)
}

/// The weight of each visible token in the loss on visible tokens, after
/// V-JEPA 2.1: one over the square root of its distance, in tokens, to the
/// nearest hidden token. A neighbour of the hidden block weighs 1.
pub fn context_weights(c: &MiniConfig, visible: &[i64], hidden: &[i64]) -> Vec<f32> {
    let (_, gh, gw) = c.grid();
    let at = |id: i64| {
        let id = id as usize;
        [(id / (gh * gw)) as f32, (id % (gh * gw) / gw) as f32, (id % gw) as f32]
    };
    let hidden: Vec<[f32; 3]> = hidden.iter().map(|h| at(*h)).collect();
    visible
        .iter()
        .map(|v| {
            let v = at(*v);
            let nearest = hidden.iter().map(|h| (0..3).map(|a| (v[a] - h[a]).powi(2)).sum::<f32>()).fold(f32::INFINITY, f32::min);
            1.0 / nearest.sqrt().sqrt()
        })
        .collect()
}

/// Token ids of one 3-D block at `corner`, and of everything else.
pub fn block_mask(c: &MiniConfig, corner: (usize, usize, usize)) -> (Vec<i64>, Vec<i64>) {
    let (gd, gh, gw) = c.grid();
    let (md, mh, mw) = c.mask;
    let (mut visible, mut hidden) = (Vec::new(), Vec::new());
    for d in 0..gd {
        for h in 0..gh {
            for w in 0..gw {
                let inside = (corner.0..corner.0 + md).contains(&d)
                    && (corner.1..corner.1 + mh).contains(&h)
                    && (corner.2..corner.2 + mw).contains(&w);
                let id = (d * gh * gw + h * gw + w) as i64;
                if inside { hidden.push(id) } else { visible.push(id) }
            }
        }
    }
    (visible, hidden)
}

/// Cut one tubelet (`frames * channels * image * image` values, frame by
/// frame, each frame one plane per channel) into flattened patches, token
/// order deep, high, wide; appended to `out`. `stats` holds one mean and
/// standard deviation per channel.
pub fn patchify(clip: &[f32], c: &MiniConfig, stats: &[(f32, f32)], out: &mut Vec<f32>) {
    let (gd, gh, gw) = c.grid();
    let (p, s) = (c.patch, c.image);
    for d in 0..gd {
        for h in 0..gh {
            for w in 0..gw {
                for channel in 0..c.channels {
                    let (mean, std) = stats[channel];
                    for kt in 0..c.tubelet {
                        let frame = &clip[((d * c.tubelet + kt) * c.channels + channel) * s * s..];
                        for ky in 0..p {
                            let row = (h * p + ky) * s + w * p;
                            out.extend(frame[row..row + p].iter().map(|v| (v - mean) / std));
                        }
                    }
                }
            }
        }
    }
}

/// Normalise each token to zero mean and unit variance over its width, so
/// the target cannot be matched by shrinking everything towards a constant.
pub fn normalise_tokens(x: Tensor<3>) -> Tensor<3> {
    let centred = x.clone() - x.mean_dim(2);
    let variance = (centred.clone() * centred.clone()).mean_dim(2);
    centred / (variance + 1e-6).sqrt()
}

/// The variance term of VICReg (Bardes et al., 2022) on encoder tokens:
/// over the rows of `h` (`[batch, tokens, width]`, every token a row), each
/// dimension should have a standard deviation of at least 1.
///
/// `mean over dimensions of max(0, 1 - sqrt(Var + 1e-4))`
///
/// It is zero once every dimension varies enough and says nothing about
/// whether the dimensions vary together: the covariance term of VICReg is
/// not included.
pub fn variance_penalty(h: Tensor<3>) -> Tensor<1> {
    let [batch, tokens, width] = h.dims();
    let rows = h.reshape([batch * tokens, width]);
    let centred = rows.clone() - rows.mean_dim(0);
    let std = (centred.powi_scalar(2).mean_dim(0) + 1e-4).sqrt();
    (std.neg() + 1.0).clamp_min(0.0).mean()
}

/// Every float parameter of a module, flattened, in visiting order.
struct Collect(Vec<Tensor<1>>);

impl ModuleVisitor for Collect {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let value = param.val().detach();
        let n = value.shape().num_elements();
        self.0.push(value.reshape([n]));
    }
}

/// `target = momentum * target + (1 - momentum) * online`, parameter by
/// parameter in visiting order.
struct Blend {
    online: std::vec::IntoIter<Tensor<1>>,
    momentum: f32,
}

impl ModuleMapper for Blend {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(online) = self.online.next() else {
            return param;
        };
        let momentum = self.momentum;
        param.map(|target| {
            let dims = target.dims();
            (target * momentum + online.reshape(dims) * (1.0 - momentum)).detach()
        })
    }
}

/// Move the target module a step towards the online one.
pub fn ema_update<M: Module>(target: M, online: &M, momentum: f32) -> M {
    let mut collect = Collect(Vec::new());
    online.visit(&mut collect);
    target.map(&mut Blend {
        online: collect.0.into_iter(),
        momentum,
    })
}

/// Every float parameter with its shape, in visiting order.
pub(crate) struct Dump(pub Vec<(Vec<usize>, Vec<f32>)>);

impl ModuleVisitor for Dump {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let value = param.val().detach();
        let shape = value.dims().to_vec();
        self.0.push((shape, value.into_data().try_to_vec().unwrap_or_default()));
    }
}

/// Replace every float parameter by the next stored one, in visiting order.
pub(crate) struct Fill {
    pub stored: std::vec::IntoIter<(Vec<usize>, Vec<f32>)>,
    pub problem: Option<String>,
}

impl ModuleMapper for Fill {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let dims = param.val().dims();
        match self.stored.next() {
            Some((shape, values)) if shape == dims && values.len() == dims.iter().product::<usize>() => {
                param.map(|old| Tensor::<D>::from_data(TensorData::new(values, dims), &old.device()))
            }
            Some((shape, _)) => {
                self.problem.get_or_insert(format!("a tensor of shape {shape:?} where the model has {dims:?}"));
                param
            }
            None => {
                self.problem.get_or_insert("fewer tensors than the model has parameters".into());
                param
            }
        }
    }
}

/// What a saved encoder needs to be used again: its sizes, the input
/// statistics and the window it was trained with.
#[derive(Debug, Clone)]
pub struct Saved {
    pub config: MiniConfig,
    /// Mean and standard deviation of the input, one pair per channel.
    pub stats: Vec<(f32, f32)>,
    /// One window per input channel.
    pub windows: Vec<crate::volume::Window>,
}

const FORMAT: &str = "dicom-jepa MiniJepa3D encoder 1";

/// Write an encoder as safetensors: tensors `encoder.000`, `encoder.001`...
/// in the module's visiting order, sizes and preprocessing in the metadata.
pub fn save_encoder(encoder: &Encoder, saved: &Saved, notes: &[(&str, String)], path: &str) -> Result<(), String> {
    let mut dump = Dump(Vec::new());
    encoder.visit(&mut dump);
    let tensors: Vec<_> = dump
        .0
        .into_iter()
        .enumerate()
        .map(|(i, (shape, values))| (format!("encoder.{i:03}"), shape, values))
        .collect();
    if tensors.iter().any(|(_, shape, values)| values.len() != shape.iter().product::<usize>()) {
        return Err("could not read the encoder's parameters back from the device".into());
    }
    let c = &saved.config;
    let mut metadata: std::collections::BTreeMap<String, String> = [
        ("format", FORMAT.to_string()),
        ("frames", c.frames.to_string()),
        ("image", c.image.to_string()),
        ("tubelet", c.tubelet.to_string()),
        ("patch", c.patch.to_string()),
        ("width", c.width.to_string()),
        ("depth", c.depth.to_string()),
        ("heads", c.heads.to_string()),
        ("input_mean", saved.stats.iter().map(|s| s.0.to_string()).collect::<Vec<_>>().join(" ")),
        ("input_std", saved.stats.iter().map(|s| s.1.to_string()).collect::<Vec<_>>().join(" ")),
        ("channels", c.channels.to_string()),
        (
            "windows",
            saved.windows.iter().map(|w| format!("{}/{}", w.center, w.width)).collect::<Vec<_>>().join(" "),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    for (key, value) in notes {
        metadata.insert(key.to_string(), value.clone());
    }
    crate::weights::write(path, &tensors, &metadata)
}

/// Read an encoder written by [`save_encoder`]; gradients are off.
pub fn load_encoder(path: &str, device: &Device) -> Result<(Encoder, Saved), String> {
    let mut ck = crate::weights::Checkpoint::open(path)?;
    if ck.metadata.get("format").map(String::as_str) != Some(FORMAT) {
        return Err(format!("{path}: not a MiniJepa3D encoder saved by dicom-jepa"));
    }
    let field = |key: &str| ck.metadata.get(key).ok_or_else(|| format!("{path}: no {key} in the metadata"));
    let size = |key: &str| field(key)?.parse::<usize>().map_err(|_| format!("{path}: bad {key}"));
    let real = |key: &str| field(key)?.parse::<f32>().map_err(|_| format!("{path}: bad {key}"));
    // Files written before there were channels have one window.
    let windows: Vec<crate::volume::Window> = match ck.metadata.get("windows") {
        Some(text) => text
            .split_whitespace()
            .map(|w| {
                let (center, width) = w.split_once('/')?;
                Some(crate::volume::Window { center: center.parse().ok()?, width: width.parse().ok()? })
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("{path}: bad windows"))?,
        None => vec![crate::volume::Window { center: real("window_center")?, width: real("window_width")? }],
    };
    if windows.is_empty() || windows.len() > 8 {
        return Err(format!("{path}: {} windows", windows.len()));
    }
    // One value per channel; a single value (files written before the
    // statistics were per channel) holds for every channel.
    let reals = |key: &str| -> Result<Vec<f32>, String> {
        let values = field(key)?
            .split_whitespace()
            .map(|v| v.parse::<f32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| format!("{path}: bad {key}"))?;
        match values.len() {
            1 => Ok(vec![values[0]; windows.len()]),
            n if n == windows.len() => Ok(values),
            n => Err(format!("{path}: {n} values of {key} for {} channels", windows.len())),
        }
    };
    let stats: Vec<(f32, f32)> = reals("input_mean")?.into_iter().zip(reals("input_std")?).collect();
    let saved = Saved {
        config: MiniConfig {
            channels: windows.len(),
            frames: size("frames")?,
            image: size("image")?,
            tubelet: size("tubelet")?,
            patch: size("patch")?,
            width: size("width")?,
            depth: size("depth")?,
            heads: size("heads")?,
            ..MiniConfig::DEFAULT
        },
        stats,
        windows,
    };
    let c = &saved.config;
    if c.tubelet == 0 || c.patch == 0 || c.heads == 0 || c.frames % c.tubelet != 0 || c.image % c.patch != 0 || c.width % c.heads != 0 || c.depth > 64 {
        return Err(format!("{path}: impossible sizes in the metadata"));
    }
    let names: Vec<(String, Vec<usize>)> = ck.entries.iter().map(|(n, e)| (n.clone(), e.shape.clone())).collect();
    let mut stored = Vec::with_capacity(names.len());
    for (name, shape) in names {
        stored.push((shape.clone(), ck.read(&name, &shape)?));
    }
    let mut fill = Fill { stored: stored.into_iter(), problem: None };
    let encoder = Encoder::new(c, device).no_grad().map(&mut fill);
    if fill.problem.is_none() && fill.stored.next().is_some() {
        fill.problem = Some("more tensors than the model has parameters".into());
    }
    match fill.problem {
        Some(problem) => Err(format!("{path}: {problem}")),
        None => Ok((encoder, saved)),
    }
}

/// A small deterministic generator, so a run is repeatable from its seed.
pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

#[cfg(test)]
mod channel_tests {
    use super::*;

    #[test]
    fn patches_hold_every_channel_and_a_saved_encoder_reads_back() {
        // Two frames of two 2 x 2 planes: channel 0 counts up from 0,
        // channel 1 from 100. One token, tubelet 2, patch 2.
        let c = MiniConfig { channels: 2, frames: 2, image: 2, tubelet: 2, patch: 2, width: 6, depth: 1, heads: 3, ..MiniConfig::DEFAULT };
        let clip: Vec<f32> = (0..2)
            .flat_map(|frame| (0..2).flat_map(move |channel| (0..4).map(move |i| (channel * 100 + frame * 10 + i) as f32)))
            .collect();
        let mut out = Vec::new();
        patchify(&clip, &c, &vec![(0.0, 1.0); c.channels], &mut out);
        // Channel 0 of both frames, then channel 1 of both frames.
        assert_eq!(
            out,
            [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 100.0, 101.0, 102.0, 103.0, 110.0, 111.0, 112.0, 113.0]
        );
        assert_eq!(out.len(), c.tokens() * c.patch_len());

        let (device, _) = crate::device();
        let encoder = Encoder::new(&c, &device);
        let saved = Saved {
            config: c,
            stats: vec![(0.25, 0.5), (0.75, 0.125)],
            windows: vec![crate::volume::Window::SOFT_TISSUE, crate::volume::Window::LUNG],
        };
        let dir = std::env::temp_dir().join(format!("dicom-jepa-mini-{}", std::process::id()));
        let path = dir.join("e.safetensors").to_string_lossy().to_string();
        save_encoder(&encoder, &saved, &[], &path).unwrap();
        let (loaded, back) = load_encoder(&path, &device).unwrap();
        assert_eq!(back.config.channels, 2);
        assert_eq!(back.windows, saved.windows);
        assert_eq!(back.stats, saved.stats);
        let input = Tensor::<3>::from_data(TensorData::new(out, [1, 1, 16]), &device);
        let pos = positions(&c, c.width, &device);
        let a: Vec<f32> = encoder.forward(input.clone(), pos.clone(), None, c.heads).into_data().try_to_vec().unwrap();
        let b: Vec<f32> = loaded.forward(input, pos, None, c.heads).into_data().try_to_vec().unwrap();
        assert_eq!(a, b);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod variance_tests {
    use super::*;

    fn value(t: Tensor<1>) -> f32 {
        t.into_data().try_to_vec::<f32>().unwrap()[0]
    }

    #[test]
    fn zero_when_every_dimension_varies_and_positive_when_rows_agree() {
        let (plain, _) = crate::device();
        let device = plain.autodiff();
        // Two dimensions, values -2 and 2 in both: standard deviation 2.
        let wide = Tensor::<3>::from_data(TensorData::new(vec![-2f32, 2.0, 2.0, -2.0, -2.0, -2.0, 2.0, 2.0], [2, 2, 2]), &device);
        assert_eq!(value(variance_penalty(wide)), 0.0);
        // All rows equal: standard deviation sqrt(1e-4), penalty 0.99.
        let flat = Tensor::<3>::from_data(TensorData::new(vec![3f32, -1.0, 3.0, -1.0, 3.0, -1.0, 3.0, -1.0], [2, 2, 2]), &device).require_grad();
        let penalty = variance_penalty(flat.clone());
        assert!((value(penalty.clone()) - 0.99).abs() < 1e-5);
        // Half the rows moved apart in one dimension: that one is repaired.
        let half = Tensor::<3>::from_data(TensorData::new(vec![4f32, -1.0, 2.0, -1.0, 4.0, -1.0, 2.0, -1.0], [2, 2, 2]), &device).require_grad();
        let penalty = variance_penalty(half.clone());
        assert!((value(penalty.clone()) - 0.495).abs() < 1e-4);
        let grads = penalty.backward();
        let g: Vec<f32> = half.grad(&grads).expect("a gradient").into_data().try_to_vec().unwrap();
        // The dimension that already varies enough gets none; the flat one
        // has no direction to move in at exactly equal rows.
        assert!(g.iter().all(|v| v.is_finite()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_partitions_the_grid() {
        let c = MiniConfig::DEFAULT;
        let (visible, hidden) = block_mask(&c, (1, 2, 0));
        assert_eq!(hidden.len(), 6 * 6 * 6);
        assert_eq!(visible.len() + hidden.len(), c.tokens());
        assert!(hidden.contains(&((1 * 64 + 2 * 8) as i64)));
        assert!(visible.contains(&0));
    }

    #[test]
    fn patches_follow_token_order() {
        let c = MiniConfig { frames: 2, image: 4, tubelet: 2, patch: 2, ..MiniConfig::DEFAULT };
        let clip: Vec<f32> = (0..32).map(|v| v as f32).collect();
        let mut out = Vec::new();
        patchify(&clip, &c, &vec![(0.0, 1.0); c.channels], &mut out);
        assert_eq!(out.len(), c.tokens() * c.patch_len());
        // Token 1 is the top-right 2x2 block of both frames.
        assert_eq!(&out[8..16], &[2.0, 3.0, 6.0, 7.0, 18.0, 19.0, 22.0, 23.0]);
    }
}

#[cfg(test)]
mod ema_tests {
    use super::*;

    fn sum(e: &Encoder) -> f32 {
        let mut c = Collect(Vec::new());
        e.visit(&mut c);
        c.0.iter()
            .map(|t| t.clone().abs().sum().into_data().try_to_vec::<f32>().unwrap()[0])
            .sum()
    }

    #[test]
    fn target_moves_towards_online() {
        let device = crate::device().0.autodiff();
        let c = MiniConfig { depth: 1, ..MiniConfig::DEFAULT };
        let online = Encoder::new(&c, &device);
        let target = Encoder::new(&c, &device).no_grad();
        let mut collect = Collect(Vec::new());
        online.visit(&mut collect);
        assert_eq!(collect.0.len(), 2 + 16 + 2, "embed, one block, norm");
        let before = sum(&target);
        let same = ema_update(target.clone(), &online, 1.0);
        assert!((sum(&same) - before).abs() < 1e-3);
        let moved = ema_update(target, &online, 0.0);
        assert!((sum(&moved) - sum(&online)).abs() < 1e-2, "momentum 0 copies the online encoder");
        assert!((sum(&moved) - before).abs() > 1e-3);
    }
    #[test]
    fn visible_tokens_weigh_less_the_farther_they_are_from_the_hidden_block() {
        let c = MiniConfig::DEFAULT;
        let (gd, gh, gw) = c.grid();
        assert_eq!((gd, gh, gw), (8, 8, 8));
        // Hidden: one token at (2, 3, 3). Visible: its neighbour along a
        // row, one four columns away, and one off along all three axes.
        let id = |d: usize, h: usize, w: usize| (d * gh * gw + h * gw + w) as i64;
        let weights = context_weights(&c, &[id(2, 3, 4), id(2, 3, 7), id(3, 4, 4)], &[id(2, 3, 3)]);
        assert!((weights[0] - 1.0).abs() < 1e-6);
        assert!((weights[1] - 0.5).abs() < 1e-6);
        assert!((weights[2] - 3f32.sqrt().sqrt().recip()).abs() < 1e-6);
        // With the usual block every visible token is within reach of it.
        let (visible, hidden) = block_mask(&c, (1, 1, 1));
        let all = context_weights(&c, &visible, &hidden);
        assert_eq!(all.len(), visible.len());
        assert!(all.iter().all(|w| *w > 0.5 && *w <= 1.0));
    }
}
