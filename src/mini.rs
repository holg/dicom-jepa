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
use burn::nn::conv::{Conv3d, Conv3dConfig};
use burn::nn::{GroupNorm, GroupNormConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig3d};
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
    /// Tokens from a stack of 3-D convolutions ([`Stem`]) instead of one
    /// linear map of each patch.
    pub conv_stem: bool,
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
        conv_stem: false,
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

/// Tokens from three 3-D convolutions over the whole tubelet, in place of
/// one linear map per patch: 4 x 4 in plane, then 3 x 3 x 3 halving every
/// axis, then 3 x 3 x 3 halving in plane, with group normalisation and
/// GELU after the first two. A token then also sees the voxels around its
/// patch, about one patch to each side.
///
/// That reach must not show the context encoder what is hidden. With
/// `visible` given, the hidden patches are set to zero in the input and
/// again after each of the first two stages, so nothing computed from a
/// hidden voxel reaches a visible token, the statistics of the group
/// normalisation included.
#[derive(Module, Debug)]
pub struct Stem {
    conv1: Conv3d,
    norm1: GroupNorm,
    conv2: Conv3d,
    norm2: GroupNorm,
    conv3: Conv3d,
    channels: usize,
    tubelet: usize,
    patch: usize,
    deep: usize,
    high: usize,
    wide: usize,
}

/// Channels after the first and second convolution of [`Stem`].
const STEM: [usize; 2] = [24, 64];

impl Stem {
    /// The strides multiply to 2 x 16 x 16: the only patch it is built for.
    pub fn fits(c: &MiniConfig) -> bool {
        c.tubelet == 2 && c.patch == 16
    }

    fn new(c: &MiniConfig, device: &Device) -> Stem {
        assert!(Stem::fits(c), "the convolutional stem needs tubelets of 2 slices and patches of 16 pixels");
        let (deep, high, wide) = c.grid();
        let conv = |from, to, kernel: [usize; 3], stride: [usize; 3], pad: usize| {
            Conv3dConfig::new([from, to], kernel)
                .with_stride(stride)
                .with_padding(PaddingConfig3d::Explicit(pad, pad, pad))
                .init(device)
        };
        Stem {
            conv1: conv(c.channels, STEM[0], [1, 4, 4], [1, 4, 4], 0),
            norm1: GroupNormConfig::new(8, STEM[0]).init(device),
            conv2: conv(STEM[0], STEM[1], [3, 3, 3], [2, 2, 2], 1),
            norm2: GroupNormConfig::new(8, STEM[1]).init(device),
            conv3: conv(STEM[1], c.width, [3, 3, 3], [1, 2, 2], 1),
            channels: c.channels,
            tubelet: c.tubelet,
            patch: c.patch,
            deep,
            high,
            wide,
        }
    }

    /// One where a token of `visible` lies, zero elsewhere, as `[1, 1,
    /// deep * scale.0, high * scale.1, wide * scale.2]`.
    fn shown(&self, visible: &[i64], scale: (usize, usize, usize), device: &Device) -> Tensor<5> {
        let (gd, gh, gw) = (self.deep, self.high, self.wide);
        let mut token = vec![0f32; gd * gh * gw];
        for id in visible {
            token[*id as usize] = 1.0;
        }
        let dims = [1, 1, gd * scale.0, gh * scale.1, gw * scale.2];
        let mut data = Vec::with_capacity(dims[2] * dims[3] * dims[4]);
        for d in 0..dims[2] {
            for h in 0..dims[3] {
                let row = (d / scale.0 * gh + h / scale.1) * gw;
                data.extend((0..dims[4]).map(|w| token[row + w / scale.2]));
            }
        }
        Tensor::from_data(TensorData::new(data, dims), device)
    }

    /// `[batch, tokens, patch_len]` to `[batch, tokens, width]`, every
    /// token; with `visible`, as if the other patches were not there.
    fn forward(&self, patches: Tensor<3>, visible: Option<&[i64]>) -> Tensor<3> {
        let [batch, tokens, _] = patches.dims();
        let (gd, gh, gw, t, p) = (self.deep, self.high, self.wide, self.tubelet, self.patch);
        let device = patches.device();
        // Patches back into the tubelet, `[batch, channels, frames, image, image]`.
        let mut x: Tensor<5> = patches
            .reshape([batch * gd, gh, gw, self.channels * t, p, p])
            .permute([0, 3, 1, 4, 2, 5])
            .reshape([batch, gd, self.channels, t, gh * p, gw * p])
            .permute([0, 2, 1, 3, 4, 5])
            .reshape([batch, self.channels, gd * t, gh * p, gw * p]);
        if let Some(visible) = visible {
            x = x * self.shown(visible, (t, p, p), &device);
        }
        let mut x = gelu(self.norm1.forward(self.conv1.forward(x)));
        if let Some(visible) = visible {
            x = x * self.shown(visible, (t, p / 4, p / 4), &device);
        }
        let mut x = gelu(self.norm2.forward(self.conv2.forward(x)));
        if let Some(visible) = visible {
            x = x * self.shown(visible, (t / 2, p / 8, p / 8), &device);
        }
        let x = self.conv3.forward(x);
        let [_, width, _, _, _] = x.dims();
        x.reshape([batch, width, tokens]).swap_dims(1, 2)
    }
}

/// Patches to embeddings. Positions are added by the caller, so the same
/// encoder runs on all tokens (target) or on a subset (context).
///
/// Exactly one of `embed` and `stem` is there. An absent one has no
/// parameters, so encoders saved before there was a stem read back as
/// they were written.
#[derive(Module, Debug)]
pub struct Encoder {
    embed: Option<Linear>,
    stem: Option<Stem>,
    blocks: Vec<Block>,
    norm: LayerNorm,
}

impl Encoder {
    pub fn new(c: &MiniConfig, device: &Device) -> Encoder {
        Encoder {
            embed: (!c.conv_stem).then(|| LinearConfig::new(c.patch_len(), c.width).init(device)),
            stem: c.conv_stem.then(|| Stem::new(c, device)),
            blocks: (0..c.depth).map(|_| Block::new(c.width, device)).collect(),
            norm: LayerNormConfig::new(c.width).init(device),
        }
    }

    /// `patches` is `[batch, tokens, patch_len]`, `positions` is
    /// `[1, tokens, width]`; `keep` selects tokens before the blocks, and
    /// nothing of the other tokens' patches reaches the result.
    pub fn forward(&self, patches: Tensor<3>, positions: Tensor<3>, keep: Option<&[i64]>, heads: usize) -> Tensor<3> {
        let embedded = match (&self.stem, &self.embed) {
            (Some(stem), _) => stem.forward(patches, keep),
            (None, Some(embed)) => embed.forward(patches),
            (None, None) => unreachable!("an encoder has a linear embedding or a stem"),
        };
        let mut x = embedded + positions;
        if let Some(keep) = keep {
            let keep = Tensor::<1, Int>::from_data(TensorData::new(keep.to_vec(), [keep.len()]), &x.device());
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

/// Air ends and tissue begins here, in HU, for [`tissue_plane`].
pub const TISSUE_HU: f32 = -950.0;

/// Where to read "above -950 HU" from windowed input: the first channel
/// whose window holds that value, and the value there. Without such a
/// window, the first channel and everything above its lower end.
pub fn tissue_plane(windows: &[crate::volume::Window]) -> (usize, f32) {
    windows
        .iter()
        .position(|w| w.center - w.width / 2.0 < TISSUE_HU && TISSUE_HU < w.center + w.width / 2.0)
        .map_or((0, 0.0), |k| (k, windows[k].normalize(TISSUE_HU)))
}

/// Per token of one tubelet (as [`patchify`] takes it, before any
/// normalisation), the share of its voxels above `threshold` in plane
/// `channel`; added to `out`, one value per token.
pub fn tissue_share(clip: &[f32], c: &MiniConfig, channel: usize, threshold: f32, out: &mut [f32]) {
    let (gd, gh, gw) = c.grid();
    let (p, s) = (c.patch, c.image);
    let voxels = (c.tubelet * p * p) as f32;
    for d in 0..gd {
        for kt in 0..c.tubelet {
            let frame = &clip[((d * c.tubelet + kt) * c.channels + channel) * s * s..][..s * s];
            for (y, row) in frame.chunks_exact(s).enumerate() {
                for (x, value) in row.iter().enumerate() {
                    if *value > threshold {
                        out[(d * gh + y / p) * gw + x / p] += 1.0 / voxels;
                    }
                }
            }
        }
    }
}

/// What a hidden block at a uniformly drawn place is worth beside one
/// full of tissue: every place keeps this much weight.
pub const TISSUE_FLOOR: f32 = 0.1;

/// Every place the hidden block can go, with its weight: [`TISSUE_FLOOR`]
/// plus the mean of `share` (one value per token) over the block.
pub fn corner_weights(c: &MiniConfig, share: &[f32]) -> Vec<((usize, usize, usize), f32)> {
    let (gd, gh, gw) = c.grid();
    let (md, mh, mw) = c.mask;
    let mut out = Vec::new();
    for d in 0..=gd - md {
        for h in 0..=gh - mh {
            for w in 0..=gw - mw {
                let (_, hidden) = block_mask(c, (d, h, w));
                let mean = hidden.iter().map(|id| share[*id as usize]).sum::<f32>() / hidden.len() as f32;
                out.push(((d, h, w), TISSUE_FLOOR + mean));
            }
        }
    }
    out
}

/// One place, drawn in proportion to its weight.
pub fn weighted_corner(weights: &[((usize, usize, usize), f32)], rng: &mut Rng) -> (usize, usize, usize) {
    const STEPS: usize = 1 << 30;
    let total: f64 = weights.iter().map(|w| w.1 as f64).sum();
    let mut at = rng.below(STEPS) as f64 / STEPS as f64 * total;
    for (corner, weight) in weights {
        at -= *weight as f64;
        if at < 0.0 {
            return *corner;
        }
    }
    weights[weights.len() - 1].0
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
        ("conv_stem", c.conv_stem.to_string()),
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
            // Absent in files written before there was a stem.
            conv_stem: ck.metadata.get("conv_stem").is_some_and(|v| v == "true"),
            ..MiniConfig::DEFAULT
        },
        stats,
        windows,
    };
    let c = &saved.config;
    if c.tubelet == 0 || c.patch == 0 || c.heads == 0 || c.frames % c.tubelet != 0 || c.image % c.patch != 0 || c.width % c.heads != 0 || c.depth > 64 {
        return Err(format!("{path}: impossible sizes in the metadata"));
    }
    if c.conv_stem && !Stem::fits(c) {
        return Err(format!("{path}: a convolutional stem with patches it is not built for"));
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

    /// Uniform in the open interval from 0 to 1.
    pub fn unit(&mut self) -> f32 {
        (self.below(1 << 24) as f32 + 0.5) / (1 << 24) as f32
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

#[cfg(test)]
mod stem_tests {
    use super::*;

    /// A grid of 2 x 2 x 2 tokens, with the patch the stem is built for.
    fn small(conv_stem: bool) -> MiniConfig {
        MiniConfig { channels: 3, frames: 4, image: 32, width: 24, depth: 1, mask: (1, 1, 1), conv_stem, ..MiniConfig::DEFAULT }
    }

    fn patches(c: &MiniConfig, clips: usize, device: &Device) -> Tensor<3> {
        let mut rng = Rng(7);
        let values: Vec<f32> = (0..clips * c.tokens() * c.patch_len()).map(|_| rng.below(2001) as f32 / 1000.0 - 1.0).collect();
        Tensor::from_data(TensorData::new(values, [clips, c.tokens(), c.patch_len()]), device)
    }

    fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().try_to_vec().unwrap()
    }

    #[test]
    fn the_stem_gives_the_shapes_of_the_linear_embedding_and_takes_gradients() {
        let device = crate::device().0.autodiff();
        let (linear, conv) = (small(false), small(true));
        let visible = [0i64, 3, 5];
        for c in [linear, conv] {
            let encoder = Encoder::new(&c, &device);
            assert_eq!(encoder.stem.is_some(), c.conv_stem);
            assert_eq!(encoder.embed.is_some(), !c.conv_stem);
            let input = patches(&c, 2, &device);
            let pos = positions(&c, c.width, &device);
            let all = encoder.forward(input.clone(), pos.clone(), None, c.heads);
            assert_eq!(all.dims(), [2, 8, 24]);
            let some = encoder.forward(input, pos, Some(&visible), c.heads);
            assert_eq!(some.dims(), [2, 3, 24]);
            let grads = some.powi_scalar(2).mean().backward();
            let first = match (&encoder.stem, &encoder.embed) {
                (Some(stem), _) => values(stem.conv1.weight.grad(&grads).expect("a gradient for the stem")),
                (_, Some(embed)) => values(embed.weight.grad(&grads).expect("a gradient for the embedding")),
                _ => unreachable!(),
            };
            assert!(first.iter().all(|g| g.is_finite()));
            assert!(first.iter().any(|g| *g != 0.0));
        }
    }

    #[test]
    fn the_stem_puts_patches_back_in_place() {
        // One channel, value = token id everywhere in the token's patch:
        // after the first convolution with weights 1/16 and no bias, each
        // 4 x 4 cell holds its token's id.
        let (device, _) = crate::device();
        let c = MiniConfig { channels: 1, ..small(true) };
        let stem = Stem::new(&c, &device);
        let data: Vec<f32> = (0..c.tokens()).flat_map(|id| vec![id as f32; c.patch_len()]).collect();
        let input = Tensor::<3>::from_data(TensorData::new(data, [1, c.tokens(), c.patch_len()]), &device);
        let (gd, gh, gw, t, p) = (stem.deep, stem.high, stem.wide, stem.tubelet, stem.patch);
        let clip: Tensor<5> = input
            .reshape([gd, gh, gw, t, p, p])
            .permute([0, 3, 1, 4, 2, 5])
            .reshape([1, gd, 1, t, gh * p, gw * p])
            .permute([0, 2, 1, 3, 4, 5])
            .reshape([1, 1, gd * t, gh * p, gw * p]);
        let got = values(clip);
        for (frame, plane) in got.chunks_exact(32 * 32).enumerate() {
            for (y, row) in plane.chunks_exact(32).enumerate() {
                for (x, value) in row.iter().enumerate() {
                    assert_eq!(*value, ((frame / 2 * 2 + y / 16) * 2 + x / 16) as f32);
                }
            }
        }
        // And the map of what is shown follows the same order.
        let shown = values(stem.shown(&[1, 6], (t, p, p), &device));
        assert_eq!(shown.len(), 4 * 32 * 32);
        assert_eq!(shown[16], 1.0, "token 1: first layer, top right");
        assert_eq!(shown[0], 0.0);
        assert_eq!(shown[2 * 32 * 32 + 16 * 32], 1.0, "token 6: second layer, bottom left");
        assert_eq!(shown.iter().sum::<f32>(), 2.0 * c.patch_len() as f32);
    }

    #[test]
    fn hidden_patches_do_not_reach_the_context_encoder() {
        let (device, _) = crate::device();
        let c = small(true);
        let encoder = Encoder::new(&c, &device).no_grad();
        let pos = positions(&c, c.width, &device);
        let visible = [0i64, 1, 2, 4, 7];
        let a = patches(&c, 1, &device);
        // Other values in the hidden patches 3, 5 and 6.
        let mut changed = values(a.clone());
        for token in [3usize, 5, 6] {
            for value in &mut changed[token * c.patch_len()..(token + 1) * c.patch_len()] {
                *value = 5.0 - *value;
            }
        }
        let b = Tensor::<3>::from_data(TensorData::new(changed, [1, c.tokens(), c.patch_len()]), &device);
        let seen_a = values(encoder.forward(a.clone(), pos.clone(), Some(&visible), c.heads));
        let seen_b = values(encoder.forward(b.clone(), pos.clone(), Some(&visible), c.heads));
        assert_eq!(seen_a, seen_b, "the context encoder saw a hidden patch");
        // Without the mask the stem does reach across patches.
        let all_a = values(encoder.forward(a, pos.clone(), None, c.heads));
        let all_b = values(encoder.forward(b, pos, None, c.heads));
        assert!(all_a[..c.width].iter().zip(&all_b[..c.width]).any(|(x, y)| (x - y).abs() > 1e-4));
    }

    #[test]
    fn a_stem_encoder_reads_back_and_the_target_follows_its_stem() {
        let device = crate::device().0;
        let c = small(true);
        let encoder = Encoder::new(&c, &device).no_grad();
        let saved = Saved {
            config: c,
            stats: vec![(0.1, 0.2); 3],
            windows: vec![crate::volume::Window::SOFT_TISSUE, crate::volume::Window::LUNG, crate::volume::Window::BONE],
        };
        let dir = std::env::temp_dir().join(format!("dicom-jepa-stem-{}", std::process::id()));
        let path = dir.join("e.safetensors").to_string_lossy().to_string();
        save_encoder(&encoder, &saved, &[], &path).unwrap();
        let (loaded, back) = load_encoder(&path, &device).unwrap();
        assert!(back.config.conv_stem);
        let input = patches(&c, 1, &device);
        let pos = positions(&c, c.width, &device);
        assert_eq!(
            values(encoder.forward(input.clone(), pos.clone(), None, c.heads)),
            values(loaded.forward(input.clone(), pos.clone(), None, c.heads))
        );
        // A linear encoder's file says so, and neither reads as the other.
        let linear = Encoder::new(&small(false), &device).no_grad();
        let linear_path = dir.join("l.safetensors").to_string_lossy().to_string();
        save_encoder(&linear, &Saved { config: small(false), ..saved.clone() }, &[], &linear_path).unwrap();
        let (linear_back, linear_saved) = load_encoder(&linear_path, &device).unwrap();
        assert!(!linear_saved.config.conv_stem);
        assert_eq!(
            values(linear.forward(input.clone(), pos.clone(), None, c.heads)),
            values(linear_back.forward(input.clone(), pos.clone(), None, c.heads))
        );
        std::fs::remove_dir_all(dir).unwrap();

        // The moving average covers the stem: 3 convolutions and 2 norms
        // with weight and bias, then one block and the last norm.
        let mut collect = Collect(Vec::new());
        encoder.visit(&mut collect);
        assert_eq!(collect.0.len(), 10 + 16 + 2);
        let target = Encoder::new(&c, &device).no_grad();
        let before = values(target.forward(input.clone(), pos.clone(), None, c.heads));
        let copied = ema_update(target, &encoder, 0.0);
        let after = values(copied.forward(input.clone(), pos.clone(), None, c.heads));
        let online = values(encoder.forward(input, pos, None, c.heads));
        assert!(before.iter().zip(&online).any(|(a, b)| (a - b).abs() > 1e-3));
        assert!(after.iter().zip(&online).all(|(a, b)| (a - b).abs() < 1e-4));
        let stem = |e: &Encoder| values(e.stem.as_ref().unwrap().conv2.weight.val());
        assert_eq!(stem(&copied), stem(&encoder));
    }
}

#[cfg(test)]
mod tissue_tests {
    use super::*;

    #[test]
    fn the_plane_and_value_for_tissue_come_from_the_windows() {
        use crate::volume::Window;
        // Soft tissue ends at -160 HU, the lung window holds -950.
        let (channel, above) = tissue_plane(&[Window::SOFT_TISSUE, Window::LUNG, Window::BONE]);
        assert_eq!(channel, 1);
        assert!((above - 400.0 / 1500.0).abs() < 1e-6);
        assert_eq!(tissue_plane(&[Window::SOFT_TISSUE]), (0, 0.0));
    }

    #[test]
    fn blocks_over_tissue_are_drawn_more_often_than_blocks_over_air() {
        // Two channels, 8 x 8 x 8 tokens; the second channel is read. The
        // left half of every slice is air (0), the right half tissue (1).
        let c = MiniConfig { channels: 2, mask: (2, 2, 2), ..MiniConfig::DEFAULT };
        let mut clip = vec![0f32; c.frames * c.frame_len()];
        for frame in 0..c.frames {
            let plane = &mut clip[(frame * 2 + 1) * c.image * c.image..][..c.image * c.image];
            for row in plane.chunks_exact_mut(c.image) {
                row[c.image / 2..].fill(1.0);
            }
        }
        let mut share = vec![0f32; c.tokens()];
        tissue_share(&clip, &c, 1, 0.5, &mut share);
        assert_eq!(share[3], 0.0);
        assert_eq!(share[4], 1.0);
        // The first channel is all air.
        let mut none = vec![0f32; c.tokens()];
        tissue_share(&clip, &c, 0, 0.5, &mut none);
        assert!(none.iter().all(|s| *s == 0.0));

        let weights = corner_weights(&c, &share);
        assert_eq!(weights.len(), 7 * 7 * 7);
        let weight = |w: usize| weights.iter().find(|(corner, _)| *corner == (0, 0, w)).unwrap().1;
        assert!((weight(0) - 0.1).abs() < 1e-6, "air only");
        assert!((weight(3) - 0.6).abs() < 1e-6, "half and half");
        assert!((weight(6) - 1.1).abs() < 1e-6, "tissue only");

        // Columns 0..=2 are air only, 4..=6 tissue only: 11 to 1.
        let mut rng = Rng(1 ^ 0x9E37_79B9_7F4A_7C15);
        let (mut air, mut tissue) = (0usize, 0usize);
        const DRAWS: usize = 20_000;
        for _ in 0..DRAWS {
            match weighted_corner(&weights, &mut rng).2 {
                0..=2 => air += 1,
                4..=6 => tissue += 1,
                _ => {}
            }
        }
        // Expected shares: 0.3 / 4.2 and 3.3 / 4.2 of the draws.
        assert!(air > DRAWS / 20 && air < DRAWS / 10, "{air} draws over air");
        assert!(tissue > DRAWS * 3 / 4 && tissue < DRAWS * 82 / 100, "{tissue} draws over tissue");
        // The same seed draws the same places.
        let (mut a, mut b) = (Rng(5), Rng(5));
        assert!((0..50).all(|_| weighted_corner(&weights, &mut a) == weighted_corner(&weights, &mut b)));
    }
}
