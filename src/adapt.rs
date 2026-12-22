//! Adapting V-JEPA 2 to CT: the pretrained encoder and predictor stay
//! frozen, low-rank adapters (LoRA) on the query and value projections are
//! trained with the JEPA task on CT clips.
//!
//! One step, per clip: the target encoder (pretrained weights plus a moving
//! average of the adapters) reads the whole clip; the context encoder
//! (pretrained weights plus the adapters being trained) reads the tokens
//! outside a masked block; the predictor (with adapters of its own)
//! predicts the target's tokens inside the block. The loss is the mean
//! absolute difference to the targets, each normalised over its width, as
//! in V-JEPA 2. The adapters start at zero, so the first step sees exactly
//! the pretrained model.
//!
//! Only the adapters of the target encoder are saved. `align` and `probe`
//! fold them into the weights with `--vjepa-lora`.

use crate::mini::{ema_update, Dump, MiniConfig, Rng};
use crate::model::{Config, Encoder, Lora, Predictor};
use crate::train::{corpus_patients, load_hu, patient_folders, split};
use crate::volume::Window;
use crate::{device, weights, Options, MEAN, STD};
use burn::module::{Module, Param};
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams};
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData};
use std::time::Instant;

const FORMAT: &str = "dicom-jepa V-JEPA 2 LoRA 1";
const BASE: &str = "facebook/vjepa2-vitl-fpc64-256";
/// Slices per clip.
const FRAMES: usize = 16;
/// The masked block, in tokens: frame pairs, rows, columns of 8 x 16 x 16.
/// The same share of the clip (42 %) as MiniJepa3D hides.
const MASK: (usize, usize, usize) = (6, 12, 12);
/// The adapters' output is scaled by `ALPHA / rank`.
const ALPHA: f32 = 16.0;

/// Adapters for some blocks: per block, `A` and `B` for the query
/// projection, then `A` and `B` for the value projection.
#[derive(Module, Debug)]
pub struct Adapters {
    tensors: Vec<Param<Tensor<2>>>,
}

impl Adapters {
    /// `A` random, `B` zero: the adapted block starts equal to the block.
    fn new(blocks: usize, width: usize, rank: usize, device: &Device) -> Adapters {
        let mut tensors = Vec::with_capacity(4 * blocks);
        for _ in 0..2 * blocks {
            let spread = Distribution::Normal(0.0, 1.0 / (width as f64).sqrt());
            tensors.push(Param::from_tensor(Tensor::random([width, rank], spread, device)));
            tensors.push(Param::from_tensor(Tensor::zeros([rank, width], device)));
        }
        Adapters { tensors }
    }

    fn lora(&self, scale: f32) -> Vec<Lora> {
        self.tensors
            .chunks_exact(4)
            .map(|t| Lora { query: (t[0].val(), t[1].val()), value: (t[2].val(), t[3].val()), scale })
            .collect()
    }
}

#[derive(Module, Debug)]
struct Trainable {
    encoder: Adapters,
    predictor: Adapters,
}

/// Each token to zero mean and unit variance over its width.
fn normalise(x: Tensor<2>) -> Tensor<2> {
    let centred = x.clone() - x.mean_dim(1);
    let variance = (centred.clone() * centred.clone()).mean_dim(1);
    centred / (variance + 1e-6).sqrt()
}

fn scalar(t: Tensor<1>) -> Result<f32, String> {
    t.into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?.first().copied().ok_or_else(|| "empty tensor".to_string())
}

/// The windows V-JEPA 2 gets: three as colours, or one copied to all.
fn input_windows(options: &Options) -> Vec<Window> {
    match options.vjepa_windows.as_slice() {
        [] => vec![options.window],
        windows => windows.to_vec(),
    }
}

pub fn adapt_command(options: Options) -> Result<(), String> {
    let hold_out = options.hold_out.ok_or("adapt needs --hold-out K, the patients to keep out of training")?;
    let config = Config::VIT_L_256;
    let size = config.image;
    let windows = input_windows(&options);
    let (gd, g) = (FRAMES / config.tubelet, config.grid());
    if MASK.0 > gd || MASK.1 > g || MASK.2 > g {
        return Err("the masked block does not fit the token grid".into());
    }

    // The same patients, in the same order and with the same split, as
    // `train`, `align` and `probe` use.
    let (patients, step_mm) = corpus_patients(&options, &MiniConfig::DEFAULT)?;
    let names: Vec<String> = patients.iter().map(|p| p.prepared.label.clone()).collect();
    drop(patients);
    let (training, _) = split(names, hold_out, |n| n.as_str())?;
    let folders = patient_folders(&options.study)?;
    let started = Instant::now();
    let mut stacks: Vec<(usize, Vec<i16>)> = Vec::with_capacity(training.len());
    for name in &training {
        let folder = folders
            .iter()
            .find(|f| f.file_name().and_then(|n| n.to_str()) == Some(name.as_str()))
            .ok_or_else(|| format!("{name}: folder not found again"))?;
        stacks.push(load_hu(folder, &options, FRAMES, size).map_err(|e| format!("{name}: {e}"))?);
    }
    let starts: usize = stacks.iter().map(|s| s.0 - FRAMES + 1).sum();
    println!(
        "clips       {FRAMES} x {size} x {size} at {step_mm:.1} mm slice step from {} patients, loaded in {:.0} s; {starts} distinct start positions",
        stacks.len(),
        started.elapsed().as_secs_f64()
    );
    println!(
        "input       {}",
        match windows.as_slice() {
            [w] => format!("window {}/{} HU copied to the three colour channels", w.center, w.width),
            many => format!(
                "windows {} HU as the three colour channels",
                many.iter().map(|w| format!("{}/{}", w.center, w.width)).collect::<Vec<_>>().join(", ")
            ),
        }
    );

    let (plain, backend) = device();
    let device = plain.autodiff();
    device.seed(options.seed);
    let mut rng = Rng(options.seed.max(1) ^ 0xADA9_7E55_0C7A_11CE);
    let mut checkpoint = weights::Checkpoint::open(&options.weights)
        .map_err(|e| format!("{e}\n(fetch the weights with scripts/fetch-weights.sh)"))?;
    let encoder = Encoder::load(&mut checkpoint, config, &device)?;
    let predictor = Predictor::load(&mut checkpoint, config, &device)?;
    let (blocks, rank) = (options.lora_blocks.min(config.layers), options.lora_rank);
    let (predictor_width, predictor_blocks, ..) = Predictor::SIZES;
    let scale = ALPHA / rank as f32;
    let mut model = Trainable {
        encoder: Adapters::new(blocks, config.hidden, rank, &device),
        predictor: Adapters::new(predictor_blocks, predictor_width, rank, &device),
    };
    // The target owns its adapters; a clone would share them.
    let mut target = ema_update(Adapters::new(blocks, config.hidden, rank, &device).no_grad(), &model.encoder, 0.0);
    let lr_peak = options.lr.unwrap_or(1e-4);
    println!(
        "model       {BASE} on {backend}, frozen; adapters of rank {rank} (scale {scale}) on query and value of the last {blocks} of {} encoder blocks and all {predictor_blocks} predictor blocks; {} trained parameters",
        config.layers,
        model.num_params()
    );
    let tokens = config.tokens(FRAMES);
    let hidden_count = MASK.0 * MASK.1 * MASK.2;
    println!(
        "mask        a {} x {} x {} block of the {gd} x {g} x {g} token grid, {:.0}% hidden",
        MASK.0,
        MASK.1,
        MASK.2,
        100.0 * hidden_count as f32 / tokens as f32
    );
    println!(
        "schedule    {} steps of {} clips, peak learning rate {lr_peak:.1e}, target momentum {}, SADL weight {}",
        options.steps, options.batch, options.momentum, options.sadl_weight
    );

    let all: Vec<usize> = (0..tokens).collect();
    let index = |ids: &[usize]| {
        Tensor::<1, Int>::from_data(TensorData::new(ids.iter().map(|i| *i as i64).collect::<Vec<_>>(), [ids.len()]), &device)
    };
    let plane = size * size;
    let mut optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let warmup = (options.steps / 10).max(1);
    let log_every = (options.steps / 15).max(1);
    let started = Instant::now();
    let (mut first_loss, mut last_loss) = (None, 0f32);
    let mut clip = Vec::with_capacity(FRAMES * windows.len() * plane);

    for step in 0..options.steps {
        let log = step % log_every == 0 || step + 1 == options.steps;
        let progress = step as f64 / options.steps as f64;
        let lr = if step < warmup {
            lr_peak * (step + 1) as f64 / warmup as f64
        } else {
            lr_peak * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()))
        };
        let mut accumulator = GradientsAccumulator::new();
        let (mut task_sum, mut cosine_sum) = (0f32, 0f32);
        let mut measured = None;
        for item in 0..options.batch {
            let mut pick = rng.below(starts);
            let stack = stacks
                .iter()
                .find(|s| {
                    let n = s.0 - FRAMES + 1;
                    if pick < n {
                        true
                    } else {
                        pick -= n;
                        false
                    }
                })
                .ok_or("no training stack")?;
            clip.clear();
            for z in pick..pick + FRAMES {
                for window in &windows {
                    clip.extend(stack.1[z * plane..(z + 1) * plane].iter().map(|v| window.normalize(*v as f32)));
                }
            }
            let corner = (rng.below(gd - MASK.0 + 1), rng.below(g - MASK.1 + 1), rng.below(g - MASK.2 + 1));
            let inside = |id: &usize| {
                let (d, r, c) = (id / (g * g), id % (g * g) / g, id % g);
                (corner.0..corner.0 + MASK.0).contains(&d) && (corner.1..corner.1 + MASK.1).contains(&r) && (corner.2..corner.2 + MASK.2).contains(&c)
            };
            let (hidden, visible): (Vec<usize>, Vec<usize>) = all.iter().partition(|id| inside(id));

            let embedded = encoder.embed(&clip, FRAMES, MEAN, STD);
            let full = encoder.blocks(embedded.clone(), &all, options.head_chunk, &target.lora(scale)).detach();
            let normed = normalise(full);
            let context = encoder.blocks(embedded.select(0, index(&visible)), &visible, options.head_chunk, &model.encoder.lora(scale));
            // SADL as in `train`: H the context encoder's tokens, Z the
            // normalised targets. With weight 0 it is only measured, on the
            // first clip of a logged step.
            let rows = |t: Tensor<2>| {
                let [n, w] = t.dims();
                t.reshape([1, n, w])
            };
            let sadl = if options.sadl_weight > 0.0 {
                Some(crate::sadl::sadl(rows(context.clone()), rows(normed.clone().select(0, index(&visible))), rows(normed.clone()), &options.sadl)?)
            } else if log && item == 0 {
                Some(crate::sadl::sadl(
                    rows(context.clone().detach()),
                    rows(normed.clone().select(0, index(&visible))),
                    rows(normed.clone()),
                    &options.sadl,
                )?)
            } else {
                None
            };
            let predicted = predictor.forward(context, &visible, &hidden, 1, options.head_chunk, &model.predictor.lora(scale));
            let wanted = normed.select(0, index(&hidden));
            let task = (predicted.clone() - wanted.clone()).abs().mean();
            let loss = match &sadl {
                Some(s) if options.sadl_weight > 0.0 => task.clone() + s.loss.clone() * options.sadl_weight,
                _ => task.clone(),
            };
            task_sum += scalar(task)?;
            if log {
                let dot = (predicted.clone().detach() * wanted.clone()).sum_dim(1);
                let norms = (predicted.detach().powi_scalar(2).sum_dim(1) * wanted.powi_scalar(2).sum_dim(1)).sqrt();
                cosine_sum += scalar((dot / norms.clamp_min(1e-12)).mean())?;
            }
            if let Some(s) = sadl {
                measured.get_or_insert(s);
            }
            let grads = GradientsParams::from_grads((loss / options.batch as f32).backward(), &model);
            accumulator.accumulate(&model, grads);
        }
        last_loss = task_sum / options.batch as f32;
        first_loss.get_or_insert(last_loss);
        if !last_loss.is_finite() {
            return Err("the loss is not finite".into());
        }
        if log {
            println!(
                "step {step:>5}  loss {last_loss:.4}  cosine to the targets {:.4}  lr {lr:.2e}  {:.0} s",
                cosine_sum / options.batch as f32,
                started.elapsed().as_secs_f64()
            );
            if let Some(s) = &measured {
                println!(
                    "            sadl {:.5}  demand q {:.4}  supply k {:.4} (excitation {:.4}, transmission {:.4})  context tokens of one clip: {:.1} % of energy varies, effective rank {:.1}",
                    scalar(s.loss.clone())?,
                    s.demand_q,
                    s.supply_k,
                    s.k_exc,
                    s.k_tr,
                    100.0 * s.centred_energy,
                    s.effective_rank
                );
            }
        }
        model = optimizer.step(lr, model, accumulator.grads());
        target = ema_update(target, &model.encoder, options.momentum);
    }
    device.sync().map_err(|e| format!("{e:?}"))?;
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "trained     {} steps of {} clips in {seconds:.0} s ({:.2} s per clip)",
        options.steps,
        options.batch,
        seconds / (options.steps * options.batch).max(1) as f64
    );
    if let Some(usage) = device.memory_pool_usage() {
        println!("memory pool {:.0} MB in use, {:.0} MB reserved", usage.bytes_in_use as f64 / 1e6, usage.bytes_reserved as f64 / 1e6);
    }
    let first = first_loss.unwrap_or(last_loss);
    println!("loss        {first:.4} -> {last_loss:.4}");

    if let Some(path) = &options.save {
        let mut dump = Dump(Vec::new());
        target.visit(&mut dump);
        let tensors: Vec<_> =
            dump.0.into_iter().enumerate().map(|(i, (shape, values))| (format!("lora.{i:03}"), shape, values)).collect();
        if tensors.iter().any(|(_, shape, values)| values.len() != shape.iter().product::<usize>()) {
            return Err("could not read the adapters back from the device".into());
        }
        let metadata: std::collections::BTreeMap<String, String> = [
            ("format", FORMAT.to_string()),
            ("base", BASE.to_string()),
            ("blocks", blocks.to_string()),
            ("rank", rank.to_string()),
            ("scale", scale.to_string()),
            ("windows", windows.iter().map(|w| format!("{}/{}", w.center, w.width)).collect::<Vec<_>>().join(" ")),
            ("steps", options.steps.to_string()),
            ("batch", options.batch.to_string()),
            ("seed", options.seed.to_string()),
            ("lr", lr_peak.to_string()),
            ("momentum", options.momentum.to_string()),
            ("sadl_weight", options.sadl_weight.to_string()),
            ("trained_on", format!("{} patients, {starts} start positions, from {}", stacks.len(), options.study)),
            ("final_loss", last_loss.to_string()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        weights::write(path, &tensors, &metadata)?;
        println!("saved       the target encoder's adapters to {path}");
    }
    Ok(())
}

/// Fold the adapters saved at `path` into `encoder`. Returns the windows
/// they were trained with: one (copied to the colour channels) or three.
pub fn merge(encoder: &mut Encoder, path: &str, device: &Device) -> Result<Vec<Window>, String> {
    let mut ck = weights::Checkpoint::open(path)?;
    if ck.metadata.get("format").map(String::as_str) != Some(FORMAT) {
        return Err(format!("{path}: not V-JEPA 2 adapters saved by dicom-jepa"));
    }
    let field = |key: &str| ck.metadata.get(key).cloned().ok_or_else(|| format!("{path}: no {key} in the metadata"));
    let blocks: usize = field("blocks")?.parse().map_err(|_| format!("{path}: bad blocks"))?;
    let rank: usize = field("rank")?.parse().map_err(|_| format!("{path}: bad rank"))?;
    let scale: f32 = field("scale")?.parse().map_err(|_| format!("{path}: bad scale"))?;
    let windows = field("windows")?
        .split_whitespace()
        .map(|w| {
            let (center, width) = w.split_once('/')?;
            Some(Window { center: center.parse().ok()?, width: width.parse().ok()? })
        })
        .collect::<Option<Vec<_>>>()
        .filter(|w| w.len() == 1 || w.len() == 3)
        .ok_or_else(|| format!("{path}: bad windows"))?;
    let width = encoder.config.hidden;
    if blocks == 0 || blocks > encoder.config.layers || rank == 0 || rank > width {
        return Err(format!("{path}: impossible sizes in the metadata"));
    }
    let mut next = 0;
    let mut tensor = |shape: [usize; 2]| -> Result<Tensor<2>, String> {
        let values = ck.read(&format!("lora.{next:03}"), &shape)?;
        next += 1;
        Ok(Tensor::from_data(TensorData::new(values, shape), device))
    };
    let mut lora = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        lora.push(Lora {
            query: (tensor([width, rank])?, tensor([rank, width])?),
            value: (tensor([width, rank])?, tensor([rank, width])?),
            scale,
        });
    }
    encoder.merge(&lora);
    Ok(windows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_adapters_change_nothing_and_come_in_fours() {
        let (device, _) = crate::device();
        let adapters = Adapters::new(3, 12, 2, &device);
        let lora = adapters.lora(8.0);
        assert_eq!(lora.len(), 3);
        for l in &lora {
            assert_eq!(l.query.0.dims(), [12, 2]);
            assert_eq!(l.value.1.dims(), [2, 12]);
            let product: Vec<f32> = l.query.0.clone().matmul(l.query.1.clone()).into_data().try_to_vec().unwrap();
            assert!(product.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn tokens_are_normalised_over_their_width() {
        let (device, _) = crate::device();
        let x = Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 30.0], [2, 4]), &device);
        let out: Vec<f32> = normalise(x).into_data().try_to_vec().unwrap();
        for row in out.chunks(4) {
            let mean: f32 = row.iter().sum::<f32>() / 4.0;
            let variance: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
            assert!(mean.abs() < 1e-5 && (variance - 1.0).abs() < 1e-3);
        }
    }
}
