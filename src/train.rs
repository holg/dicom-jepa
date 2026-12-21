//! `dicom-jepa train`: fit MiniJepa3D on the stacks of one study and check
//! three things: the latent prediction loss falls, the embeddings do not
//! collapse, and positions close together along the scan axis end up closer
//! in embedding space than before training.
//!
//! One stack is held out for that last check. It is the same patient as the
//! training stacks, so this shows the loop learns; it says nothing about
//! generalisation.

use crate::mini::{block_mask, ema_update, normalise_tokens, patchify, positions, Encoder, MiniConfig, MiniJepa, Predictor, Rng};
use crate::similarity::{analyse, Report, Row};
use crate::study::Stack;
use crate::volume::{tubelets, Volume};
use crate::{device, open, select, Options};
use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Int, Tensor, TensorData};
use std::time::Instant;

/// A stack windowed to `0..=1` and resampled in plane: `depth * image^2`.
struct Prepared {
    label: String,
    depth: usize,
    data: Vec<f32>,
}

fn prepare(study: &crate::study::Study, stack: &Stack, options: &Options, c: &MiniConfig) -> Result<Prepared, String> {
    let volume = Volume::load(study, stack)?;
    Ok(Prepared {
        label: stack.label(),
        depth: volume.depth,
        data: volume.tubelet(0..volume.depth, options.window, c.image),
    })
}

fn scalar(t: Tensor<1>) -> Result<f32, String> {
    t.into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?
        .first()
        .copied()
        .ok_or_else(|| "empty tensor".to_string())
}

/// Embed the held-out stack with `encoder`, one embedding per token layer
/// along the scan axis.
fn evaluate(encoder: &Encoder, stack: &Prepared, c: &MiniConfig, stats: (f32, f32), pos: &Tensor<3>, device: &Device) -> Result<Report, String> {
    let frame = c.image * c.image;
    let cuts = tubelets(stack.depth, c.frames, c.frames);
    let mut patches = Vec::new();
    for cut in &cuts {
        patchify(&stack.data[cut.start * frame..cut.end * frame], c, stats.0, stats.1, &mut patches);
    }
    let input = Tensor::<3>::from_data(
        TensorData::new(patches, [cuts.len(), c.tokens(), c.patch_len()]),
        device,
    );
    let out = encoder.forward(input, pos.clone(), None, c.heads);
    let values: Vec<f32> = out.into_data().try_to_vec().map_err(|e| format!("{e:?}"))?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err("the encoder produced NaN or infinite values".into());
    }
    let (gd, gh, gw) = c.grid();
    let layer = gh * gw;
    let mut rows = Vec::new();
    for (clip, tokens) in values.chunks_exact(c.tokens() * c.width).enumerate() {
        for d in 0..gd {
            let mut centre = vec![0f32; c.width];
            for token in tokens[d * layer * c.width..(d + 1) * layer * c.width].chunks_exact(c.width) {
                for (m, v) in centre.iter_mut().zip(token) {
                    *m += v / layer as f32;
                }
            }
            rows.push(Row {
                slice: cuts[clip].start + d * c.tubelet,
                group: d,
                values: centre,
            });
        }
    }
    Ok(analyse(rows))
}

pub fn train_command(options: Options) -> Result<(), String> {
    let c = MiniConfig::DEFAULT;
    let study = open(&options.study)?;
    let stacks: Vec<Stack> = study.series.iter().flat_map(|s| s.stacks()).collect();
    let held_out = select(&stacks, &options, c.frames)?;
    let g = held_out.geometry();
    let step_mm = g.step_mm.map_or(1.0, |(_, median, _)| median);
    if !g.problems().is_empty() {
        return Err(format!("held-out stack {} is not a regular grid", held_out.label()));
    }

    // Train on every other regular stack with the same grid and slice step.
    let mut training = Vec::new();
    for stack in &stacks {
        let sg = stack.geometry();
        let same_step = sg
            .step_mm
            .is_some_and(|(_, median, _)| (median - step_mm).abs() <= 0.1 * step_mm);
        if std::ptr::eq(stack, held_out)
            || stack.slices.len() < c.frames
            || !sg.problems().is_empty()
            || !same_step
            || (sg.rows, sg.cols) != (g.rows, g.cols)
        {
            continue;
        }
        training.push(prepare(&study, stack, &options, &c)?);
    }
    if training.is_empty() {
        return Err("no other regular stack with the same grid to train on".into());
    }
    let held_out = prepare(&study, held_out, &options, &c)?;
    let starts: usize = training.iter().map(|t| t.depth - c.frames + 1).sum();
    for t in &training {
        println!("train on    {}", t.label);
    }
    println!("hold out    {}", held_out.label);
    println!(
        "tubelets    {} x {} x {} at {:.1} mm slice step; {starts} distinct start positions",
        c.frames, c.image, c.image, step_mm
    );

    // Input statistics from the training stacks only.
    let count: usize = training.iter().map(|t| t.data.len()).sum();
    let mean = training.iter().flat_map(|t| &t.data).map(|v| *v as f64).sum::<f64>() / count as f64;
    let variance = training
        .iter()
        .flat_map(|t| &t.data)
        .map(|v| (*v as f64 - mean).powi(2))
        .sum::<f64>()
        / count as f64;
    let stats = (mean as f32, (variance.sqrt() as f32).max(1e-6));

    let (plain, backend) = device();
    let device = plain.autodiff();
    device.seed(options.seed);
    let mut rng = Rng(options.seed.max(1) ^ 0x9E37_79B9_7F4A_7C15);
    let mut model = MiniJepa {
        encoder: Encoder::new(&c, &device),
        predictor: Predictor::new(&c, &device),
    };
    // The target starts as a copy of the encoder but must own its parameters:
    // a clone shares them, and switching gradients off on the clone froze
    // the encoder as well.
    let mut target = ema_update(Encoder::new(&c, &device).no_grad(), &model.encoder, 0.0);
    let pos = positions(&c, c.width, &device);
    let pos_predictor = positions(&c, c.predictor_width, &device);
    let (gd, gh, gw) = c.grid();
    println!(
        "model       MiniJepa3D on {backend}: {} tokens of {}, encoder {} blocks, predictor {} blocks of {}; {} parameters",
        c.tokens(),
        c.width,
        c.depth,
        c.predictor_depth,
        c.predictor_width,
        model.num_params()
    );
    println!(
        "mask        a {} x {} x {} block of the {gd} x {gh} x {gw} token grid, {:.0}% hidden",
        c.mask.0,
        c.mask.1,
        c.mask.2,
        100.0 * (c.mask.0 * c.mask.1 * c.mask.2) as f32 / c.tokens() as f32
    );

    let before = evaluate(&target, &held_out, &c, stats, &pos, &device)?;

    let mut optimizer = AdamWConfig::new().with_weight_decay(0.05).init();
    let frame = c.image * c.image;
    let warmup = (options.steps / 10).max(1);
    let started = Instant::now();
    let (mut first_loss, mut last_loss) = (None, 0f32);
    let log_every = (options.steps / 15).max(1);
    for step in 0..options.steps {
        let mut patches = Vec::with_capacity(options.batch * c.tokens() * c.patch_len());
        for _ in 0..options.batch {
            // A start position drawn uniformly over all training stacks.
            let mut pick = rng.below(starts);
            let stack = training
                .iter()
                .find(|t| {
                    let n = t.depth - c.frames + 1;
                    if pick < n {
                        true
                    } else {
                        pick -= n;
                        false
                    }
                })
                .ok_or("no training stack")?;
            patchify(&stack.data[pick * frame..(pick + c.frames) * frame], &c, stats.0, stats.1, &mut patches);
        }
        let patches = Tensor::<3>::from_data(
            TensorData::new(patches, [options.batch, c.tokens(), c.patch_len()]),
            &device,
        );
        let corner = (
            rng.below(gd - c.mask.0 + 1),
            rng.below(gh - c.mask.1 + 1),
            rng.below(gw - c.mask.2 + 1),
        );
        let (visible, hidden) = block_mask(&c, corner);
        let index = |ids: Vec<i64>| {
            let n = ids.len();
            Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), &device)
        };
        let (visible, hidden) = (index(visible), index(hidden));

        let full = target.forward(patches.clone(), pos.clone(), None, c.heads).detach();
        let wanted = normalise_tokens(full.clone()).select(1, hidden.clone());
        let context = model.encoder.forward(patches, pos.clone(), Some(visible.clone()), c.heads);
        let predicted = model
            .predictor
            .forward(context, pos_predictor.clone(), visible, hidden, c.heads);
        let loss = (predicted - wanted).abs().mean();

        let progress = step as f64 / options.steps as f64;
        let lr = if step < warmup {
            options.lr * (step + 1) as f64 / warmup as f64
        } else {
            options.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()))
        };
        let log = step % log_every == 0 || step + 1 == options.steps;
        if log {
            last_loss = scalar(loss.clone())?;
            first_loss.get_or_insert(last_loss);
            // Collapse monitor: spread of the target embeddings over the
            // batch, per dimension. It must stay well away from zero.
            let [b, n, w] = full.dims();
            let flat = full.reshape([b * n, w]);
            let centred = flat.clone() - flat.mean_dim(0);
            let spread = scalar((centred.clone() * centred).mean_dim(0).sqrt().mean())?;
            println!(
                "step {step:>5}  loss {last_loss:.4}  target spread {spread:.4}  lr {lr:.2e}  {:.1} s",
                started.elapsed().as_secs_f64()
            );
            if !last_loss.is_finite() {
                return Err("the loss is not finite".into());
            }
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(lr, model, grads);
        target = ema_update(target, &model.encoder, options.momentum);
    }
    device.sync().map_err(|e| format!("{e:?}"))?;
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "trained     {} steps of {} tubelets in {seconds:.1} s ({:.1} steps/s)",
        options.steps,
        options.batch,
        options.steps as f64 / seconds
    );
    if let Some(usage) = device.memory_pool_usage() {
        println!(
            "memory pool {:.0} MB in use, {:.0} MB reserved",
            usage.bytes_in_use as f64 / 1e6,
            usage.bytes_reserved as f64 / 1e6
        );
    }

    let after = evaluate(&target, &held_out, &c, stats, &pos, &device)?;
    println!("held out, target encoder, before -> after training:");
    println!(
        "  variance across positions  {:.4} -> {:.4}",
        before.variance, after.variance
    );
    let far = after.slices.last().copied().unwrap_or(0) * 2 / 3 / c.tubelet * c.tubelet;
    for d in [c.tubelet, c.tubelet * 4, c.tubelet * 16, far] {
        let (b, pairs) = before.at_distance(d);
        let (a, _) = after.at_distance(d);
        if pairs > 0 {
            println!(
                "  cosine at {:>6.1} mm         {b:+.3} -> {a:+.3}  ({pairs} pairs)",
                d as f64 * step_mm
            );
        }
    }
    let first = first_loss.unwrap_or(last_loss);
    println!(
        "verdict     loss {first:.4} -> {last_loss:.4} ({}); embeddings {}",
        if last_loss < first * 0.9 { "falling" } else { "NOT falling" },
        if after.variance > 1e-4 { "not collapsed" } else { "COLLAPSED" }
    );
    if let Some(path) = &options.map {
        after.write_png(path)?;
    }
    Ok(())
}
