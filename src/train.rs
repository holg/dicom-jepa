//! `dicom-jepa train`: fit MiniJepa3D on the stacks of one study and check
//! three things: the latent prediction loss falls, the embeddings do not
//! collapse, and positions close together along the scan axis end up closer
//! in embedding space than before training.
//!
//! One stack is held out for that last check. It is the same patient as the
//! training stacks, so this shows the loop learns; it says nothing about
//! generalisation.
//!
//! With `--hold-out K` the folder is a corpus instead: each subfolder is one
//! patient, the largest regular stack of each is used, and the last `K`
//! patients (in name order) are held out, so the check is on patients the
//! model never saw.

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
pub(crate) struct Prepared {
    pub label: String,
    pub depth: usize,
    pub data: Vec<f32>,
    /// The same slices as rounded HU, `depth * image^2`, for `train
    /// --augment`; empty otherwise.
    pub hu: Vec<i16>,
}

/// Every slice resampled to `size * size`, as rounded HU.
fn hu_planes(volume: &Volume, size: usize) -> Vec<i16> {
    let mut out = Vec::with_capacity(volume.depth * size * size);
    for z in 0..volume.depth {
        let resized = crate::volume::resize_bilinear(volume.slice(z), volume.cols, volume.rows, size, size);
        out.extend(resized.iter().map(|v| v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16));
    }
    out
}

fn prepare(study: &crate::study::Study, stack: &Stack, options: &Options, c: &MiniConfig) -> Result<Prepared, String> {
    let volume = Volume::load(study, stack)?;
    Ok(Prepared {
        label: stack.label(),
        depth: volume.depth,
        data: volume.tubelet_windows(0..volume.depth, &options.windows(), c.image),
        hu: if options.augment { hu_planes(&volume, c.image) } else { Vec::new() },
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
fn evaluate(encoder: &Encoder, stack: &Prepared, c: &MiniConfig, stats: &[(f32, f32)], pos: &Tensor<3>, device: &Device) -> Result<Report, String> {
    let frame = c.frame_len();
    let cuts = tubelets(stack.depth, c.frames, c.frames);
    let mut patches = Vec::new();
    for cut in &cuts {
        patchify(&stack.data[cut.start * frame..cut.end * frame], c, stats, &mut patches);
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

/// Training stacks, held-out stacks and the slice step they share.
type Data = (Vec<Prepared>, Vec<Prepared>, f64);

/// One patient of a corpus: the largest regular stack of its folder.
pub(crate) struct Patient {
    pub prepared: Prepared,
    /// Median slice step in mm, and (rows, cols).
    pub step: f64,
    pub grid: (usize, usize),
    /// Area of one pixel in mm2.
    pub pixel_area: f64,
    /// Position of each slice along the slice normal, in mm.
    pub z: Vec<f64>,
    pub normal: [f64; 3],
    /// Multi-frame files of the folder, which may be segmentations.
    pub multi_frame: Vec<String>,
    /// The stack windowed at a second in-plane size, when asked for.
    pub large: Option<Vec<f32>>,
    /// Area of lung-like voxels (-950 to -500 HU) per slice, in mm2.
    pub lung_area: Vec<f32>,
    /// Mean and mean square of HU per block of a `GRID x GRID` grid, per
    /// slice: `depth * GRID * GRID * 2` values. Empty if the grid does not
    /// divide the image.
    pub coarse: Vec<f32>,
    /// The same per block of a `FINE x FINE` grid.
    pub fine: Vec<f32>,
    /// How many slices of the scan one slice here is the mean of: 1 unless
    /// the scan was averaged to a coarser slice step.
    pub thin: f64,
    /// A patient of `probe --test`: a segmentation with one segment is taken
    /// as the tumour whatever its label says.
    pub foreign: bool,
}

/// Blocks per image side of [`Patient::fine`].
pub(crate) const FINE: usize = 16;

/// Mean and mean square of each block of a `grid x grid` grid over one
/// slice: `grid * grid * 2` values.
fn block_stats(slice: &[f32], rows: usize, cols: usize, grid: usize) -> Vec<f32> {
    let (bh, bw) = (rows / grid, cols / grid);
    let mut sums = vec![[0f64; 2]; grid * grid];
    for (i, v) in slice.iter().enumerate() {
        let block = &mut sums[(i / cols) / bh * grid + (i % cols) / bw];
        block[0] += *v as f64;
        block[1] += (*v as f64) * (*v as f64);
    }
    let n = (bh * bw) as f64;
    sums.iter().flat_map(|s| [(s[0] / n) as f32, (s[1] / n) as f32]).collect()
}

/// Blocks per image side of [`Patient::coarse`].
pub(crate) const GRID: usize = 8;

/// The subfolders of a corpus folder, in name order.
pub(crate) fn patient_folders(root: &str) -> Result<Vec<std::path::PathBuf>, String> {
    let mut folders: Vec<_> = std::fs::read_dir(root)
        .map_err(|e| format!("{root}: {e}"))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir())
        .collect();
    folders.sort();
    Ok(folders)
}

pub(crate) fn load_patient(folder: &std::path::Path, options: &Options, c: &MiniConfig, large: Option<usize>) -> Result<Patient, String> {
    let name = folder.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
    let study = open(&folder.to_string_lossy())?;
    let stacks: Vec<Stack> = study.series.iter().flat_map(|s| s.stacks()).collect();
    let stack = select(&stacks, options, c.frames)?;
    let g = stack.geometry();
    let step = g.step_mm.map(|(_, median, _)| median).ok_or("no slice step")?;
    let z: Vec<f64> = stack.slices.iter().filter_map(|s| s.position).collect();
    let orientation = stack.slices.first().and_then(|s| s.orientation).ok_or("no orientation")?;
    if z.len() != stack.slices.len() {
        return Err("slices without a position".into());
    }
    let mut volume = Volume::load(&study, stack)?;
    let (mut step, mut z, mut thin) = (step, z, 1.0);
    if let Some(target) = options.regrid.filter(|t| (step - t).abs() > 0.1 * t) {
        if step > target {
            return Err(format!("slice step {step} mm is coarser than {target} mm"));
        }
        thin = target / step;
        let towards = if z.len() > 1 && z[1] < z[0] { -1.0 } else { 1.0 };
        let (data, depth) = average_slices(&volume.data, volume.rows * volume.cols, thin);
        z = (0..depth).map(|k| z[0] + towards * step * ((k as f64 + 0.5) * thin - 0.5)).collect();
        volume = Volume { cols: volume.cols, rows: volume.rows, depth, data };
        step = target;
        if depth < c.frames {
            return Err(format!("{depth} slices at {target} mm, fewer than a clip"));
        }
    }
    let pixel_area = g.spacing.map(|(row, col)| row * col).ok_or("no pixel spacing")?;
    let mut lung_area = Vec::with_capacity(volume.depth);
    let mut coarse = Vec::new();
    let mut fine = Vec::new();
    let blocks = volume.rows % FINE == 0 && volume.cols % FINE == 0;
    for z in 0..volume.depth {
        let slice = volume.slice(z);
        lung_area.push(slice.iter().filter(|v| **v > -950.0 && **v < -500.0).count() as f32 * pixel_area);
        if blocks {
            coarse.extend(block_stats(slice, volume.rows, volume.cols, GRID));
            fine.extend(block_stats(slice, volume.rows, volume.cols, FINE));
        }
    }
    Ok(Patient {
        lung_area,
        coarse,
        thin,
        foreign: options.regrid.is_some(),
        fine,
        prepared: Prepared {
            label: name,
            depth: volume.depth,
            data: volume.tubelet_windows(0..volume.depth, &options.windows(), c.image),
            hu: if options.augment { hu_planes(&volume, c.image) } else { Vec::new() },
        },
        step,
        grid: (g.rows, g.cols),
        pixel_area: pixel_area as f64,
        z,
        normal: crate::study::normal(&orientation),
        multi_frame: study
            .skipped
            .iter()
            .filter(|(_, why)| why.starts_with("multi-frame"))
            .map(|(name, _)| name.clone())
            .collect(),
        large: large.map(|size| match options.vjepa_windows.as_slice() {
            [] => volume.tubelet(0..volume.depth, options.window, size),
            windows => volume.tubelet_windows(0..volume.depth, windows, size),
        }),
    })
}

/// Slices of `plane` values averaged to slices `ratio` times as thick:
/// slice `k` of the result is the mean of the scan over `k * ratio ..
/// (k + 1) * ratio` slices, a slice that is only partly inside counting by
/// the part. What is left over at the end is dropped. Returns the values
/// and the number of slices.
pub(crate) fn average_slices(data: &[f32], plane: usize, ratio: f64) -> (Vec<f32>, usize) {
    let depth = data.len() / plane;
    let out_depth = ((depth as f64 + 1e-9) / ratio).floor() as usize;
    let mut out = vec![0f32; out_depth * plane];
    for k in 0..out_depth {
        let (from, to) = (k as f64 * ratio, ((k + 1) as f64 * ratio).min(depth as f64));
        let target = &mut out[k * plane..(k + 1) * plane];
        for i in from.floor() as usize..(to.ceil() as usize).min(depth) {
            let part = (((i + 1) as f64).min(to) - (i as f64).max(from)).max(0.0);
            let weight = (part / (to - from)) as f32;
            if weight > 0.0 {
                for (sum, v) in target.iter_mut().zip(&data[i * plane..(i + 1) * plane]) {
                    *sum += weight * v;
                }
            }
        }
    }
    (out, out_depth)
}

/// The stack `load_patient` would choose, as rounded HU resampled to
/// `size * size` per slice: its depth and the values, slice by slice.
pub(crate) fn load_hu(folder: &std::path::Path, options: &Options, frames: usize, size: usize) -> Result<(usize, Vec<i16>), String> {
    let study = open(&folder.to_string_lossy())?;
    let stacks: Vec<Stack> = study.series.iter().flat_map(|s| s.stacks()).collect();
    let volume = Volume::load(&study, select(&stacks, options, frames)?)?;
    Ok((volume.depth, hu_planes(&volume, size)))
}

/// Keep the patients that share the median slice step and its grid; the
/// others are named in `skipped`. Returns the step.
pub(crate) fn common<T>(patients: Vec<(Patient, T)>, skipped: &mut Vec<String>) -> Result<(Vec<(Patient, T)>, f64), String> {
    if patients.is_empty() {
        return Err("no subfolder holds a usable stack".into());
    }
    let mut steps: Vec<f64> = patients.iter().map(|p| p.0.step).collect();
    steps.sort_by(f64::total_cmp);
    let step_mm = steps[steps.len() / 2];
    let grid = patients[patients.len() / 2].0.grid;
    let mut kept = Vec::new();
    for (patient, extra) in patients {
        if (patient.step - step_mm).abs() > 0.1 * step_mm || patient.grid != grid {
            skipped.push(format!(
                "{}: slice step {} mm or grid differs from the corpus",
                patient.prepared.label, patient.step
            ));
        } else {
            kept.push((patient, extra));
        }
    }
    Ok((kept, step_mm))
}

/// Every usable patient of the corpus, with the slice step they share.
pub(crate) fn corpus_patients(options: &Options, c: &MiniConfig) -> Result<(Vec<Patient>, f64), String> {
    let folders = patient_folders(&options.study)?;
    let started = Instant::now();
    let mut usable = Vec::new();
    let mut skipped = Vec::new();
    for folder in &folders {
        match load_patient(folder, options, c, None) {
            Ok(patient) => usable.push((patient, ())),
            Err(why) => skipped.push(format!(
                "{}: {why}",
                folder.file_name().and_then(|n| n.to_str()).unwrap_or_default()
            )),
        }
    }
    let (kept, step_mm) = common(usable, &mut skipped).map_err(|e| format!("{}: {e}", options.study))?;
    println!(
        "corpus      {} patients usable of {} folders, loaded in {:.1} s",
        kept.len(),
        folders.len(),
        started.elapsed().as_secs_f64()
    );
    for why in &skipped {
        println!("  skipped   {why}");
    }
    Ok((kept.into_iter().map(|(p, ())| p).collect(), step_mm))
}

/// Split off the last `hold_out` items and say which is which.
pub(crate) fn split<T>(mut items: Vec<T>, hold_out: usize, label: impl Fn(&T) -> &str) -> Result<(Vec<T>, Vec<T>), String> {
    if items.len() <= hold_out {
        return Err(format!("--hold-out {hold_out} leaves no patient to train on"));
    }
    let held_out = items.split_off(items.len() - hold_out);
    println!(
        "train on    {} patients, {} to {}",
        items.len(),
        label(&items[0]),
        label(&items[items.len() - 1])
    );
    println!(
        "hold out    {} patients, {} to {}",
        held_out.len(),
        label(&held_out[0]),
        label(&held_out[held_out.len() - 1])
    );
    Ok((items, held_out))
}

/// One patient per subfolder of `options.study`; the last `hold_out` are
/// kept for evaluation.
fn corpus(options: &Options, c: &MiniConfig, hold_out: usize) -> Result<Data, String> {
    let (patients, step_mm) = corpus_patients(options, c)?;
    let prepared: Vec<Prepared> = patients.into_iter().map(|p| p.prepared).collect();
    let (training, held_out) = split(prepared, hold_out, |p| p.label.as_str())?;
    Ok((training, held_out, step_mm))
}

/// The stacks of one study: one held out, the others to train on.
fn single(options: &Options, c: &MiniConfig) -> Result<Data, String> {
    let study = open(&options.study)?;
    let stacks: Vec<Stack> = study.series.iter().flat_map(|s| s.stacks()).collect();
    let held_out = select(&stacks, options, c.frames)?;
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
        training.push(prepare(&study, stack, options, c)?);
    }
    if training.is_empty() {
        return Err("no other regular stack with the same grid to train on".into());
    }
    let held_out = prepare(&study, held_out, options, c)?;
    for t in &training {
        println!("train on    {}", t.label);
    }
    println!("hold out    {}", held_out.label);
    Ok((training, vec![held_out], step_mm))
}

/// Mean and standard deviation of the input over `training`, per channel.
pub(crate) fn input_stats(training: &[Prepared], c: &MiniConfig) -> Vec<(f32, f32)> {
    let plane = c.image * c.image;
    let channel = |k: usize| {
        training.iter().flat_map(move |t| t.data.chunks_exact(plane).skip(k).step_by(c.channels)).flatten().map(|v| *v as f64)
    };
    (0..c.channels)
        .map(|k| {
            let count = channel(k).count() as f64;
            let mean = channel(k).sum::<f64>() / count;
            let variance = channel(k).map(|v| (v - mean).powi(2)).sum::<f64>() / count;
            (mean as f32, (variance.sqrt() as f32).max(1e-6))
        })
        .collect()
}

pub fn train_command(options: Options) -> Result<(), String> {
    let windows = options.windows();
    let c = MiniConfig { channels: windows.len(), conv_stem: options.conv_stem, ..MiniConfig::DEFAULT };
    let (tissue_channel, tissue_above) = crate::mini::tissue_plane(&windows);
    let (training, held_out, step_mm) = match options.hold_out {
        Some(k) => corpus(&options, &c, k)?,
        None => single(&options, &c)?,
    };
    let starts: usize = training.iter().map(|t| t.depth - c.frames + 1).sum();
    println!(
        "tubelets    {} x {} x {} at {:.1} mm slice step; {starts} distinct start positions",
        c.frames, c.image, c.image, step_mm
    );

    // Input statistics from the training stacks only, one mean and standard
    // deviation per channel: the windows differ a lot in how their values
    // are spread.
    let plane = c.image * c.image;
    let stats = input_stats(&training, &c);
    for (window, (mean, std)) in windows.iter().zip(&stats) {
        println!("input       window {}/{}: mean {mean:.4}, standard deviation {std:.4}", window.center, window.width);
    }

    let (plain, backend) = device();
    let device = plain.autodiff();
    device.seed(options.seed);
    let mut rng = Rng(options.seed.max(1) ^ 0x9E37_79B9_7F4A_7C15);
    let mut model = MiniJepa {
        encoder: Encoder::new(&c, &device),
        predictor: Predictor::new(&c, &device, options.context_weight > 0.0),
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
    if c.conv_stem {
        println!("stem        three 3-D convolutions in place of the linear patch embedding; hidden patches zeroed for the context encoder");
    }
    println!(
        "input       {} channel(s): {}",
        windows.len(),
        windows.iter().map(|w| format!("window {}/{} HU", w.center, w.width)).collect::<Vec<_>>().join(", ")
    );
    println!(
        "mask        a {} x {} x {} block of the {gd} x {gh} x {gw} token grid, {:.0}% hidden",
        c.mask.0,
        c.mask.1,
        c.mask.2,
        100.0 * (c.mask.0 * c.mask.1 * c.mask.2) as f32 / c.tokens() as f32
    );
    if options.tissue_mask {
        println!(
            "            placed in proportion to {} + the share of its voxels above {} HU (channel {}, mean over the batch)",
            crate::mini::TISSUE_FLOOR,
            crate::mini::TISSUE_HU,
            tissue_channel + 1
        );
    }

    if options.augment {
        use crate::augment::{NOISE_HU, ROTATE_DEG, SCALE_MIN, SHIFT_HU};
        println!(
            "augment     per clip, on HU before the windows: square crop of {:.0}-100 % of the side resized back, rotation within {ROTATE_DEG} degrees (air outside), shift within {SHIFT_HU} HU, noise of {NOISE_HU} HU per voxel",
            100.0 * SCALE_MIN
        );
    }

    let evaluate_all = |encoder: &Encoder| -> Result<Vec<Report>, String> {
        held_out.iter().map(|h| evaluate(encoder, h, &c, &stats, &pos, &device)).collect()
    };
    let before = evaluate_all(&target)?;

    // The target encoder as a file, with what it takes to use it again.
    let save = |path: &str, target: &Encoder, steps: usize, loss: f32| -> Result<(), String> {
        let saved = crate::mini::Saved { config: c, stats: stats.clone(), windows: windows.clone() };
        let notes = [
            ("steps", steps.to_string()),
            ("batch", options.batch.to_string()),
            ("seed", options.seed.to_string()),
            ("trained_on", format!("{} stack(s), {starts} start positions, from {}", training.len(), options.study)),
            ("final_loss", loss.to_string()),
            ("sadl_weight", options.sadl_weight.to_string()),
            ("var_weight", options.var_weight.to_string()),
            ("context_weight", options.context_weight.to_string()),
            ("tissue_mask", options.tissue_mask.to_string()),
            ("augment", options.augment.to_string()),
        ];
        crate::mini::save_encoder(target, &saved, &notes, path)
    };
    // `--save-every N`: the target encoder before training and after every
    // N steps, beside the final file, as `name-step00000.safetensors` ...
    let snapshot = |target: &Encoder, steps: usize, loss: f32| -> Result<(), String> {
        match (&options.save, options.save_every) {
            (Some(path), Some(every)) if steps % every == 0 => {
                save(&format!("{}-step{steps:05}.safetensors", path.trim_end_matches(".safetensors")), target, steps, loss)
            }
            _ => Ok(()),
        }
    };
    snapshot(&target, 0, f32::NAN)?;

    let mut optimizer = AdamWConfig::new().with_weight_decay(0.05).init();
    let frame = c.frame_len();
    let warmup = (options.steps / 10).max(1);
    let started = Instant::now();
    let (mut first_loss, mut last_loss) = (None, 0f32);
    let log_every = (options.steps / 15).max(1);
    for step in 0..options.steps {
        let mut patches = Vec::with_capacity(options.batch * c.tokens() * c.patch_len());
        let mut tissue = vec![0f32; if options.tissue_mask { c.tokens() } else { 0 }];
        // A start position drawn uniformly over all training stacks.
        let draw = |rng: &mut Rng| -> Result<(&Prepared, usize), String> {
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
            Ok((stack, pick))
        };
        let mut take = |clip: &[f32]| {
            patchify(clip, &c, &stats, &mut patches);
            if options.tissue_mask {
                crate::mini::tissue_share(clip, &c, tissue_channel, tissue_above, &mut tissue);
            }
        };
        if options.augment {
            // Every draw is made here, in order; the clips are then built
            // side by side, which changes nothing in what they hold.
            let mut picks = Vec::with_capacity(options.batch);
            for _ in 0..options.batch {
                let (stack, pick) = draw(&mut rng)?;
                picks.push((stack, pick, crate::augment::Augment::draw(&mut rng)));
            }
            let windows = &windows;
            let clips: Vec<Vec<f32>> = std::thread::scope(|scope| {
                let jobs: Vec<_> = picks
                    .iter()
                    .map(|(stack, pick, a)| {
                        scope.spawn(move || crate::augment::clip(&stack.hu[pick * plane..(pick + c.frames) * plane], c.frames, c.image, windows, a))
                    })
                    .collect();
                jobs.into_iter().map(|job| job.join().expect("augmentation")).collect()
            });
            clips.iter().for_each(|clip| take(clip));
        } else {
            for _ in 0..options.batch {
                let (stack, pick) = draw(&mut rng)?;
                take(&stack.data[pick * frame..(pick + c.frames) * frame]);
            }
        }
        let patches = Tensor::<3>::from_data(
            TensorData::new(patches, [options.batch, c.tokens(), c.patch_len()]),
            &device,
        );
        // The block is the same for the whole batch. Uniformly placed, or
        // more often where the batch holds tissue.
        let corner = if options.tissue_mask {
            tissue.iter_mut().for_each(|share| *share /= options.batch as f32);
            crate::mini::weighted_corner(&crate::mini::corner_weights(&c, &tissue), &mut rng)
        } else {
            (rng.below(gd - c.mask.0 + 1), rng.below(gh - c.mask.1 + 1), rng.below(gw - c.mask.2 + 1))
        };
        let (visible, hidden) = block_mask(&c, corner);
        let near = crate::mini::context_weights(&c, &visible, &hidden);
        let index = |ids: Vec<i64>| {
            let n = ids.len();
            Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), &device)
        };
        let visible_ids = visible.clone();
        let (visible, hidden) = (index(visible), index(hidden));

        let log = step % log_every == 0 || step + 1 == options.steps;
        let full = target.forward(patches.clone(), pos.clone(), None, c.heads).detach();
        let normed = normalise_tokens(full.clone());
        let wanted = normed.clone().select(1, hidden.clone());
        let context = model.encoder.forward(patches, pos.clone(), Some(&visible_ids), c.heads);
        let seen = (options.context_weight > 0.0).then(|| normed.clone().select(1, visible.clone()));
        // SADL: H is the context encoder's output, Z the normalised targets.
        // With weight 0 it is only measured, on the steps that are logged,
        // and stays out of the graph.
        let sadl = if options.sadl_weight > 0.0 {
            Some(crate::sadl::sadl(context.clone(), normed.clone().select(1, visible.clone()), normed, &options.sadl)?)
        } else if log {
            Some(crate::sadl::sadl(context.clone().detach(), normed.clone().select(1, visible.clone()), normed, &options.sadl)?)
        } else {
            None
        };
        // The variance term, the other repair for a collapsing encoder.
        let variance = (options.var_weight > 0.0).then(|| crate::mini::variance_penalty(context.clone()));
        let (predicted, given) = model
            .predictor
            .forward(context, pos_predictor.clone(), visible, hidden, c.heads);
        let task = (predicted - wanted).abs().mean();
        let mut loss = match &sadl {
            Some(s) if options.sadl_weight > 0.0 => task.clone() + s.loss.clone() * options.sadl_weight,
            _ => task.clone(),
        };
        if let Some(v) = &variance {
            loss = loss + v.clone() * options.var_weight;
        }
        // The loss on visible tokens of V-JEPA 2.1: the predictor's estimate
        // of the target at the positions it was given, weighted by nearness
        // to the hidden block, and ramped in over the warm-up steps.
        if let (Some(given), Some(seen)) = (given, seen) {
            let count = near.len();
            let near = Tensor::<3>::from_data(TensorData::new(near, [1, count, 1]), &device);
            let ramp = ((step + 1) as f32 / warmup as f32).min(1.0);
            loss = loss + ((given - seen).abs() * near).mean() * (options.context_weight * ramp);
        }

        let progress = step as f64 / options.steps as f64;
        let lr = if step < warmup {
            options.lr.unwrap_or(5e-4) * (step + 1) as f64 / warmup as f64
        } else {
            options.lr.unwrap_or(5e-4) * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()))
        };
        if log {
            last_loss = scalar(task.clone())?;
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
            if let Some(s) = &sadl {
                println!(
                    "            sadl {:.5}  demand q {:.4}  supply k {:.4} (excitation {:.4}, transmission {:.4})  encoder: {:.1} % of energy varies, effective rank {:.1}",
                    scalar(s.loss.clone())?,
                    s.demand_q,
                    s.supply_k,
                    s.k_exc,
                    s.k_tr,
                    100.0 * s.centred_energy,
                    s.effective_rank
                );
            }
            if let Some(v) = &variance {
                println!("            variance term {:.5}", scalar(v.clone())?);
            }
            if !last_loss.is_finite() {
                return Err("the loss is not finite".into());
            }
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(lr, model, grads);
        target = ema_update(target, &model.encoder, options.momentum);
        snapshot(&target, step + 1, last_loss)?;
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

    let after = evaluate_all(&target)?;
    let mean_variance = |reports: &[Report]| reports.iter().map(|r| r.variance).sum::<f32>() / reports.len() as f32;
    // Mean cosine at a distance over all held-out stacks, weighted by pairs.
    let at = |reports: &[Report], d: usize| {
        let (mut sum, mut pairs) = (0f64, 0usize);
        for r in reports {
            let (value, n) = r.at_distance(d);
            sum += value as f64 * n as f64;
            pairs += n;
        }
        (if pairs > 0 { sum / pairs as f64 } else { 0.0 }, pairs)
    };
    let (variance_before, variance_after) = (mean_variance(&before), mean_variance(&after));
    println!("held out ({} stack(s)), target encoder, before -> after training:", after.len());
    println!("  variance across positions  {variance_before:.4} -> {variance_after:.4}");
    let shortest = after.iter().filter_map(|r| r.slices.last().copied()).min().unwrap_or(0);
    let far = shortest * 2 / 3 / c.tubelet * c.tubelet;
    for d in [c.tubelet, c.tubelet * 4, c.tubelet * 16, far] {
        let (b, pairs) = at(&before, d);
        let (a, _) = at(&after, d);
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
        if variance_after > 1e-4 { "not collapsed" } else { "COLLAPSED" }
    );
    if let Some(path) = &options.map {
        after[0].write_png(path)?;
    }
    if let Some(path) = &options.save {
        save(path, &target, options.steps, last_loss)?;
        println!("saved       target encoder to {path}");
    }
    Ok(())
}

/// The patients of `--also folder`: scans of another collection that
/// train along with the corpus's training patients. Each is brought to the
/// corpus's slice step as a test patient of `probe --test` is; the ones
/// that cannot be, or whose grid is not the corpus's, are named and left
/// out. A name the corpus already has is an error.
pub(crate) fn also_patients(
    options: &mut Options,
    c: &MiniConfig,
    step_mm: f64,
    grid: (usize, usize),
    taken: &[String],
    large: Option<usize>,
) -> Result<Vec<(std::path::PathBuf, Patient)>, String> {
    let Some(root) = options.also.clone() else {
        return Ok(Vec::new());
    };
    options.regrid = Some(step_mm);
    // Several folders, separated by commas.
    let mut folders = Vec::new();
    for one in root.split(',') {
        folders.extend(patient_folders(one)?);
    }
    let started = Instant::now();
    let mut kept = Vec::new();
    let mut skipped = Vec::new();
    for folder in folders {
        let name = folder.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
        if taken.contains(&name) {
            return Err(format!("{name} is in the corpus and in {root}"));
        }
        match load_patient(&folder, options, c, large) {
            Ok(p) if p.grid != grid => skipped.push(format!("{name}: grid {} x {} differs from the corpus", p.grid.0, p.grid.1)),
            Ok(p) if (p.step - step_mm).abs() > 0.1 * step_mm => skipped.push(format!("{name}: slice step {} mm", p.step)),
            Ok(p) => kept.push((folder, p)),
            Err(why) => skipped.push(format!("{name}: {why}")),
        }
    }
    println!(
        "also        {} patients of {root} train along, slices averaged to {step_mm} mm, of {} folders, loaded in {:.1} s",
        kept.len(),
        kept.len() + skipped.len(),
        started.elapsed().as_secs_f64()
    );
    for why in &skipped {
        println!("  skipped   {why}");
    }
    options.regrid = None;
    Ok(kept)
}

#[cfg(test)]
mod regrid_tests {
    use super::average_slices;

    #[test]
    fn three_thin_slices_average_to_one() {
        // Planes of two values; slices 0..7 hold their index.
        let data: Vec<f32> = (0..7).flat_map(|i| [i as f32, 10.0 * i as f32]).collect();
        let (out, depth) = average_slices(&data, 2, 3.0);
        assert_eq!(depth, 2);
        assert_eq!(out, vec![1.0, 10.0, 4.0, 40.0]);
    }

    #[test]
    fn a_slice_partly_inside_counts_by_the_part() {
        // Slices of 1.25 mm to 3 mm: 2.4 slices each.
        let data: Vec<f32> = (0..5).map(|i| i as f32).collect();
        let (out, depth) = average_slices(&data, 1, 2.4);
        assert_eq!(depth, 2);
        // 0, 1 whole and 0.4 of 2; then 0.6 of 2, 3 whole, 0.8 of 4.
        assert!((out[0] - (0.0 + 1.0 + 0.4 * 2.0) / 2.4).abs() < 1e-6);
        assert!((out[1] - (0.6 * 2.0 + 3.0 + 0.8 * 4.0) / 2.4).abs() < 1e-6);
    }
}
