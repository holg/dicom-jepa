//! Two checks of a saved MiniJepa3D encoder on a corpus, each against the
//! same architecture at random initialisation.
//!
//! * `align`: no labels. Every clip of one held-out patient is matched to
//!   its nearest clip (cosine) in another held-out patient; if the encoder
//!   has learnt anatomy, the match sits at a similar relative height in the
//!   scan.
//! * `probe`: a linear probe. Each clip is labelled by whether the tumour
//!   segmentation touches it; logistic regression is fitted on the training
//!   patients' frozen embeddings and scored by AUROC on the held-out ones.
//!
//! One embedding per clip: the mean over all its tokens.

use crate::mini::{load_encoder, patchify, positions, Encoder, MiniConfig, Rng};
use crate::model;
use crate::train::{common, corpus_patients, load_patient, patient_folders, split, Patient};
use crate::volume::tubelets;
use crate::{device, weights, Options, MEAN, STD};
use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use std::ops::Range;
use std::time::Instant;

struct Mini {
    encoder: Encoder,
    c: MiniConfig,
    stats: (f32, f32),
    pos: Tensor<3>,
    device: Device,
}

impl Mini {
    fn new(encoder: Encoder, c: MiniConfig, stats: (f32, f32), device: &Device) -> Mini {
        Mini { encoder, c, stats, pos: positions(&c, c.width, device), device: device.clone() }
    }

    /// One embedding per clip of `data` (`depth * image^2` values).
    fn clips(&self, data: &[f32], cuts: &[Range<usize>]) -> Result<Vec<Vec<f32>>, String> {
        let c = &self.c;
        let frame = c.image * c.image;
        let mut out = Vec::with_capacity(cuts.len());
        for batch in cuts.chunks(16) {
            let mut patches = Vec::with_capacity(batch.len() * c.tokens() * c.patch_len());
            for cut in batch {
                patchify(&data[cut.start * frame..cut.end * frame], c, self.stats.0, self.stats.1, &mut patches);
            }
            let input = Tensor::<3>::from_data(
                TensorData::new(patches, [batch.len(), c.tokens(), c.patch_len()]),
                &self.device,
            );
            let pooled = self.encoder.forward(input, self.pos.clone(), None, c.heads).mean_dim(1);
            let values: Vec<f32> = pooled.into_data().try_to_vec().map_err(|e| format!("{e:?}"))?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err("the encoder produced NaN or infinite values".into());
            }
            out.extend(values.chunks_exact(c.width).map(<[f32]>::to_vec));
        }
        Ok(out)
    }
}

/// The saved encoder and an untrained one of the same shape.
fn encoders(options: &Options, device: &Device) -> Result<(Mini, Mini, crate::mini::Saved), String> {
    let path = options.mini.as_deref().ok_or("--mini encoder.safetensors is needed (written by train --save)")?;
    let (encoder, saved) = load_encoder(path, device)?;
    device.seed(options.seed);
    let random = Encoder::new(&saved.config, device).no_grad();
    println!(
        "encoder     {path}: {} blocks of {}, {} x {} x {} tubelets, window {}/{} HU",
        saved.config.depth,
        saved.config.width,
        saved.config.frames,
        saved.config.image,
        saved.config.image,
        saved.window.center,
        saved.window.width
    );
    Ok((
        Mini::new(random, saved.config, saved.stats, device),
        Mini::new(encoder, saved.config, saved.stats, device),
        saved,
    ))
}

/// Relative height of a clip's centre in its scan, `0..=1`.
fn height(cut: &Range<usize>, depth: usize) -> f64 {
    (cut.start + cut.end) as f64 / 2.0 / depth as f64
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Ranks with ties sharing their mean rank.
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
    let mut out = vec![0.0; values.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && values[order[j + 1]] == values[order[i]] {
            j += 1;
        }
        for k in i..=j {
            out[order[k]] = (i + j) as f64 / 2.0 + 1.0;
        }
        i = j + 1;
    }
    out
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    if va <= 0.0 || vb <= 0.0 {
        0.0
    } else {
        cov / (va * vb).sqrt()
    }
}

fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&ranks(a), &ranks(b))
}

/// Area under the ROC curve: the chance that a positive scores above a
/// negative, ties counting half.
fn auroc(scores: &[f64], labels: &[bool]) -> f64 {
    let positives = labels.iter().filter(|l| **l).count();
    let negatives = labels.len() - positives;
    if positives == 0 || negatives == 0 {
        return f64::NAN;
    }
    let ranks = ranks(scores);
    let sum: f64 = ranks.iter().zip(labels).filter(|(_, l)| **l).map(|(r, _)| r).sum();
    (sum - positives as f64 * (positives as f64 + 1.0) / 2.0) / (positives as f64 * negatives as f64)
}

/// What the nearest-neighbour matching between patients gives.
struct Alignment {
    median_error: f64,
    within_10: f64,
    spearman: f64,
    chance_error: f64,
    queries: usize,
}

/// `patients[p]` holds (relative height, embedding) per clip.
fn alignment(patients: &[Vec<(f64, Vec<f32>)>], rng: &mut Rng) -> Alignment {
    // Centre on the mean over all clips, then compare by cosine.
    let width = patients[0][0].1.len();
    let count: usize = patients.iter().map(Vec::len).sum();
    let mut mean = vec![0f64; width];
    for (_, e) in patients.iter().flatten() {
        for (m, v) in mean.iter_mut().zip(e) {
            *m += *v as f64 / count as f64;
        }
    }
    let unit: Vec<Vec<(f64, Vec<f64>)>> = patients
        .iter()
        .map(|clips| {
            clips
                .iter()
                .map(|(h, e)| {
                    let centred: Vec<f64> = e.iter().zip(&mean).map(|(v, m)| *v as f64 - m).collect();
                    let norm = centred.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                    (*h, centred.into_iter().map(|v| v / norm).collect())
                })
                .collect()
        })
        .collect();
    let (mut errors, mut chance, mut correlations) = (Vec::new(), Vec::new(), Vec::new());
    for (a, queries) in unit.iter().enumerate() {
        for (b, candidates) in unit.iter().enumerate() {
            if a == b {
                continue;
            }
            let mut matched = Vec::with_capacity(queries.len());
            for (h, q) in queries {
                let best = candidates
                    .iter()
                    .map(|(hb, e)| (q.iter().zip(e).map(|(x, y)| x * y).sum::<f64>(), *hb))
                    .max_by(|x, y| x.0.total_cmp(&y.0))
                    .map(|(_, hb)| hb)
                    .unwrap_or(0.0);
                matched.push(best);
                errors.push((h - best).abs());
                chance.push((h - candidates[rng.below(candidates.len())].0).abs());
            }
            let heights: Vec<f64> = queries.iter().map(|(h, _)| *h).collect();
            correlations.push(spearman(&heights, &matched));
        }
    }
    Alignment {
        within_10: errors.iter().filter(|e| **e <= 0.1).count() as f64 / errors.len() as f64,
        queries: errors.len(),
        median_error: median(&mut errors),
        chance_error: median(&mut chance),
        spearman: correlations.iter().sum::<f64>() / correlations.len() as f64,
    }
}

pub fn align_command(mut options: Options) -> Result<(), String> {
    let hold_out = options.hold_out.ok_or("align needs --hold-out K, the patients the encoder did not train on")?;
    if hold_out < 2 {
        return Err("align needs at least two held-out patients".into());
    }
    let (device, _) = device();
    let (random, trained, saved) = encoders(&options, &device)?;
    options.window = saved.window;
    let c = saved.config;
    let (patients, step_mm) = corpus_patients(&options, &c)?;
    let (_, held_out) = split(patients, hold_out, |p| p.prepared.label.as_str())?;
    let stride = options.stride.unwrap_or(4);
    println!(
        "clips       {} slices ({:.0} mm) every {stride} slices; one embedding per clip, the mean of its tokens",
        c.frames,
        c.frames as f64 * step_mm
    );
    println!("matching    each clip to its nearest clip (cosine) in every other held-out patient");
    println!("            error = difference in relative height in the scan, 0 % bottom to 100 % top");
    for (name, model) in [("random init", &random), ("trained", &trained)] {
        let mut per_patient = Vec::new();
        for patient in &held_out {
            let cuts = tubelets(patient.prepared.depth, c.frames, stride);
            let embeddings = model.clips(&patient.prepared.data, &cuts)?;
            per_patient.push(
                cuts.iter()
                    .map(|cut| height(cut, patient.prepared.depth))
                    .zip(embeddings)
                    .collect::<Vec<_>>(),
            );
        }
        let a = alignment(&per_patient, &mut Rng(options.seed.max(1) ^ 0x5DEE_CE66));
        println!(
            "{name:<12}median error {:>5.1} %   within 10 %: {:>4.1} % of matches   rank correlation {:+.3}   ({} matches; a random match: {:.1} %)",
            100.0 * a.median_error,
            100.0 * a.within_10,
            a.spearman,
            a.queries,
            100.0 * a.chance_error
        );
    }
    Ok(())
}

/// Logistic regression on standardised features, Adam, L2 penalty. Returns
/// the scores of the training and the test rows.
fn logistic(train: &[Vec<f32>], labels: &[bool], test: &[Vec<f32>]) -> (Vec<f64>, Vec<f64>) {
    let (n, d) = (train.len(), train[0].len());
    let mut mean = vec![0f64; d];
    let mut std = vec![0f64; d];
    for row in train {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += *v as f64 / n as f64;
        }
    }
    for row in train {
        for ((s, m), v) in std.iter_mut().zip(&mean).zip(row) {
            *s += (*v as f64 - m).powi(2) / n as f64;
        }
    }
    let scale = |rows: &[Vec<f32>]| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|row| row.iter().enumerate().map(|(j, v)| (*v as f64 - mean[j]) / std[j].sqrt().max(1e-9)).collect())
            .collect()
    };
    let (x, x_test) = (scale(train), scale(test));
    let score = |w: &[f64], bias: f64, row: &[f64]| bias + w.iter().zip(row).map(|(a, b)| a * b).sum::<f64>();
    let (mut w, mut bias) = (vec![0f64; d], 0f64);
    let (mut m, mut v) = (vec![0f64; d + 1], vec![0f64; d + 1]);
    const L2: f64 = 1e-2;
    const LR: f64 = 0.02;
    for step in 1..=400 {
        let mut grad = vec![0f64; d + 1];
        for (row, label) in x.iter().zip(labels) {
            let p = 1.0 / (1.0 + (-score(&w, bias, row)).exp());
            let delta = (p - if *label { 1.0 } else { 0.0 }) / n as f64;
            for (g, value) in grad.iter_mut().zip(row) {
                *g += delta * value;
            }
            grad[d] += delta;
        }
        for j in 0..d {
            grad[j] += L2 * w[j];
        }
        for j in 0..=d {
            m[j] = 0.9 * m[j] + 0.1 * grad[j];
            v[j] = 0.999 * v[j] + 0.001 * grad[j] * grad[j];
            let update = LR * (m[j] / (1.0 - 0.9f64.powi(step))) / ((v[j] / (1.0 - 0.999f64.powi(step))).sqrt() + 1e-8);
            if j < d {
                w[j] -= update;
            } else {
                bias -= update;
            }
        }
    }
    (
        x.iter().map(|row| score(&w, bias, row)).collect(),
        x_test.iter().map(|row| score(&w, bias, row)).collect(),
    )
}

/// Slice indices of a patient's stack that the tumour segmentation touches.
fn tumour_slices(patient: &Patient) -> Result<Vec<bool>, String> {
    let mut last = "no segmentation file in the folder".to_string();
    for path in &patient.multi_frame {
        let seg = match crate::seg::read(path) {
            Ok(seg) => seg,
            Err(why) => {
                last = why;
                continue;
            }
        };
        let wanted: Vec<u16> = seg
            .segments
            .iter()
            .filter(|(_, label)| {
                let label = label.to_ascii_lowercase();
                label.starts_with("gtv") || label.contains("neoplasm")
            })
            .map(|(number, _)| *number)
            .collect();
        if wanted.is_empty() {
            last = format!(
                "no tumour segment among {:?}",
                seg.segments.iter().map(|(_, l)| l.as_str()).collect::<Vec<_>>()
            );
            continue;
        }
        let mut touched = vec![false; patient.z.len()];
        let (mut frames, mut unmatched) = (0, 0);
        for frame in seg.frames.iter().filter(|f| wanted.contains(&f.segment) && f.voxels > 0) {
            frames += 1;
            let z: f64 = frame.position.iter().zip(&patient.normal).map(|(p, n)| p * n).sum();
            let nearest = patient
                .z
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - z).abs().total_cmp(&(b.1 - z).abs()))
                .filter(|(_, slice)| (*slice - z).abs() <= 0.5 * patient.step + 0.01);
            match nearest {
                Some((index, _)) => touched[index] = true,
                None => unmatched += 1,
            }
        }
        if frames == 0 {
            last = "the tumour segment is empty".into();
            continue;
        }
        if unmatched * 2 > frames {
            last = format!("{unmatched} of {frames} tumour frames lie on no slice of the stack");
            continue;
        }
        return Ok(touched);
    }
    Err(last)
}

/// One patient's clips: label, and one feature vector per feature set.
struct Probed {
    labels: Vec<bool>,
    features: Vec<Vec<Vec<f32>>>,
}

pub fn probe_command(mut options: Options) -> Result<(), String> {
    let hold_out = options.hold_out.ok_or("probe needs --hold-out K, the patients the encoder did not train on")?;
    let (device, backend) = device();
    let (random, trained, saved) = encoders(&options, &device)?;
    options.window = saved.window;
    let c = saved.config;
    let vjepa = match &options.vjepa {
        Some(path) => {
            let mut checkpoint = weights::Checkpoint::open(path)
                .map_err(|e| format!("{e}\n(fetch the weights with scripts/fetch-weights.sh)"))?;
            Some(model::Encoder::load(&mut checkpoint, model::Config::VIT_L_256, &device)?)
        }
        None => None,
    };
    let large = model::Config::VIT_L_256.image;
    let mut names = vec!["relative height", "MiniJepa3D, random init", "MiniJepa3D, trained"];
    if vjepa.is_some() {
        names.push("V-JEPA 2 ViT-L, frozen");
    }
    let stride = options.stride.unwrap_or(8);

    let folders = patient_folders(&options.study)?;
    let started = Instant::now();
    let mut usable = Vec::new();
    let mut skipped = Vec::new();
    for folder in &folders {
        let name = folder.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
        let result = (|| -> Result<(Patient, Probed), String> {
            let mut patient = load_patient(folder, &options, &c, vjepa.as_ref().map(|_| large))?;
            let touched = tumour_slices(&patient)?;
            let depth = patient.prepared.depth;
            let cuts = tubelets(depth, c.frames, stride);
            let labels: Vec<bool> = cuts.iter().map(|cut| touched[cut.clone()].iter().any(|t| *t)).collect();
            let mut features = vec![
                cuts.iter()
                    .map(|cut| {
                        let h = height(cut, depth) as f32;
                        vec![h, h * h]
                    })
                    .collect::<Vec<_>>(),
                random.clips(&patient.prepared.data, &cuts)?,
                trained.clips(&patient.prepared.data, &cuts)?,
            ];
            if let (Some(encoder), Some(data)) = (&vjepa, patient.large.take()) {
                let frame = large * large;
                let mut rows = Vec::with_capacity(cuts.len());
                for cut in &cuts {
                    let out = encoder.forward(&data[cut.start * frame..cut.end * frame], c.frames, MEAN, STD, options.head_chunk);
                    let [tokens, width] = out.dims();
                    let pooled: Vec<f32> = out
                        .mean_dim(0)
                        .reshape([width])
                        .into_data()
                        .try_to_vec()
                        .map_err(|e| format!("{e:?}"))?;
                    if tokens == 0 || pooled.iter().any(|v| !v.is_finite()) {
                        return Err("V-JEPA 2 produced NaN or infinite values".into());
                    }
                    rows.push(pooled);
                }
                features.push(rows);
            }
            Ok((patient, Probed { labels, features }))
        })();
        match result {
            Ok(found) => usable.push(found),
            Err(why) => skipped.push(format!("{name}: {why}")),
        }
    }
    let (kept, step_mm) = common(usable, &mut skipped).map_err(|e| format!("{}: {e}", options.study))?;
    println!(
        "corpus      {} patients with a tumour segmentation of {} folders, on {backend}, {:.0} s",
        kept.len(),
        folders.len(),
        started.elapsed().as_secs_f64()
    );
    for why in &skipped {
        println!("  skipped   {why}");
    }
    let (training, held_out) = split(kept, hold_out, |p| p.0.prepared.label.as_str())?;
    let labels = |set: &[(Patient, Probed)]| -> Vec<bool> { set.iter().flat_map(|p| p.1.labels.iter().copied()).collect() };
    let (train_labels, test_labels) = (labels(&training), labels(&held_out));
    let share = |l: &[bool]| 100.0 * l.iter().filter(|x| **x).count() as f64 / l.len().max(1) as f64;
    println!(
        "clips       {} slices ({:.0} mm) every {stride} slices; label: the tumour segmentation touches the clip",
        c.frames,
        c.frames as f64 * step_mm
    );
    println!(
        "            train {} clips, {:.0} % with tumour; held out {} clips, {:.0} % with tumour",
        train_labels.len(),
        share(&train_labels),
        test_labels.len(),
        share(&test_labels)
    );
    println!("probe       logistic regression on one mean-pooled embedding per clip; AUROC");
    println!("  {:<28}{:>6}{:>10}{:>11}", "features", "width", "train", "held out");
    for (index, name) in names.iter().enumerate() {
        let rows = |set: &[(Patient, Probed)]| -> Vec<Vec<f32>> {
            set.iter().flat_map(|p| p.1.features[index].iter().cloned()).collect()
        };
        let (x, x_test) = (rows(&training), rows(&held_out));
        let (train_scores, test_scores) = logistic(&x, &train_labels, &x_test);
        println!(
            "  {name:<28}{:>6}{:>10.3}{:>11.3}",
            x[0].len(),
            auroc(&train_scores, &train_labels),
            auroc(&test_scores, &test_labels)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auroc_and_rank_correlation() {
        let labels = [false, false, true, true];
        assert_eq!(auroc(&[0.1, 0.2, 0.8, 0.9], &labels), 1.0);
        assert_eq!(auroc(&[0.9, 0.8, 0.2, 0.1], &labels), 0.0);
        assert_eq!(auroc(&[0.5, 0.5, 0.5, 0.5], &labels), 0.5);
        assert!((auroc(&[0.1, 0.8, 0.2, 0.9], &labels) - 0.75).abs() < 1e-12);
        assert!((spearman(&[1.0, 2.0, 3.0], &[10.0, 100.0, 1000.0]) - 1.0).abs() < 1e-12);
        assert!((spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
    }

    #[test]
    fn logistic_separates_a_separable_set() {
        let x: Vec<Vec<f32>> = (0..40).map(|i| vec![i as f32, (i % 3) as f32]).collect();
        let y: Vec<bool> = (0..40).map(|i| i >= 20).collect();
        let (train, test) = logistic(&x, &y, &[vec![2.0, 0.0], vec![35.0, 1.0]]);
        assert_eq!(auroc(&train, &y), 1.0);
        assert!(test[0] < 0.0 && test[1] > 0.0);
    }

    #[test]
    fn matching_by_height_is_found() {
        // Embeddings that encode height exactly, in two patients with
        // different numbers of clips.
        let patient = |n: usize| -> Vec<(f64, Vec<f32>)> {
            (0..n)
                .map(|i| {
                    let h = i as f64 / (n - 1) as f64;
                    (h, vec![(h * 3.0).cos() as f32, (h * 3.0).sin() as f32, 0.0])
                })
                .collect()
        };
        let a = alignment(&[patient(21), patient(11)], &mut Rng(7));
        assert!(a.median_error <= 0.05, "{}", a.median_error);
        assert!(a.spearman > 0.99);
        assert!(a.chance_error > a.median_error);
    }
}
