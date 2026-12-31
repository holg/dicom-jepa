//! Two checks of a saved MiniJepa3D encoder on a corpus, each against the
//! same architecture at random initialisation.
//!
//! * `align`: no labels. Every clip of one held-out patient is matched to
//!   its nearest clip (cosine) in another held-out patient; if the encoder
//!   has learnt anatomy, the match sits at a similar place in the body.
//!   Place is measured twice: as relative height in the scan, and in mm
//!   below the top of the lungs.
//! * `probe`: linear probes for the tumour segmentation, on clips (does the
//!   tumour touch this clip?) and on tokens (does it fill this token?).
//!
//! The probe protocol: logistic regression; features standardised on the
//! rows it is fitted on; the L2 penalty chosen by cross-validation over
//! folds of whole training patients; scores on the held-out patients with
//! intervals from resampling whole patients. Nothing is chosen on the
//! held-out patients.

use crate::mini::{load_encoder, patchify, positions, Encoder, MiniConfig, Rng};
use crate::model;
use crate::train::{corpus_patients, load_patient, patient_folders, split, Patient, FINE, GRID};
use crate::volume::tubelets;
use crate::{device, weights, Options, MEAN, STD};
use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

pub(crate) struct Mini {
    encoder: Encoder,
    pub(crate) c: MiniConfig,
    stats: Vec<(f32, f32)>,
    pos: Tensor<3>,
    device: Device,
}

impl Mini {
    pub(crate) fn new(encoder: Encoder, c: MiniConfig, stats: Vec<(f32, f32)>, device: &Device) -> Mini {
        Mini { encoder, c, stats, pos: positions(&c, c.width, device), device: device.clone() }
    }

    /// Every token of every clip of `data` (`depth * image^2` values):
    /// `clips * tokens * width` values.
    pub(crate) fn tokens(&self, data: &[f32], cuts: &[Range<usize>]) -> Result<Vec<f32>, String> {
        let c = &self.c;
        let frame = c.frame_len();
        let mut out = Vec::with_capacity(cuts.len() * c.tokens() * c.width);
        for batch in cuts.chunks(16) {
            let mut patches = Vec::with_capacity(batch.len() * c.tokens() * c.patch_len());
            for cut in batch {
                patchify(&data[cut.start * frame..cut.end * frame], c, &self.stats, &mut patches);
            }
            let input = Tensor::<3>::from_data(
                TensorData::new(patches, [batch.len(), c.tokens(), c.patch_len()]),
                &self.device,
            );
            let values: Vec<f32> = self
                .encoder
                .forward(input, self.pos.clone(), None, c.heads)
                .into_data()
                .try_to_vec()
                .map_err(|e| format!("{e:?}"))?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err("the encoder produced NaN or infinite values".into());
            }
            out.extend(values);
        }
        Ok(out)
    }
}

/// The mean of each run of `count` rows of `width` values.
pub(crate) fn pooled(tokens: &[f32], count: usize, width: usize) -> Vec<Vec<f32>> {
    tokens
        .chunks_exact(count * width)
        .map(|clip| {
            let mut mean = vec![0f32; width];
            for token in clip.chunks_exact(width) {
                for (m, v) in mean.iter_mut().zip(token) {
                    *m += v / count as f32;
                }
            }
            mean
        })
        .collect()
}

/// The saved encoder and an untrained one of the same shape.
fn encoders(options: &Options, device: &Device) -> Result<(Mini, Mini, crate::mini::Saved), String> {
    let path = options.mini.as_deref().ok_or("--mini encoder.safetensors is needed (written by train --save)")?;
    let (encoder, saved) = load_encoder(path, device)?;
    device.seed(options.seed);
    let random = Encoder::new(&saved.config, device).no_grad();
    println!(
        "encoder     {path}: {} blocks of {}, {} x {} x {} tubelets, {} channel(s): {}",
        saved.config.depth,
        saved.config.width,
        saved.config.frames,
        saved.config.image,
        saved.config.image,
        saved.windows.len(),
        saved.windows.iter().map(|w| format!("window {}/{} HU", w.center, w.width)).collect::<Vec<_>>().join(", ")
    );
    Ok((
        Mini::new(random, saved.config, saved.stats.clone(), device),
        Mini::new(encoder, saved.config, saved.stats.clone(), device),
        saved.clone(),
    ))
}

/// Relative height of a clip's centre in its scan, `0..=1`.
fn height(cut: &Range<usize>, depth: usize) -> f64 {
    (cut.start + cut.end) as f64 / 2.0 / depth as f64
}

/// The slices that show lung: the longest run in which the area of
/// lung-like voxels rises clearly above what every slice of the scan has.
/// Table, padding and skin give each slice a constant such area (some
/// 200 cm2 in NSCLC-Radiomics), so the smallest value of the scan is
/// taken as that background and the lungs must add 40 % of their largest
/// addition to it.
pub(crate) fn lung_range(patient: &Patient) -> Option<Range<usize>> {
    let largest = patient.lung_area.iter().copied().fold(0f32, f32::max);
    let background = patient.lung_area.iter().copied().fold(f32::INFINITY, f32::min);
    if largest - background < 5000.0 {
        return None;
    }
    let min_area = background + 0.4 * (largest - background);
    let mut best: Option<Range<usize>> = None;
    let mut start = None;
    for (z, area) in patient.lung_area.iter().copied().chain([0.0]).enumerate() {
        match (start, area >= min_area) {
            (None, true) => start = Some(z),
            (Some(s), false) => {
                if best.as_ref().is_none_or(|b| z - s > b.len()) {
                    best = Some(s..z);
                }
                start = None;
            }
            _ => {}
        }
    }
    best.filter(|b| b.len() >= 8)
}

/// How far the centre of `cut` lies below the top of the lungs, in mm
/// (negative above it).
fn below_apex(patient: &Patient, lungs: &Range<usize>, cut: &Range<usize>) -> f64 {
    // The slice normal points to the head or to the feet.
    let up = if patient.normal[2] >= 0.0 { 1.0 } else { -1.0 };
    let (a, b) = (patient.z[lungs.start] * up, patient.z[lungs.end - 1] * up);
    let centre = (patient.z[cut.start] + patient.z[cut.end - 1]) / 2.0 * up;
    a.max(b) - centre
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

/// Concordant (positive above negative, ties half) and all
/// positive-negative pairs.
fn pairs(scores: &[f64], labels: &[bool]) -> (f64, f64) {
    let positives = labels.iter().filter(|l| **l).count() as f64;
    let negatives = labels.len() as f64 - positives;
    if positives == 0.0 || negatives == 0.0 {
        return (0.0, 0.0);
    }
    let ranks = ranks(scores);
    let sum: f64 = ranks.iter().zip(labels).filter(|(_, l)| **l).map(|(r, _)| r).sum();
    (sum - positives * (positives + 1.0) / 2.0, positives * negatives)
}

/// Area under the ROC curve: the chance that a positive scores above a
/// negative.
pub(crate) fn auroc(scores: &[f64], labels: &[bool]) -> f64 {
    let (concordant, all) = pairs(scores, labels);
    if all == 0.0 {
        f64::NAN
    } else {
        concordant / all
    }
}

/// What the nearest-neighbour matching between patients gives.
struct Alignment {
    median_error: f64,
    within: f64,
    spearman: f64,
    chance_error: f64,
    queries: usize,
}

/// `patients[p]` holds (place, embedding) per clip; a match is good when
/// the places differ by at most `tolerance`.
fn alignment(patients: &[Vec<(f64, Vec<f32>)>], tolerance: f64, rng: &mut Rng) -> Alignment {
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
        within: errors.iter().filter(|e| **e <= tolerance).count() as f64 / errors.len() as f64,
        queries: errors.len(),
        median_error: median(&mut errors),
        chance_error: median(&mut chance),
        spearman: correlations.iter().sum::<f64>() / correlations.len() as f64,
    }
}

/// V-JEPA 2 as `--vjepa` names it, with the adapters of `--vjepa-lora`
/// folded into its weights. The adapters decide the input windows.
/// A large frozen encoder beside MiniJepa3D: V-JEPA 2 or 2.1, or CT-FM.
pub(crate) enum Big {
    Vjepa(model::Encoder),
    CtFm(crate::ctfm::Encoder),
}

impl Big {
    pub(crate) fn family(&self) -> &'static str {
        match self {
            Big::Vjepa(e) => e.family(),
            Big::CtFm(_) => "CT-FM",
        }
    }

    /// Pixels per image side of its input.
    pub(crate) fn image(&self) -> usize {
        match self {
            Big::Vjepa(e) => e.config.image,
            Big::CtFm(_) => 512,
        }
    }

    /// Width of one row of [`Big::tokens`].
    pub(crate) fn wide(&self) -> usize {
        match self {
            Big::Vjepa(e) => e.config.hidden,
            Big::CtFm(_) => crate::ctfm::WIDE,
        }
    }

    /// The columns of a clip's mean row used to match clips: all of
    /// V-JEPA's; of CT-FM the deepest level, its documented embedding.
    fn matching(&self) -> Range<usize> {
        match self {
            Big::Vjepa(e) => 0..e.config.hidden,
            Big::CtFm(_) => crate::ctfm::WIDE - crate::ctfm::DEEP[2]..crate::ctfm::WIDE,
        }
    }

    /// One row per brick of one clip on the fine grid (`layers * FINE *
    /// FINE`, bricks of `frames / layers` slices): V-JEPA's own tokens, or
    /// CT-FM pooled onto them. `head_first` says the clip's slices run
    /// from the head down, which CT-FM is given reversed.
    pub(crate) fn tokens(&self, data: &[f32], frames: usize, layers: usize, head_chunk: usize, head_first: bool) -> Result<Vec<f32>, String> {
        let values = match self {
            Big::Vjepa(encoder) => {
                let own: Vec<f32> = encoder.forward(data, frames, MEAN, STD, head_chunk).into_data().try_to_vec().map_err(|e| format!("{e:?}"))?;
                // At 384 pixels its 24 x 24 tokens per layer are averaged by area onto the bricks.
                match encoder.config.grid() {
                    FINE => own,
                    grid => area_pooled(&own, grid, FINE, encoder.config.hidden),
                }
            }
            Big::CtFm(encoder) => {
                let side = self.image();
                let per_layer = FINE * FINE * crate::ctfm::WIDE;
                let reversed = |rows: &[f32], size: usize| -> Vec<f32> { rows.chunks_exact(size).rev().flatten().copied().collect() };
                match head_first {
                    true => reversed(&encoder.bricks(&reversed(data, side * side), [frames, side, side], frames / layers, FINE)?, per_layer),
                    false => encoder.bricks(data, [frames, side, side], frames / layers, FINE)?,
                }
            }
        };
        match values.iter().all(|v| v.is_finite()) {
            true => Ok(values),
            false => Err(format!("{} produced NaN or infinite values", self.family())),
        }
    }
}

/// The key of a patient's tumour volume in `patients.tsv`.
pub(crate) const TUMOUR_ML: &str = "tumour volume, ml";

/// The mean of `rows` (`width` values each) with one weight per row; none
/// if the weights are all zero.
fn weighted_mean(rows: &[f32], width: usize, weights: &[f32]) -> Option<Vec<f32>> {
    let total: f64 = weights.iter().map(|w| *w as f64).sum();
    if total <= 0.0 {
        return None;
    }
    let mut mean = vec![0f64; width];
    for (row, weight) in rows.chunks_exact(width).zip(weights).filter(|(_, w)| **w > 0.0) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += *v as f64 * *weight as f64 / total;
        }
    }
    Some(mean.iter().map(|m| *m as f32).collect())
}

/// Rows on the fine grid (`layers * FINE * FINE` of `width`) averaged onto

/// the MiniJepa3D token grid: 2 x 2 bricks in plane become one token.
pub(crate) fn halved(rows: &[f32], width: usize) -> Vec<f32> {
    let layers = rows.len() / (FINE * FINE * width);
    let mut out = vec![0f32; layers * GRID * GRID * width];
    for (brick, row) in rows.chunks_exact(width).enumerate() {
        let (layer, r, c) = (brick / (FINE * FINE), brick / FINE % FINE, brick % FINE);
        let to = ((layer * GRID + r / 2) * GRID + c / 2) * width;
        for (sum, value) in out[to..to + width].iter_mut().zip(row) {
            *sum += value / 4.0;
        }
    }
    out
}

/// Rows on a `from x from` grid per layer (`width` values each) averaged by
/// area onto a `to x to` grid over the same square: each new cell is the
/// mean of the old cells under it, weighted by the area they share.
pub(crate) fn area_pooled(rows: &[f32], from: usize, to: usize, width: usize) -> Vec<f32> {
    let layers = rows.len() / (from * from * width);
    // Per new cell along one side: the old cells it covers and the share of it each fills.
    let ratio = from as f64 / to as f64;
    let shares: Vec<Vec<(usize, f32)>> = (0..to)
        .map(|t| {
            let (lo, hi) = (t as f64 * ratio, (t + 1) as f64 * ratio);
            (lo.floor() as usize..(hi.ceil() as usize).min(from))
                .map(|i| (i, (((i + 1) as f64).min(hi) - (i as f64).max(lo)) / ratio))
                .filter(|(_, share)| *share > 1e-9)
                .map(|(i, share)| (i, share as f32))
                .collect()
        })
        .collect();
    let mut out = vec![0f32; layers * to * to * width];
    for layer in 0..layers {
        for r in 0..to {
            for c in 0..to {
                let at = ((layer * to + r) * to + c) * width;
                for (i, wr) in &shares[r] {
                    for (j, wc) in &shares[c] {
                        let source = ((layer * from + i) * from + j) * width;
                        for k in 0..width {
                            out[at + k] += wr * wc * rows[source + k];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Whether the stack's slices run from the head towards the feet.
fn head_first(patient: &Patient) -> bool {
    let up = if patient.normal[2] >= 0.0 { 1.0 } else { -1.0 };
    patient.z.len() > 1 && (patient.z[patient.z.len() - 1] - patient.z[0]) * up < 0.0
}

pub(crate) fn vjepa_encoder(options: &mut Options, device: &Device) -> Result<Option<Big>, String> {
    if let Some(path) = options.ctfm.clone() {
        if options.vjepa.is_some() || options.vjepa_lora.is_some() {
            return Err("--ctfm and --vjepa are one column: give one of them".into());
        }
        let mut checkpoint =
            weights::Checkpoint::open(&path).map_err(|e| format!("{e}\n(fetch the weights with scripts/fetch-weights.sh ct-fm)"))?;
        options.vjepa_windows = vec![crate::ctfm::WINDOW];
        return Ok(Some(Big::CtFm(crate::ctfm::Encoder::load(&mut checkpoint, device)?)));
    }
    let Some(path) = options.vjepa.clone() else {
        return match options.vjepa_lora {
            Some(_) => Err("--vjepa-lora needs --vjepa, the weights the adapters belong to".into()),
            None => Ok(None),
        };
    };
    let mut checkpoint =
        weights::Checkpoint::open(&path).map_err(|e| format!("{e}\n(fetch the weights with scripts/fetch-weights.sh)"))?;
    if options.vjepa_size != 256 && options.vjepa_lora.is_some() {
        return Err("the adapters were trained at 256 pixels: --vjepa-size does not go with --vjepa-lora".into());
    }
    let config = model::Config { image: options.vjepa_size, ..model::Config::VIT_L_256 };
    let mut encoder = model::Encoder::load(&mut checkpoint, config, device)?;
    if let Some(lora) = options.vjepa_lora.clone() {
        match crate::adapt::merge(&mut encoder, &lora, device)?.as_slice() {
            [one] => {
                options.window = *one;
                options.vjepa_windows.clear();
            }
            three => options.vjepa_windows = three.to_vec(),
        }
        println!("V-JEPA 2    adapters from {lora}");
    }
    Ok(Some(Big::Vjepa(encoder)))
}

/// What frozen V-JEPA 2 is given as its three colour channels.
pub(crate) fn vjepa_input(options: &Options) -> String {
    if options.ctfm.is_some() {
        return "HU from -1024 to 2048 as 0..1, one channel, 512 x 512 per slice, slices from the feet up".into();
    }
    let name = |w: &crate::volume::Window| format!("{}/{}", w.center, w.width);
    let size = match options.vjepa_size {
        256 => String::new(),
        size => format!("; {size} x {size} pixels, its {} x {} tokens per slice pair averaged by area onto {FINE} x {FINE}", size / 16, size / 16),
    };
    let windows = match options.vjepa_windows.as_slice() {
        [] => format!("window {} copied to the three colour channels", name(&options.window)),
        windows => format!("windows {} as the three colour channels", windows.iter().map(name).collect::<Vec<_>>().join(", ")),
    };
    format!("{windows}{size}")
}

pub fn align_command(mut options: Options) -> Result<(), String> {
    let hold_out = options.hold_out.ok_or("align needs --hold-out K, the patients the encoder did not train on")?;
    if hold_out < 2 {
        return Err("align needs at least two held-out patients".into());
    }
    let (device, _) = device();
    let (random, trained, saved) = encoders(&options, &device)?;
    options.windows = saved.windows.clone();
    let c = saved.config;
    let (patients, step_mm) = corpus_patients(&options, &c)?;
    let (_, held_out) = split(patients, hold_out, |p| p.prepared.label.as_str())?;
    let stride = options.stride.unwrap_or(4);
    let lungs: Vec<Option<Range<usize>>> = held_out.iter().map(lung_range).collect();
    let extents: Vec<String> = held_out
        .iter()
        .zip(&lungs)
        .filter_map(|(p, l)| l.as_ref().map(|l| format!("{:.0}", l.len() as f64 * p.step)))
        .collect();
    println!(
        "clips       {} slices ({:.0} mm) every {stride} slices; one embedding per clip, the mean of its tokens",
        c.frames,
        c.frames as f64 * step_mm
    );
    println!("matching    each clip to its nearest clip (cosine) in every other held-out patient");
    println!(
        "lungs       found in {} of {} held-out patients; extent in mm: {}",
        extents.len(),
        held_out.len(),
        extents.join(" ")
    );
    // Frozen V-JEPA 2 on the same clips, from the soft-tissue window at its
    // own image size; one embedding per clip, the mean of its tokens.
    let encoder = vjepa_encoder(&mut options, &device)?;
    let family = encoder.as_ref().map_or("V-JEPA 2", |e| e.family());
    let vjepa: Option<Vec<Vec<Vec<f32>>>> = match encoder {
        Some(encoder) => {
            let (image, columns) = (encoder.image(), encoder.matching());
            let folders = patient_folders(&options.study)?;
            let frame = image * image * options.vjepa_windows.len().max(1);
            let mut all = Vec::new();
            for patient in &held_out {
                let name = patient.prepared.label.as_str();
                let folder = folders
                    .iter()
                    .find(|f| f.file_name().and_then(|n| n.to_str()) == Some(name))
                    .ok_or_else(|| format!("{name}: folder not found again"))?;
                let mut loaded = load_patient(folder, &options, &c, Some(image))?;
                let head_first = head_first(&loaded);
                let data = loaded.large.take().ok_or_else(|| format!("{name}: no stack at {image} pixels"))?;
                let mut embeddings = Vec::new();
                for cut in tubelets(patient.prepared.depth, c.frames, stride) {
                    let rows =
                        encoder.tokens(&data[cut.start * frame..cut.end * frame], c.frames, c.grid().0, options.head_chunk, head_first)?;
                    let mean = pooled(&rows, rows.len() / encoder.wide(), encoder.wide()).remove(0);
                    embeddings.push(mean[columns.clone()].to_vec());
                }
                all.push(embeddings);
            }
            Some(all)
        }
        None => None,
    };
    let mut models = vec![("random init", Some(&random)), ("trained", Some(&trained))];
    if vjepa.is_some() {
        println!("{family:<11} input: {}", vjepa_input(&options));
        models.push((family, None));
    }
    for (name, model) in models {
        let (mut by_height, mut by_apex) = (Vec::new(), Vec::new());
        for (index, (patient, lungs)) in held_out.iter().zip(&lungs).enumerate() {
            let depth = patient.prepared.depth;
            let cuts = tubelets(depth, c.frames, stride);
            let embeddings = match (model, &vjepa) {
                (Some(model), _) => pooled(&model.tokens(&patient.prepared.data, &cuts)?, c.tokens(), c.width),
                (None, Some(all)) => all[index].clone(),
                (None, None) => unreachable!(),
            };
            by_height.push(cuts.iter().map(|cut| height(cut, depth)).zip(embeddings.iter().cloned()).collect::<Vec<_>>());
            if let Some(lungs) = lungs {
                by_apex.push(cuts.iter().map(|cut| below_apex(patient, lungs, cut)).zip(embeddings).collect::<Vec<_>>());
            }
        }
        let seed = options.seed.max(1) ^ 0x5DEE_CE66;
        let a = alignment(&by_height, 0.1, &mut Rng(seed));
        println!(
            "{name:<12}relative height: median error {:>5.1} %, within 10 %: {:>4.1} %, rank correlation {:+.3} ({} matches; random match {:.1} %)",
            100.0 * a.median_error,
            100.0 * a.within,
            a.spearman,
            a.queries,
            100.0 * a.chance_error
        );
        if by_apex.len() >= 2 {
            let a = alignment(&by_apex, 30.0, &mut Rng(seed));
            println!(
                "{name:<12}mm below lung top: median error {:>5.1} mm, within 30 mm: {:>4.1} %, rank correlation {:+.3} ({} matches; random match {:.1} mm)",
                a.median_error,
                100.0 * a.within,
                a.spearman,
                a.queries,
                a.chance_error
            );
        }
    }
    Ok(())
}

/// Feature rows of one width.
#[derive(Clone)]
pub(crate) struct Rows {
    pub(crate) width: usize,
    pub(crate) data: Vec<f32>,
}

impl Rows {
    pub(crate) fn new(width: usize) -> Rows {
        Rows { width, data: Vec::new() }
    }

    pub(crate) fn len(&self) -> usize {
        self.data.len() / self.width
    }

    pub(crate) fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.width..(i + 1) * self.width]
    }

    /// Each row of `self` followed by the same row of `other`.
    pub(crate) fn beside(&self, other: &Rows) -> Rows {
        let mut out = Rows::new(self.width + other.width);
        for i in 0..self.len() {
            out.data.extend_from_slice(self.row(i));
            out.data.extend_from_slice(other.row(i));
        }
        out
    }
}

/// A fitted logistic regression with the standardisation it was fitted on.
pub(crate) struct Fit {
    mean: Vec<f32>,
    scale: Vec<f32>,
    weights: Vec<f32>,
    bias: f32,
}

impl Fit {
    pub(crate) fn score(&self, row: &[f32]) -> f64 {
        let mut sum = self.bias;
        for j in 0..row.len() {
            sum += self.weights[j] * (row[j] - self.mean[j]) * self.scale[j];
        }
        sum as f64
    }
}

/// Logistic regression on the rows `on`, standardised on those rows only;
/// Adam, full batch, penalty `l2 / 2 * |w|^2` on the mean loss.
fn fit(x: &Rows, labels: &[bool], on: &[usize], l2: f32) -> Fit {
    let (n, d) = (on.len(), x.width);
    let mut mean = vec![0f64; d];
    let mut var = vec![0f64; d];
    for i in on {
        for (m, v) in mean.iter_mut().zip(x.row(*i)) {
            *m += *v as f64 / n as f64;
        }
    }
    for i in on {
        for ((s, m), v) in var.iter_mut().zip(&mean).zip(x.row(*i)) {
            *s += (*v as f64 - m).powi(2) / n as f64;
        }
    }
    let mean: Vec<f32> = mean.iter().map(|m| *m as f32).collect();
    let scale: Vec<f32> = var.iter().map(|v| 1.0 / (v.sqrt().max(1e-9) as f32)).collect();
    let mut z = Vec::with_capacity(n * d);
    for i in on {
        z.extend(x.row(*i).iter().enumerate().map(|(j, v)| (v - mean[j]) * scale[j]));
    }
    let targets: Vec<f32> = on.iter().map(|i| if labels[*i] { 1.0 } else { 0.0 }).collect();
    let (mut w, mut bias) = (vec![0f32; d], 0f32);
    let (mut m, mut v) = (vec![0f32; d + 1], vec![0f32; d + 1]);
    const LR: f32 = 0.02;
    for step in 1..=300 {
        let mut grad = vec![0f32; d + 1];
        for (row, target) in z.chunks_exact(d).zip(&targets) {
            let mut s = bias;
            for j in 0..d {
                s += w[j] * row[j];
            }
            let delta = (1.0 / (1.0 + (-s).exp()) - target) / n as f32;
            for j in 0..d {
                grad[j] += delta * row[j];
            }
            grad[d] += delta;
        }
        let (c1, c2) = (1.0 - 0.9f32.powi(step), 1.0 - 0.999f32.powi(step));
        for j in 0..=d {
            if j < d {
                grad[j] += l2 * w[j];
            }
            m[j] = 0.9 * m[j] + 0.1 * grad[j];
            v[j] = 0.999 * v[j] + 0.001 * grad[j] * grad[j];
            let update = LR * (m[j] / c1) / ((v[j] / c2).sqrt() + 1e-8);
            if j < d {
                w[j] -= update;
            } else {
                bias -= update;
            }
        }
    }
    Fit { mean, scale, weights: w, bias }
}

pub(crate) const PENALTIES: [f32; 7] = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0];
pub(crate) const FOLDS: usize = 5;

/// Choose the penalty by cross-validation over folds of whole patients,
/// then fit on all rows. Returns the fit, the penalty and its mean
/// cross-validated AUROC.
pub(crate) fn fit_with_cv(x: &Rows, labels: &[bool], patient: &[usize]) -> (Fit, f32, f64) {
    let mut ids: Vec<usize> = patient.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let fold_of = |p: usize| ids.binary_search(&p).unwrap_or(0) % FOLDS;
    let jobs: Vec<(usize, usize)> = (0..PENALTIES.len()).flat_map(|l| (0..FOLDS).map(move |f| (l, f))).collect();
    let results = Mutex::new(vec![vec![f64::NAN; FOLDS]; PENALTIES.len()]);
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some((l, f)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)).copied() else { break };
                let (inside, outside): (Vec<usize>, Vec<usize>) = (0..x.len()).partition(|i| fold_of(patient[*i]) != f);
                if inside.is_empty() || outside.is_empty() {
                    continue;
                }
                let model = fit(x, labels, &inside, PENALTIES[l]);
                let scores: Vec<f64> = outside.iter().map(|i| model.score(x.row(*i))).collect();
                let truth: Vec<bool> = outside.iter().map(|i| labels[*i]).collect();
                results.lock().unwrap()[l][f] = auroc(&scores, &truth);
            });
        }
    });
    let results = results.into_inner().unwrap();
    let mean = |row: &Vec<f64>| {
        let valid: Vec<f64> = row.iter().copied().filter(|v| v.is_finite()).collect();
        if valid.is_empty() {
            f64::NEG_INFINITY
        } else {
            valid.iter().sum::<f64>() / valid.len() as f64
        }
    };
    let best = (0..PENALTIES.len())
        .max_by(|a, b| mean(&results[*a]).total_cmp(&mean(&results[*b])))
        .unwrap_or(0);
    let all: Vec<usize> = (0..x.len()).collect();
    (fit(x, labels, &all, PENALTIES[best]), PENALTIES[best], mean(&results[best]))
}

/// `metric` on `count` resamples of whole patients (with replacement); each
/// resample is the row indices of the drawn patients, repeats included.
/// The same seed draws the same patients, so two metrics can be compared
/// resample by resample.
pub(crate) fn bootstrap(patient: &[usize], count: usize, seed: u64, metric: &dyn Fn(&[usize]) -> f64) -> Vec<f64> {
    let mut ids: Vec<usize> = patient.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let rows_of: Vec<Vec<usize>> = ids
        .iter()
        .map(|id| (0..patient.len()).filter(|i| patient[*i] == *id).collect())
        .collect();
    let mut rng = Rng(seed.max(1) ^ 0xB007_57A9);
    (0..count)
        .map(|_| {
            let mut rows = Vec::new();
            for _ in 0..ids.len() {
                rows.extend_from_slice(&rows_of[rng.below(ids.len())]);
            }
            metric(&rows)
        })
        .collect()
}

/// The 2.5th and 97.5th percentile of the finite values.
pub(crate) fn interval(values: &[f64]) -> (f64, f64) {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    v.sort_by(f64::total_cmp);
    (v[(v.len() as f64 * 0.025) as usize], v[((v.len() as f64 * 0.975) as usize).min(v.len() - 1)])
}

/// The best voxel Dice any choice of whole bricks can reach, each brick
/// holding `voxels` voxels of which `tumour` are tumour: the bricks with
/// the most tumour first, as many as pay.
fn dice_ceiling(tumour: &[u32], voxels: usize) -> f64 {
    let all: u64 = tumour.iter().map(|t| *t as u64).sum();
    let mut sorted = tumour.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let (mut hit, mut best) = (0u64, 0f64);
    for (taken, t) in sorted.iter().enumerate() {
        hit += *t as u64;
        best = best.max(2.0 * hit as f64 / (((taken + 1) * voxels) as u64 + all) as f64);
    }
    best
}

/// The score above which calling bricks tumour gives the best voxel Dice,
/// each row standing for `weight` bricks. Infinite if no threshold pays.
fn dice_threshold(scores: &[f64], tumour: &[u32], weight: &[f32], voxels: usize) -> f64 {
    let all: f64 = tumour.iter().zip(weight).map(|(t, w)| *t as f64 * *w as f64).sum();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let (mut hit, mut called, mut best, mut threshold) = (0f64, 0f64, 0f64, f64::INFINITY);
    for (k, i) in order.iter().enumerate() {
        hit += tumour[*i] as f64 * weight[*i] as f64;
        called += voxels as f64 * weight[*i] as f64;
        // Only between two different scores is there a threshold.
        if order.get(k + 1).is_some_and(|next| scores[*next] == scores[*i]) {
            continue;
        }
        let dice = 2.0 * hit / (called + all).max(f64::MIN_POSITIVE);
        if dice > best {
            (best, threshold) = (dice, scores[*i]);
        }
    }
    threshold
}

/// Mean of the precision at every positive, positives ranked by score;
/// ties count against. NaN without a positive.
fn average_precision(scores: &[f64], labels: &[bool]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(labels[*a].cmp(&labels[*b])));
    let (mut found, mut sum) = (0usize, 0f64);
    for (rank, i) in order.iter().enumerate() {
        if labels[*i] {
            found += 1;
            sum += found as f64 / (rank + 1) as f64;
        }
    }
    sum / found as f64
}

/// AUROC over the rows `rows`.
fn auroc_on(scores: &[f64], labels: &[bool], rows: &[usize]) -> f64 {
    let s: Vec<f64> = rows.iter().map(|i| scores[*i]).collect();
    let l: Vec<bool> = rows.iter().map(|i| labels[*i]).collect();
    auroc(&s, &l)
}

/// AUROC within groups: only pairs of a positive and a negative from the
/// same group count.
fn auroc_within(scores: &[f64], labels: &[bool], group: &[usize], rows: &[usize]) -> f64 {
    let mut order: Vec<usize> = rows.to_vec();
    order.sort_by_key(|i| group[*i]);
    let (mut concordant, mut all) = (0.0, 0.0);
    for run in order.chunk_by(|a, b| group[*a] == group[*b]) {
        let s: Vec<f64> = run.iter().map(|i| scores[*i]).collect();
        let l: Vec<bool> = run.iter().map(|i| labels[*i]).collect();
        let (c, a) = pairs(&s, &l);
        concordant += c;
        all += a;
    }
    if all == 0.0 {
        f64::NAN
    } else {
        concordant / all
    }
}

/// Voxels of tumour per block of a `grid x grid` grid of every slice of the
/// stack (`depth * grid * grid` counts) and the voxels one block holds.
fn tumour_blocks(patient: &Patient, grid: usize) -> Result<(Vec<u32>, usize), String> {
    let mut last = "no segmentation file in the folder".to_string();
    for path in &patient.multi_frame {
        let seg = match crate::seg::read(path, grid) {
            Ok(seg) => seg,
            Err(why) => {
                last = why;
                continue;
            }
        };
        if (seg.rows, seg.cols) != patient.grid || seg.rows % grid != 0 || seg.cols % grid != 0 {
            last = format!("segmentation is {} x {}, the stack is not", seg.cols, seg.rows);
            continue;
        }
        let wanted: Vec<u16> = seg
            .segments
            .iter()
            .filter(|(_, label)| {
                let label = label.to_ascii_lowercase();
                label.starts_with("gtv") || label.contains("neoplasm") || label.contains("tumor")
            })
            .map(|(number, _)| *number)
            .collect();
        let wanted = match seg.segments.as_slice() {
            // A lone segment of a test patient is the tumour, unless it says it is a nodule.
            [(only, label)] if wanted.is_empty() && patient.foreign && !label.to_ascii_lowercase().contains("nodule") => vec![*only],
            _ => wanted,
        };
        if wanted.is_empty() {
            last = format!(
                "no tumour segment among {:?}, coded {:?}",
                seg.segments.iter().map(|(_, l)| l.as_str()).collect::<Vec<_>>(),
                seg.coded.iter().map(|(_, l)| l.as_str()).collect::<Vec<_>>()
            );
            continue;
        }
        let mut blocks = vec![0u32; patient.z.len() * grid * grid];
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
                Some((index, _)) => {
                    for (total, part) in blocks[index * grid * grid..].iter_mut().zip(&frame.blocks) {
                        *total += part;
                    }
                }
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
        // Slices that are the mean of thinner ones: the voxels of the
        // thin slices that fell on one slice, as voxels of that slice.
        if patient.thin > 1.0 {
            for count in blocks.iter_mut() {
                *count = (*count as f64 / patient.thin).round() as u32;
            }
        }
        return Ok((blocks, seg.rows / grid * (seg.cols / grid)));
    }
    Err(last)
}

/// What the probe keeps per row besides its features.
#[derive(Default)]
struct Meta {
    label: Vec<bool>,
    patient: Vec<usize>,
    /// Clips: 0. Tokens: one id per (patient, clip, depth layer).
    group: Vec<usize>,
    /// The clip a token belongs to; for clips, their own index.
    clip: Vec<usize>,
    /// The clip overlaps the lungs.
    thorax: Vec<bool>,
    /// Tokens the segmentation only grazes: scored, not judged.
    ignore: Vec<bool>,
    /// Tokens only: first slice, row and column of the token in its scan.
    place: Vec<[usize; 3]>,
    /// Tokens only: voxels of tumour inside the token.
    tumour: Vec<u32>,
    /// Tokens only: how many tokens of its patient and class a sampled
    /// training token stands for; 1 on the held-out side.
    weight: Vec<f32>,
}

/// One table of rows with every feature set over them.
struct Table {
    meta: Meta,
    features: Vec<Rows>,
}

impl Table {
    fn new(widths: &[usize]) -> Table {
        Table { meta: Meta::default(), features: widths.iter().map(|w| Rows::new(*w)).collect() }
    }
}

/// A token is positive when the tumour fills at least this share of it.
const POSITIVE_SHARE: f64 = 0.05;
/// Tokens kept per training patient and class.
const TOKENS_PER_CLASS: usize = 150;
/// A token is inside the body or the lungs, not in the air around the
/// patient, when its mean is above this.
pub(crate) const BODY_HU: f32 = -950.0;

/// With `--out`: the probe on the trained MiniJepa3D, on the encoder's own
/// grid, with its threshold, for `score`.
fn save_probe(options: &Options, grid: usize, names: &[String], fits: &[(Fit, Vec<f64>)], thresholds: &[f64]) -> Result<(), String> {
    let (Some(out), Some(mini)) = (&options.out, &options.mini) else { return Ok(()) };
    let Some(at) = names.iter().position(|n| n == "MiniJepa3D, trained") else { return Ok(()) };
    let fit = &fits[at].0;
    let probe = crate::score::SavedProbe {
        grid,
        threshold: thresholds[at],
        encoder: crate::score::fingerprint(mini)?,
        mean: fit.mean.clone(),
        scale: fit.scale.clone(),
        weights: fit.weights.clone(),
        bias: fit.bias,
    };
    let path = format!("{out}/probe.txt");
    std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
    std::fs::write(&path, probe.to_text()).map_err(|e| format!("{path}: {e}"))?;
    println!("  the probe on MiniJepa3D, trained, and its threshold, for `score`: {path}");
    Ok(())
}

/// For pictures: the probe score of every held-out token (or fine brick)
/// of the patients named with `--patients`, one line per token and clip.
fn write_scores(path: &str, out: &str, columns: &[String], test: &Table, fits: &[(Fit, Vec<f64>)], names: &[String], patients: &[String]) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
    let mut text = format!("patient\tslice\trow\tcol\ttumour\tgrazed\t{}\n", columns.join("\t"));
    let mut lines = 0;
    for row in 0..test.meta.label.len() {
        let patient = &names[test.meta.patient[row]];
        if !patients.contains(patient) {
            continue;
        }
        let [slice, r, c] = test.meta.place[row];
        text.push_str(&format!("{patient}\t{slice}\t{r}\t{c}\t{}\t{}", test.meta.label[row] as u8, test.meta.ignore[row] as u8));
        for (_, scores) in fits {
            text.push_str(&format!("\t{:.4}", scores[row]));
        }
        text.push('\n');
        lines += 1;
    }
    std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))?;
    println!("scores      {lines} held-out rows of {} written to {path}", patients.join(", "));
    Ok(())
}

fn print_scores(
    title: &str,
    names: &[String],
    train: &Table,
    test: &Table,
    keep: &dyn Fn(&Meta, usize) -> bool,
    within_group: bool,
    resamples: usize,
    seed: u64,
) -> Vec<(Fit, Vec<f64>)> {
    let train_rows: Vec<usize> = (0..train.meta.label.len()).filter(|i| keep(&train.meta, *i)).collect();
    let test_rows: Vec<usize> = (0..test.meta.label.len()).filter(|i| keep(&test.meta, *i)).collect();
    let share = |meta: &Meta, rows: &[usize]| {
        100.0 * rows.iter().filter(|i| meta.label[**i]).count() as f64 / rows.len().max(1) as f64
    };
    println!("{title}");
    println!(
        "  train {} rows, {:.0} % positive; held out {} rows, {:.0} % positive",
        train_rows.len(),
        share(&train.meta, &train_rows),
        test_rows.len(),
        share(&test.meta, &test_rows)
    );
    println!(
        "  {:<34}{:>6}{:>9}{:>8}{:>8}   {:<22}{}",
        "features",
        "width",
        "penalty",
        "cv",
        "train",
        "held out [95 % interval]",
        if within_group { "   same slab only" } else { "" }
    );
    // Rows renumbered to the kept ones, so the fit sees nothing else.
    let sub = |table: &Table, rows: &[usize], index: usize| -> (Rows, Vec<bool>, Vec<usize>, Vec<usize>) {
        let source = &table.features[index];
        let mut out = Rows::new(source.width);
        for i in rows {
            out.data.extend_from_slice(source.row(*i));
        }
        (
            out,
            rows.iter().map(|i| table.meta.label[*i]).collect(),
            rows.iter().map(|i| table.meta.patient[*i]).collect(),
            rows.iter().map(|i| table.meta.group[*i]).collect(),
        )
    };
    let mut fits = Vec::new();
    let mut samples: Vec<Vec<f64>> = Vec::new();
    for (index, name) in names.iter().enumerate() {
        let (x, labels, patient, _) = sub(train, &train_rows, index);
        let (x_test, test_labels, test_patient, test_group) = sub(test, &test_rows, index);
        let (model, penalty, cv) = fit_with_cv(&x, &labels, &patient);
        let train_scores: Vec<f64> = (0..x.len()).map(|i| model.score(x.row(i))).collect();
        let scores: Vec<f64> = (0..x_test.len()).map(|i| model.score(x_test.row(i))).collect();
        let all: Vec<usize> = (0..scores.len()).collect();
        let boot = bootstrap(&test_patient, resamples, seed, &|rows| auroc_on(&scores, &test_labels, rows));
        let (lo, hi) = interval(&boot);
        let within = if within_group {
            let boot = bootstrap(&test_patient, resamples, seed, &|rows| auroc_within(&scores, &test_labels, &test_group, rows));
            let (lo, hi) = interval(&boot);
            format!("   {:.3} [{lo:.2}, {hi:.2}]", auroc_within(&scores, &test_labels, &test_group, &all))
        } else {
            String::new()
        };
        println!(
            "  {name:<34}{:>6}{penalty:>9}{cv:>8.3}{:>8.3}   {:.3} [{lo:.2}, {hi:.2}]      {within}",
            x.width,
            auroc(&train_scores, &labels),
            auroc(&scores, &test_labels),
        );
        samples.push(boot);
        // Scores for every row of the test table, kept or not.
        let every: Vec<f64> = (0..test.meta.label.len()).map(|i| model.score(test.features[index].row(i))).collect();
        fits.push((model, every));
    }
    // Differences on the same resamples of patients.
    let difference = |a: usize, b: usize| {
        let d: Vec<f64> = samples[a].iter().zip(&samples[b]).map(|(x, y)| x - y).collect();
        let (lo, hi) = interval(&d);
        let mean = d.iter().copied().filter(|v| v.is_finite()).sum::<f64>() / d.iter().filter(|v| v.is_finite()).count().max(1) as f64;
        println!("  {} minus {}: {mean:+.3} [{lo:+.2}, {hi:+.2}]", names[a], names[b]);
    };
    for a in 1..names.len() {
        difference(a, 0);
    }
    if let (Some(r), Some(t)) = (
        names.iter().position(|n| n == "MiniJepa3D, random init"),
        names.iter().position(|n| n == "MiniJepa3D, trained"),
    ) {
        difference(t, r);
    }
    fits
}

/// The tumour's volume from the scores of a token probe: Dice per held-out
/// patient against the best whole bricks can do, and average precision.
/// `fits` holds, per feature set, the probe and its score for every row of
/// `test`.
#[allow(clippy::too_many_arguments)]
fn volume_report(
    title: &str,
    names: &[String],
    train: &Table,
    test: &Table,
    fits: &[(Fit, Vec<f64>)],
    brick_voxels: usize,
    patients: &[String],
    path: Option<String>,
    seed: u64,
) -> Result<Vec<f64>, String> {
    // The tumour's volume from brick scores. A brick scored in two
    // overlapping clips counts once, with the mean of its scores.
    let mut index: BTreeMap<(usize, [usize; 3]), usize> = BTreeMap::new();
    let mut place_rows: Vec<Vec<usize>> = Vec::new();
    for row in 0..test.meta.label.len() {
        let key = (test.meta.patient[row], test.meta.place[row]);
        let at = *index.entry(key).or_insert(place_rows.len());
        if at == place_rows.len() {
            place_rows.push(Vec::new());
        }
        place_rows[at].push(row);
    }
    let first: Vec<usize> = place_rows.iter().map(|rows| rows[0]).collect();
    let mut by_patient: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (place, row) in first.iter().enumerate() {
        by_patient.entry(test.meta.patient[*row]).or_default().push(place);
    }
    // Patients whose scored bricks hold tumour.
    let judged: Vec<(usize, Vec<usize>)> = by_patient
        .into_iter()
        .filter(|(_, places)| places.iter().any(|p| test.meta.tumour[first[*p]] > 0))
        .collect();
    let tumour_of = |places: &[usize]| -> Vec<u32> { places.iter().map(|p| test.meta.tumour[first[*p]]).collect() };
    let ids: Vec<usize> = (0..judged.len()).collect();
    // A patient without a brick at least 5 % full has no average precision
    // and is left out of that mean.
    let mean_of = |values: &[f64], rows: &[usize]| {
        let finite: Vec<f64> = rows.iter().map(|i| values[*i]).filter(|v| v.is_finite()).collect();
        finite.iter().sum::<f64>() / finite.len().max(1) as f64
    };
    let summary = |values: &[f64]| -> String {
        let (lo, hi) = interval(&bootstrap(&ids, 1000, seed, &|rows| mean_of(values, rows)));
        format!("{:.3} [{lo:.2}, {hi:.2}]", mean_of(values, &ids))
    };
    let ceilings: Vec<f64> = judged.iter().map(|(_, places)| dice_ceiling(&tumour_of(places), brick_voxels)).collect();
    println!("{title}, in clips that overlap the lungs: the tumour's volume from brick scores (held out, {} patients with tumour)", judged.len());
    println!("  a brick is called tumour above the score that gives the best Dice on the training patients' sampled bricks;");
    println!("  Dice counts voxels: a called brick counts whole, {brick_voxels} voxels. Mean over patients.");
    println!("  ceiling: the best Dice any choice of whole bricks can reach: {}", summary(&ceilings));
    println!("  {:<34}{:>10}   {:<24}{}", "features", "threshold", "Dice", "average precision");
    let mut columns: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut thresholds = Vec::new();
    for (set, (name, (model, scores))) in names.iter().zip(fits).enumerate() {
        let kept: Vec<usize> = (0..train.meta.label.len()).filter(|i| !train.meta.ignore[*i]).collect();
        let train_scores: Vec<f64> = kept.iter().map(|i| model.score(train.features[set].row(*i))).collect();
        let train_tumour: Vec<u32> = kept.iter().map(|i| train.meta.tumour[*i]).collect();
        let train_weight: Vec<f32> = kept.iter().map(|i| train.meta.weight[*i]).collect();
        let threshold = dice_threshold(&train_scores, &train_tumour, &train_weight, brick_voxels);
        thresholds.push(threshold);
        let (mut dices, mut precisions) = (Vec::new(), Vec::new());
        for (_, places) in &judged {
            let score: Vec<f64> = places.iter().map(|p| place_rows[*p].iter().map(|r| scores[*r]).sum::<f64>() / place_rows[*p].len() as f64).collect();
            let tumour = tumour_of(places);
            let called: Vec<usize> = (0..places.len()).filter(|i| score[*i] >= threshold).collect();
            let hit: u64 = called.iter().map(|i| tumour[*i] as u64).sum();
            let all: u64 = tumour.iter().map(|t| *t as u64).sum();
            dices.push(2.0 * hit as f64 / ((called.len() * brick_voxels) as f64 + all as f64).max(f64::MIN_POSITIVE));
            let judged_places: Vec<usize> = (0..places.len()).filter(|i| !test.meta.ignore[first[places[*i]]]).collect();
            let s: Vec<f64> = judged_places.iter().map(|i| score[*i]).collect();
            let l: Vec<bool> = judged_places.iter().map(|i| test.meta.label[first[places[*i]]]).collect();
            precisions.push(average_precision(&s, &l));
        }
        println!("  {name:<34}{threshold:>10.2}   {:<24}{}", summary(&dices), summary(&precisions));
        columns.push((dices, precisions));
    }
    for set in 1..columns.len() {
        let d: Vec<f64> = columns[set].0.iter().zip(&columns[0].0).map(|(a, b)| a - b).collect();
        let p: Vec<f64> = columns[set].1.iter().zip(&columns[0].1).map(|(a, b)| a - b).collect();
        println!("  {} minus {}: Dice {}, average precision {}", names[set], names[0], summary(&d), summary(&p));
    }
    // For comparing two runs patient by patient.
    if let Some(path) = path {
        if let Some(folder) = std::path::Path::new(&path).parent() {
            std::fs::create_dir_all(folder).map_err(|e| format!("{path}: {e}"))?;
        }
        let heads: Vec<String> = names.iter().flat_map(|n| [format!("Dice: {n}"), format!("AP: {n}")]).collect();
        let mut text = format!("patient\tceiling\t{}\n", heads.join("\t"));
        for (at, (patient, _)) in judged.iter().enumerate() {
            text.push_str(&format!("{}\t{:.4}", patients[*patient], ceilings[at]));
            for (dices, precisions) in &columns {
                text.push_str(&format!("\t{:.4}\t{:.4}", dices[at], precisions[at]));
            }
            text.push('\n');
        }
        std::fs::write(&path, text).map_err(|e| format!("{path}: {e}"))?;
        println!("  per patient: {path}");
    }
    Ok(thresholds)
}

pub fn probe_command(mut options: Options) -> Result<(), String> {
    let hold_out = options.hold_out.ok_or("probe needs --hold-out K, the patients the encoder did not train on")?;
    let (device, backend) = device();
    let (random, trained, saved) = encoders(&options, &device)?;
    options.windows = saved.windows.clone();
    let c = saved.config;
    let (gd, gh, gw) = c.grid();
    // An encoder with 16 x 16 tokens per slice pair is probed on the fine
    // bricks with its own tokens, and everywhere else with their 2 x 2 means.
    let fine_mini = (gh, gw) == (FINE, FINE);
    if !fine_mini && (gh, gw) != (GRID, GRID) {
        return Err(format!("the token probe needs a {GRID} x {GRID} or {FINE} x {FINE} token grid in plane"));
    }
    if fine_mini {
        println!("            {FINE} x {FINE} tokens per slice pair: averaged 2 x 2 for the clips and tokens below, as they are for the fine bricks");
    }
    let vjepa = vjepa_encoder(&mut options, &device)?;
    if let Some(Big::Vjepa(encoder)) = &vjepa {
        let config = encoder.config;
            if c.frames / config.tubelet != gd {
                return Err("V-JEPA 2 tokens do not pool onto the MiniJepa3D token grid".into());
            }
    }
    let vjepa_name = match (vjepa.as_ref().map(|e| e.family()), options.vjepa_lora.is_some()) {
        (Some("CT-FM"), _) => "CT-FM, frozen",
        (Some("V-JEPA 2.1"), true) => "V-JEPA 2.1 ViT-L, adapted",
        (Some("V-JEPA 2.1"), false) => "V-JEPA 2.1 ViT-L, frozen",
        (_, true) => "V-JEPA 2 ViT-L, adapted",
        (_, false) => "V-JEPA 2 ViT-L, frozen",
    };
    // The column says so when V-JEPA is not given its usual 256 pixels.
    let vjepa_name = match &vjepa {
        Some(Big::Vjepa(e)) if e.config.image != 256 => format!("{vjepa_name}, {} px", e.config.image),
        _ => vjepa_name.to_string(),
    };
    let vjepa_name = vjepa_name.as_str();
    let large = vjepa.as_ref().map_or(0, |e| e.image());
    let wide = vjepa.as_ref().map_or(0, |e| e.wide());
    let stride = options.stride.unwrap_or(8);
    let seed = options.seed;

    // First pass: which patients are usable, and which are held out.
    let (patients, step_mm) = corpus_patients(&options, &c)?;
    let mut names: Vec<String> = patients.iter().map(|p| p.prepared.label.clone()).collect();
    let corpus_grid = patients[0].grid;
    drop(patients);
    let (mut training_names, _) = split(names.clone(), hold_out, |n| n.as_str())?;
    let mut folders = patient_folders(&options.study)?;
    // With --test the held-out patients of the corpus are not touched:
    // the patients of the other folder take their place.
    let mut test_names: Vec<String> = Vec::new();
    if let Some(test) = options.test.clone() {
        let others = patient_folders(&test)?;
        test_names = others.iter().filter_map(|f| f.file_name().and_then(|n| n.to_str()).map(String::from)).collect();
        if let Some(twice) = test_names.iter().find(|n| names.contains(n)) {
            return Err(format!("{twice} is in the corpus and in {test}"));
        }
        names = training_names.iter().cloned().chain(test_names.iter().cloned()).collect();
        folders.extend(others);
        println!(
            "test        {} patient folders of {test} in place of the held-out patients, which are not read;\n            slices thinner than {step_mm} mm are averaged to {step_mm} mm, tumour voxels with them",
            test_names.len()
        );
    }
    // With --also the probes are fitted on the patients of a second folder
    // too, brought to the corpus's slice step as test patients are.
    let mut also_names: Vec<String> = Vec::new();
    if let Some(also) = options.also.clone() {
        let others = patient_folders(&also)?;
        also_names = others.iter().filter_map(|f| f.file_name().and_then(|n| n.to_str()).map(String::from)).collect();
        if let Some(twice) = also_names.iter().find(|n| names.contains(n)) {
            return Err(format!("{twice} is in {also} and in the corpus or the test folder"));
        }
        names.extend(also_names.iter().cloned());
        training_names.extend(also_names.iter().cloned());
        folders.extend(others);
        println!("also        {} patient folders of {also}: the probes are fitted on them as well, slices averaged to {step_mm} mm", also_names.len());
    }

    let mut clip_names: Vec<String> = ["height", "MiniJepa3D, random init", "MiniJepa3D, trained"].map(String::from).to_vec();
    let mut token_names: Vec<String> =
        ["position", "position, mean and spread of HU", "MiniJepa3D, random init", "MiniJepa3D, trained"].map(String::from).to_vec();
    let mut clip_widths = vec![2, c.width, c.width];
    let mut token_widths = vec![6, 8, c.width, c.width];
    if vjepa.is_some() {
        clip_names.push(vjepa_name.into());
        token_names.push(vjepa_name.into());
        clip_widths.push(wide);
        token_widths.push(wide);
    }
    let mut clips = [Table::new(&clip_widths), Table::new(&clip_widths)];
    let mut tokens = [Table::new(&token_widths), Table::new(&token_widths)];
    // With a large encoder: bricks of a quarter of the token, on its own
    // grid, for position, HU and that encoder.
    let has_fine = vjepa.is_some() || fine_mini;
    let mut fine_names: Vec<String> = ["position", "position, mean and spread of HU"].map(String::from).to_vec();
    let mut fine_widths = vec![6, 8];
    if fine_mini {
        fine_names.extend(["MiniJepa3D, random init", "MiniJepa3D, trained"].map(String::from));
        fine_widths.extend([c.width, c.width]);
    }
    // Where the large encoder is among the fine feature sets.
    let fine_vjepa_at = fine_widths.len();
    if vjepa.is_some() {
        fine_names.push(vjepa_name.into());
        fine_widths.push(wide);
    }
    let mut fine = [Table::new(&fine_widths), Table::new(&fine_widths)];
    let mut fine_rng = Rng(seed.max(1) ^ 0xF17E_6A1D);
    let mut fine_voxels = 0usize;
    // One line per patient and descriptor, for `clinical`.
    let mut described = String::new();
    let mut skipped = Vec::new();
    let mut rng = Rng(seed.max(1) ^ 0x70CE_4A11);
    let (mut clip_count, mut slab_count) = (0usize, 0usize);
    let (mut tumour_hu, mut other_hu) = ((0f64, 0usize), (0f64, 0usize));
    let mut brick_voxels = 0usize;
    let started = Instant::now();

    for (id, name) in names.iter().enumerate() {
        let Some(folder) = folders.iter().find(|f| f.file_name().and_then(|n| n.to_str()) == Some(name.as_str())) else {
            continue;
        };
        let side = if training_names.contains(name) { 0 } else { 1 };
        options.regrid = (test_names.contains(name) || also_names.contains(name)).then_some(step_mm);
        let result = (|| -> Result<(), String> {
            let mut patient = load_patient(folder, &options, &c, vjepa.as_ref().map(|_| large))?;
            if patient.grid != corpus_grid {
                return Err(format!("{} x {} pixels, the corpus has {} x {}", patient.grid.1, patient.grid.0, corpus_grid.1, corpus_grid.0));
            }
            if options.regrid.is_some() && (patient.step - step_mm).abs() > 0.1 * step_mm {
                return Err(format!("slice step {} mm", patient.step));
            }
            let (blocks, block_voxels) = tumour_blocks(&patient, GRID)?;
            let fine_blocks = match has_fine {
                true => Some(tumour_blocks(&patient, FINE)?),
                false => None,
            };
            let per_fine = FINE * FINE;
            // Clip, clip id, slab, brick in the clip, positive, grazed, voxels of tumour.
            let mut fine_listed: Vec<(usize, usize, usize, usize, bool, bool, u32)> = Vec::new();
            if patient.coarse.is_empty() {
                return Err("the image does not divide into the token grid".into());
            }
            let depth = patient.prepared.depth;
            let lungs = lung_range(&patient);
            let cuts = tubelets(depth, c.frames, stride);
            let per_slice = GRID * GRID;
            let mut listed: Vec<(usize, usize, usize, usize, bool, bool)> = Vec::new();

            let random_own = random.tokens(&patient.prepared.data, &cuts)?;
            let trained_own = trained.tokens(&patient.prepared.data, &cuts)?;
            let averaged = fine_mini.then(|| (halved(&random_own, c.width), halved(&trained_own, c.width)));
            let (random_tokens, trained_tokens) = match &averaged {
                Some((random, trained)) => (random, trained),
                None => (&random_own, &trained_own),
            };
            let mut vjepa_tokens = Vec::new();
            let mut vjepa_fine = Vec::new();
            if let (Some(encoder), Some(data)) = (&vjepa, patient.large.take()) {
                let frame = large * large * options.vjepa_windows.len().max(1);
                let head_first = head_first(&patient);
                for cut in &cuts {
                    let rows = encoder.tokens(&data[cut.start * frame..cut.end * frame], c.frames, gd, options.head_chunk, head_first)?;
                    vjepa_tokens.extend(halved(&rows, wide));
                    vjepa_fine.extend(rows);
                }
            }
            let count = gd * per_slice;
            let mut clip_features = vec![
                Vec::new(),
                pooled(random_tokens, count, c.width),
                pooled(trained_tokens, count, c.width),
            ];
            if vjepa.is_some() {
                clip_features.push(pooled(&vjepa_tokens, count, wide));
            }

            // The patient as one row per encoder, for `clinical`: the mean
            // token over the body in clips that overlap the lungs, and the
            // mean token weighted by the voxels of tumour inside it.
            {
                let mut body = vec![0f32; cuts.len() * count];
                let mut mass = vec![0f32; cuts.len() * count];
                for (index, cut) in cuts.iter().enumerate() {
                    let thorax = lungs.as_ref().is_some_and(|l| cut.start < l.end && l.start < cut.end);
                    for token in 0..count {
                        let (d, cell) = (token / per_slice, token % per_slice);
                        let (mut tumour, mut mean) = (0u32, 0f32);
                        for kt in 0..c.tubelet {
                            let slice = cut.start + d * c.tubelet + kt;
                            tumour += blocks[slice * per_slice + cell];
                            mean += patient.coarse[(slice * per_slice + cell) * 2] / c.tubelet as f32;
                        }
                        body[index * count + token] = (thorax && mean > BODY_HU) as u8 as f32;
                        mass[index * count + token] = tumour as f32;
                    }
                }
                let side_name = ["train", "held out"][side];
                let voxels: u64 = blocks.iter().map(|b| *b as u64).sum();
                let ml = voxels as f64 * patient.pixel_area * patient.step / 1000.0;
                described.push_str(&format!("{name}\t{side_name}\t{TUMOUR_ML}\t{ml:.3}\n"));
                let mut sets = vec![
                    (token_names[2].as_str(), random_tokens, c.width),
                    (token_names[3].as_str(), trained_tokens, c.width),
                ];
                if vjepa.is_some() {
                    sets.push((vjepa_name, &vjepa_tokens, wide));
                }
                for (set, rows, width) in sets {
                    for (pooling, weights) in [("thorax", &body), ("tumour", &mass)] {
                        if let Some(mean) = weighted_mean(rows, width, weights) {
                            let values: Vec<String> = mean.iter().map(|v| v.to_string()).collect();
                            described.push_str(&format!("{name}\t{side_name}\t{set}: {pooling}\t{}\n", values.join(" ")));
                        }
                    }
                }
            }

            for (index, cut) in cuts.iter().enumerate() {
                let h = height(cut, depth) as f32;

                let thorax = lungs.as_ref().is_some_and(|l| cut.start < l.end && l.start < cut.end);
                let touched = blocks[cut.start * per_slice..cut.end * per_slice].iter().any(|b| *b > 0);
                let clip_id = clip_count;
                clip_count += 1;
                let table = &mut clips[side];
                table.meta.label.push(touched);
                table.meta.patient.push(id);
                table.meta.group.push(0);
                table.meta.clip.push(clip_id);
                table.meta.thorax.push(thorax);
                table.meta.ignore.push(false);
                table.features[0].data.extend([h, h * h]);
                for (set, rows) in clip_features.iter().enumerate().skip(1) {
                    table.features[set].data.extend_from_slice(&rows[index]);
                }
                if !thorax {
                    continue;
                }

                // The tokens of this clip, in token order: deep, high, wide.
                for d in 0..gd {
                    for cell in 0..per_slice {
                        let (mut tumour, mut mean) = (0u32, 0f32);
                        for kt in 0..c.tubelet {
                            let slice = cut.start + d * c.tubelet + kt;
                            tumour += blocks[slice * per_slice + cell];
                            mean += patient.coarse[(slice * per_slice + cell) * 2] / c.tubelet as f32;
                        }
                        if mean <= BODY_HU {
                            continue;
                        }
                        let filled = tumour as f64 / (block_voxels * c.tubelet) as f64;
                        let (positive, ignore) = (filled >= POSITIVE_SHARE, tumour > 0 && filled < POSITIVE_SHARE);
                        if positive {
                            tumour_hu = (tumour_hu.0 + mean as f64, tumour_hu.1 + 1);
                        } else if !ignore {
                            other_hu = (other_hu.0 + mean as f64, other_hu.1 + 1);
                        }
                        // Grazed tokens are kept for scoring clips on the
                        // held-out side only.
                        if side == 1 || !ignore {
                            listed.push((index, clip_id, slab_count + d, d * per_slice + cell, positive, ignore));
                        }
                    }
                }
                if let Some((fine_blocks, voxels)) = &fine_blocks {
                    for d in 0..gd {
                        for cell in 0..per_fine {
                            let (mut tumour, mut mean) = (0u32, 0f32);
                            for kt in 0..c.tubelet {
                                let slice = cut.start + d * c.tubelet + kt;
                                tumour += fine_blocks[slice * per_fine + cell];
                                mean += patient.fine[(slice * per_fine + cell) * 2] / c.tubelet as f32;
                            }
                            if mean <= BODY_HU {
                                continue;
                            }
                            let filled = tumour as f64 / (voxels * c.tubelet) as f64;
                            let (positive, ignore) = (filled >= POSITIVE_SHARE, tumour > 0 && filled < POSITIVE_SHARE);
                            if side == 1 || !ignore {
                                fine_listed.push((index, clip_id, slab_count + d, d * per_fine + cell, positive, ignore, tumour));
                            }
                        }
                    }
                }
                slab_count += gd;
            }

            // Training patients: at most TOKENS_PER_CLASS tokens per class.
            let mut stands_for = [1f32; 2];
            if side == 0 {
                let mut sample = Vec::new();
                for class in [false, true] {
                    let mut rows: Vec<_> = listed.iter().copied().filter(|t| t.4 == class).collect();
                    stands_for[class as usize] = rows.len() as f32 / rows.len().clamp(1, TOKENS_PER_CLASS) as f32;
                    // A partial shuffle picks the sample.
                    for k in 0..rows.len().min(TOKENS_PER_CLASS) {
                        let other = k + rng.below(rows.len() - k);
                        rows.swap(k, other);
                        sample.push(rows[k]);
                    }
                }
                listed = sample;
            }
            let table = &mut tokens[side];
            for (index, clip_id, slab, token, positive, ignore) in listed {
                let cut = &cuts[index];
                let d = token / per_slice;
                let (row, col) = ((token % per_slice) / GRID, token % GRID);
                let (mut mean, mut square) = (0f32, 0f32);
                let mut tumour = 0u32;
                for kt in 0..c.tubelet {
                    tumour += blocks[(cut.start + d * c.tubelet + kt) * per_slice + token % per_slice];
                    let at = ((cut.start + d * c.tubelet + kt) * per_slice + token % per_slice) * 2;
                    mean += patient.coarse[at] / c.tubelet as f32;
                    square += patient.coarse[at + 1] / c.tubelet as f32;
                }
                let spread = (square - mean * mean).max(0.0).sqrt();
                let th = ((cut.start + d * c.tubelet) as f32 + c.tubelet as f32 / 2.0) / depth as f32;
                let (r, w) = ((row as f32 + 0.5) / GRID as f32, (col as f32 + 0.5) / GRID as f32);
                table.meta.label.push(positive);
                table.meta.patient.push(id);
                table.meta.group.push(slab);
                table.meta.clip.push(clip_id);
                table.meta.thorax.push(true);
                table.meta.ignore.push(ignore);
                table.meta.place.push([cut.start + d * c.tubelet, row, col]);
                table.meta.tumour.push(tumour);
                table.meta.weight.push(stands_for[positive as usize]);
                brick_voxels = block_voxels * c.tubelet;
                table.features[0].data.extend([th, th * th, r, r * r, w, w * w]);
                table.features[1].data.extend([th, th * th, r, r * r, w, w * w, mean / 1000.0, spread / 1000.0]);
                let at = index * count + token;
                table.features[2].data.extend_from_slice(&random_tokens[at * c.width..(at + 1) * c.width]);
                table.features[3].data.extend_from_slice(&trained_tokens[at * c.width..(at + 1) * c.width]);
                if vjepa.is_some() {
                    table.features[4].data.extend_from_slice(&vjepa_tokens[at * wide..(at + 1) * wide]);
                }
            }

            // The same for the fine bricks.
            if let Some((_, voxels)) = &fine_blocks {
                let mut stands_for = [1f32; 2];
                if side == 0 {
                    let mut sample = Vec::new();
                    for class in [false, true] {
                        let mut rows: Vec<_> = fine_listed.iter().copied().filter(|t| t.4 == class).collect();
                        stands_for[class as usize] = rows.len() as f32 / rows.len().clamp(1, TOKENS_PER_CLASS) as f32;
                        for k in 0..rows.len().min(TOKENS_PER_CLASS) {
                            let other = k + fine_rng.below(rows.len() - k);
                            rows.swap(k, other);
                            sample.push(rows[k]);
                        }
                    }
                    fine_listed = sample;
                }
                let table = &mut fine[side];
                for (index, clip_id, slab, brick, positive, ignore, tumour) in fine_listed {
                    let cut = &cuts[index];
                    let d = brick / per_fine;
                    let (row, col) = (brick % per_fine / FINE, brick % FINE);
                    let (mut mean, mut square) = (0f32, 0f32);
                    for kt in 0..c.tubelet {
                        let at = ((cut.start + d * c.tubelet + kt) * per_fine + brick % per_fine) * 2;
                        mean += patient.fine[at] / c.tubelet as f32;
                        square += patient.fine[at + 1] / c.tubelet as f32;
                    }
                    let spread = (square - mean * mean).max(0.0).sqrt();
                    let th = ((cut.start + d * c.tubelet) as f32 + c.tubelet as f32 / 2.0) / depth as f32;
                    let (r, w) = ((row as f32 + 0.5) / FINE as f32, (col as f32 + 0.5) / FINE as f32);
                    table.meta.label.push(positive);
                    table.meta.patient.push(id);
                    table.meta.group.push(slab);
                    table.meta.clip.push(clip_id);
                    table.meta.thorax.push(true);
                    table.meta.ignore.push(ignore);
                    table.meta.place.push([cut.start + d * c.tubelet, row, col]);
                    table.meta.tumour.push(tumour);
                    table.meta.weight.push(stands_for[positive as usize]);
                    table.features[0].data.extend([th, th * th, r, r * r, w, w * w]);
                    table.features[1].data.extend([th, th * th, r, r * r, w, w * w, mean / 1000.0, spread / 1000.0]);
                    let at = index * gd * per_fine + brick;
                    if fine_mini {
                        table.features[2].data.extend_from_slice(&random_own[at * c.width..(at + 1) * c.width]);
                        table.features[3].data.extend_from_slice(&trained_own[at * c.width..(at + 1) * c.width]);
                    }
                    if vjepa.is_some() {
                        table.features[fine_vjepa_at].data.extend_from_slice(&vjepa_fine[at * wide..(at + 1) * wide]);
                    }
                }
                fine_voxels = voxels * c.tubelet;
            }
            Ok(())
        })();
        if let Err(why) = result {
            skipped.push(format!("{name}: {why}"));
        }
    }

    println!(
        "probe       {} patients on {backend}, features in {:.0} s; clips of {} slices ({:.0} mm) every {stride}",
        names.len() - skipped.len(),
        started.elapsed().as_secs_f64(),
        c.frames,
        c.frames as f64 * step_mm
    );
    if let Some(e) = &vjepa {
        println!("{:<11} input: {}", e.family(), vjepa_input(&options));
    }
    for why in &skipped {
        println!("  skipped   {why}");
    }
    println!(
        "labels      tumour = segment GTV-1; a token ({} slices x 1/{GRID} x 1/{GRID} of the image) is positive at {:.0} % filled,",
        c.tubelet,
        100.0 * POSITIVE_SHARE
    );
    println!("            negative when untouched; tokens in the air around the patient are left out");
    println!(
        "sanity      mean HU of positive tokens {:.0}, of negative tokens {:.0} (thorax clips, all patients)",
        tumour_hu.0 / tumour_hu.1.max(1) as f64,
        other_hu.0 / other_hu.1.max(1) as f64
    );
    println!(
        "protocol    penalty by {FOLDS}-fold cross-validation over whole training patients, from {PENALTIES:?};"
    );
    println!("            intervals from resampling whole held-out patients; differences on the same resamples");

    let [clips_train, clips_test] = clips;
    let [tokens_train, tokens_test] = tokens;

    // Height beside each embedding, for what the embedding adds to height.
    let with_height = |table: &Table| -> Table {
        let mut features = vec![table.features[0].clone()];
        for rows in &table.features[1..] {
            features.push(table.features[0].beside(rows));
        }
        Table {
            meta: Meta {
                label: table.meta.label.clone(),
                patient: table.meta.patient.clone(),
                group: table.meta.group.clone(),
                clip: table.meta.clip.clone(),
                thorax: table.meta.thorax.clone(),
                ignore: table.meta.ignore.clone(),
                place: table.meta.place.clone(),
                tumour: table.meta.tumour.clone(),
                weight: table.meta.weight.clone(),
            },
            features,
        }
    };
    let beside_names: Vec<String> = clip_names
        .iter()
        .enumerate()
        .map(|(i, n)| if i == 0 { n.clone() } else { format!("height + {n}") })
        .collect();

    print_scores("clips, all: does the tumour touch the clip? (mean of tokens)", &clip_names, &clips_train, &clips_test, &|_, _| true, false, 1000, seed);
    print_scores(
        "clips, all: height beside the embedding",
        &beside_names,
        &with_height(&clips_train),
        &with_height(&clips_test),
        &|_, _| true,
        false,
        1000,
        seed,
    );
    print_scores(
        "clips that overlap the lungs only (mean of tokens)",
        &clip_names,
        &clips_train,
        &clips_test,
        &|meta, i| meta.thorax[i],
        false,
        1000,
        seed,
    );
    let fits = print_scores(
        "tokens, in clips that overlap the lungs: does the tumour fill the token?",
        &token_names,
        &tokens_train,
        &tokens_test,
        &|meta, i| !meta.ignore[i],
        true,
        300,
        seed,
    );

    // For pictures: the probe score of every held-out token of the patients
    // named with `--patients`, one line per token and clip.
    if let (Some(out), false) = (&options.out, options.patients.is_empty()) {
        write_scores(&format!("{out}/token-scores.tsv"), out, &token_names, &tokens_test, &fits, &names, &options.patients)?;
    }

    if let Some(out) = &options.out {
        std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
        let path = format!("{out}/patients.tsv");
        std::fs::write(&path, &described).map_err(|e| format!("{path}: {e}"))?;
        println!("patients    one row per patient and encoder, for `clinical`: {path}");
    }

    let per_patient = options.out.as_ref().map(|out| format!("{out}/brick-dice.tsv"));

    let thresholds = volume_report("bricks", &token_names, &tokens_train, &tokens_test, &fits, brick_voxels, &names, per_patient, seed)?;
    if !fine_mini {
        save_probe(&options, GRID, &token_names, &fits, &thresholds)?;
    }

    // Clip scores from token scores: the best token, and the best eight.
    println!("clips that overlap the lungs, scored from their tokens' probe scores (held out)");
    println!("  {:<34}{:<26}{}", "features", "best token", "mean of the best 8");
    let thorax_clips: Vec<usize> = (0..clips_test.meta.label.len()).filter(|i| clips_test.meta.thorax[*i]).collect();
    let clip_patient: Vec<usize> = thorax_clips.iter().map(|i| clips_test.meta.patient[*i]).collect();
    let clip_label: Vec<bool> = thorax_clips.iter().map(|i| clips_test.meta.label[*i]).collect();
    for (name, (_, scores)) in token_names.iter().zip(&fits) {
        let mut per_clip: Vec<Vec<f64>> = vec![Vec::new(); thorax_clips.len()];
        for (row, score) in scores.iter().enumerate() {
            if let Ok(at) = thorax_clips.binary_search_by_key(&tokens_test.meta.clip[row], |i| clips_test.meta.clip[*i]) {
                per_clip[at].push(*score);
            }
        }
        let mut columns = Vec::new();
        for top in [1usize, 8] {
            let pooled: Vec<f64> = per_clip
                .iter_mut()
                .map(|scores| {
                    scores.sort_by(|a, b| b.total_cmp(a));
                    let k = top.min(scores.len()).max(1);
                    scores.iter().take(k).sum::<f64>() / k as f64
                })
                .collect();
            let boot = bootstrap(&clip_patient, 1000, seed, &|rows| auroc_on(&pooled, &clip_label, rows));
            let (lo, hi) = interval(&boot);
            columns.push(format!("{:.3} [{lo:.2}, {hi:.2}]", auroc(&pooled, &clip_label)));
        }
        println!("  {name:<34}{:<26}{}", columns[0], columns[1]);
    }

    // The fine bricks: the same probe and the same volume report.
    if has_fine {
        let [fine_train, fine_test] = fine;
        let fits = print_scores(
            &format!("fine bricks ({} slices x 1/{FINE} x 1/{FINE} of the image), in clips that overlap the lungs: does the tumour fill the brick?", c.tubelet),
            &fine_names,
            &fine_train,
            &fine_test,
            &|meta, i| !meta.ignore[i],
            true,
            300,
            seed,
        );
        let per_patient = options.out.as_ref().map(|out| format!("{out}/fine-brick-dice.tsv"));
        let thresholds = volume_report("fine bricks", &fine_names, &fine_train, &fine_test, &fits, fine_voxels, &names, per_patient, seed)?;
        if fine_mini {
            save_probe(&options, FINE, &fine_names, &fits, &thresholds)?;
        }
        if let (Some(out), false) = (&options.out, options.patients.is_empty()) {
            write_scores(&format!("{out}/fine-token-scores.tsv"), out, &fine_names, &fine_test, &fits, &names, &options.patients)?;
        }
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

    /// V-JEPA 2.1 at its 384 pixels on a clip of 16 slices: 8 x 24 x 24 tokens,
    /// given to the probe as 8 x 16 x 16 bricks. Prints the time per clip.
    #[test]
    #[ignore = "needs tmp/weights/vjepa2.1-vitl-384.safetensors (scripts/fetch-weights.sh)"]
    fn v21_at_384_gives_bricks_on_the_fine_grid() {
        let (device, _) = crate::device();
        let path = std::env::var("DICOM_JEPA_VJEPA21").unwrap_or("tmp/weights/vjepa2.1-vitl-384.safetensors".into());
        let config = model::Config { image: 384, ..model::Config::VIT_L_256 };
        assert_eq!((config.grid(), config.tokens(16)), (24, 8 * 24 * 24));
        let encoder = model::Encoder::load(&mut weights::Checkpoint::open(&path).unwrap(), config, &device).unwrap();
        let clip: Vec<f32> = (0..3 * 16 * 384 * 384).map(|i| ((i % 977) as f32 / 977.0 + (i / (384 * 384)) as f32 / 48.0) / 2.0).collect();
        let own = encoder.forward(&clip, 16, MEAN, STD, 4);
        assert_eq!(own.dims(), [8 * 24 * 24, 1024]);
        let big = Big::Vjepa(encoder);
        for round in 0..3 {
            let started = Instant::now();
            let rows = big.tokens(&clip, 16, 8, 4, false).unwrap();
            println!("clip {round}: {:.2} s", started.elapsed().as_secs_f64());
            assert_eq!(rows.len(), 8 * FINE * FINE * 1024);
            assert!(rows.iter().all(|v| v.is_finite()));
            assert_eq!(halved(&rows, 1024).len(), 8 * GRID * GRID * 1024);
        }
    }

    #[test]
    fn rows_of_24_average_by_area_onto_16_and_8() {
        // Two layers, width 2: the value of a cell is its row, and its column.
        let (from, width) = (24usize, 2usize);
        let mut rows = Vec::new();
        for _layer in 0..2 {
            for cell in 0..from * from {
                rows.extend([(cell / from) as f32, (cell % from) as f32]);
            }
        }
        let fine = area_pooled(&rows, from, FINE, width);
        assert_eq!(fine.len(), 2 * FINE * FINE * width);
        assert!(fine.iter().all(|v| v.is_finite()));
        // Brick 0 covers cell 0 and half of cell 1: (0 + 0.5 * 1) / 1.5.
        assert!((fine[0] - 1.0 / 3.0).abs() < 1e-6);
        // Brick 1 covers half of cell 1 and cell 2: (0.5 * 1 + 2) / 1.5, as its column.
        assert!((fine[width + 1] - 5.0 / 3.0).abs() < 1e-6);
        // The second layer is the first.
        assert_eq!(fine[..FINE * FINE * width], fine[FINE * FINE * width..]);
        // Halved again, a token is the plain mean of its 3 x 3 cells: rows 0, 1, 2.
        let coarse = halved(&fine, width);
        assert_eq!(coarse.len(), 2 * GRID * GRID * width);
        assert!((coarse[0] - 1.0).abs() < 1e-6);
        assert!((coarse[(GRID * GRID - 1) * width] - 22.0).abs() < 1e-5);
        // The mean over all cells is kept, and a grid onto itself is unchanged.
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!((mean(&fine) - mean(&rows)).abs() < 1e-4);
        assert_eq!(area_pooled(&rows, from, from, width), rows);
    }

    #[test]
    fn fine_rows_average_onto_the_token_grid() {
        // One layer, width 1, the value of a brick its row: token (0, 0) is
        // the mean of rows 0 and 1 of columns 0 and 1.
        let rows: Vec<f32> = (0..FINE * FINE).map(|brick| (brick / FINE) as f32).collect();
        let tokens = halved(&rows, 1);
        assert_eq!(tokens.len(), GRID * GRID);
        assert_eq!(tokens[0], 0.5);
        assert_eq!(tokens[GRID * GRID - 1], FINE as f32 - 1.5);
    }

    #[test]
    fn brick_dice_ceiling_threshold_and_average_precision() {
        // Bricks of 10 voxels holding 10, 5 and 0 voxels of tumour: taking
        // the first gives 2*10/(10+15), the first two 2*15/(20+15).
        assert!((dice_ceiling(&[0, 10, 5], 10) - 30.0 / 35.0).abs() < 1e-12);
        assert_eq!(dice_ceiling(&[0, 0], 10), 0.0);
        // The threshold sits at the lowest score worth calling.
        let scores = [0.9, 0.1, 0.5, -1.0];
        assert_eq!(dice_threshold(&scores, &[10, 0, 5, 0], &[1.0; 4], 10), 0.5);
        // A weight of 100 on the half-filled brick's score makes it 100
        // empty bricks' worth of false alarm: not worth calling.
        assert_eq!(dice_threshold(&[0.9, 0.5, 0.4], &[10, 0, 5], &[1.0, 100.0, 1.0], 10), 0.9);
        assert_eq!(average_precision(&[0.9, 0.8, 0.1], &[true, false, true]), (1.0 + 2.0 / 3.0) / 2.0);
        assert!(average_precision(&[0.9], &[false]).is_nan());
    }

    #[test]
    fn auroc_within_groups_ignores_the_group_offset() {
        // Group 1 scores far above group 0 whatever the label; inside each
        // group the positive is on top.
        let scores = [0.1, 0.2, 10.1, 10.2];
        let labels = [false, true, false, true];
        let group = [0, 0, 1, 1];
        let rows = [0, 1, 2, 3];
        assert_eq!(auroc_within(&scores, &labels, &group, &rows), 1.0);
        assert_eq!(auroc_on(&scores, &labels, &rows), 0.75);
    }

    #[test]
    fn logistic_separates_and_cv_picks_a_penalty() {
        let mut x = Rows::new(2);
        let (mut y, mut patient) = (Vec::new(), Vec::new());
        for i in 0..60 {
            x.data.extend([i as f32, (i % 3) as f32]);
            y.push(i >= 30);
            patient.push(i % 10);
        }
        let all: Vec<usize> = (0..60).collect();
        let model = fit(&x, &y, &all, 1e-3);
        let scores: Vec<f64> = (0..60).map(|i| model.score(x.row(i))).collect();
        assert_eq!(auroc(&scores, &y), 1.0);
        let (_, penalty, cv) = fit_with_cv(&x, &y, &patient);
        assert!(PENALTIES.contains(&penalty));
        assert!(cv > 0.95, "{cv}");
    }

    #[test]
    fn bootstrap_resamples_whole_patients() {
        let patient = [3, 3, 3, 7, 7, 9];
        let sizes = bootstrap(&patient, 50, 1, &|rows| rows.len() as f64);
        // Three patients drawn each time: between 3 and 9 rows.
        assert!(sizes.iter().all(|n| (3.0..=9.0).contains(n)));
        assert!(sizes.iter().any(|n| *n != sizes[0]));
        let same = bootstrap(&patient, 50, 1, &|rows| rows.len() as f64);
        assert_eq!(sizes, same);
    }

    #[test]
    fn matching_by_height_is_found() {
        let patient = |n: usize| -> Vec<(f64, Vec<f32>)> {
            (0..n)
                .map(|i| {
                    let h = i as f64 / (n - 1) as f64;
                    (h, vec![(h * 3.0).cos() as f32, (h * 3.0).sin() as f32, 0.0])
                })
                .collect()
        };
        let a = alignment(&[patient(21), patient(11)], 0.1, &mut Rng(7));
        assert!(a.median_error <= 0.05, "{}", a.median_error);
        assert!(a.spearman > 0.99);
        assert!(a.chance_error > a.median_error);
    }
}
