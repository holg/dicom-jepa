//! Distillation: MiniJepa3D learns to give, token by token, what a large
//! frozen encoder gives for the same clip.
//!
//! `cache-teacher` runs the large encoder once over the training patients
//! and keeps its tokens, pooled onto the MiniJepa3D token grid, as 16-bit
//! floats in a folder. `distill` trains a MiniJepa3D encoder with a linear
//! layer on top to predict them; the layer is dropped when the encoder is
//! saved, so the file is an ordinary MiniJepa3D encoder.

use crate::eval::{halved, vjepa_encoder, vjepa_input, Big};
use crate::mini::{normalise_tokens, patchify, positions, Encoder, MiniConfig, Rng};
use crate::train::{also_patients, corpus_patients, input_stats, load_patient, patient_folders, split, Prepared, GRID};
use crate::volume::tubelets;
use crate::{device, Options};
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Tensor, TensorData};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// A 32-bit float as the nearest 16-bit float (ties to even); values too
/// large become infinite.
pub fn to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 255 {
        return sign | 0x7c00 | if mantissa != 0 { 0x0200 } else { 0 };
    }
    let e = exponent - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    let (kept, rest, half_way) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        let shift = (14 - e) as u32;
        let m = mantissa | 0x0080_0000;
        (m >> shift, m & ((1 << shift) - 1), 1u32 << (shift - 1))
    } else {
        (((e as u32) << 10) | (mantissa >> 13), mantissa & 0x1fff, 0x1000)
    };
    let up = rest > half_way || (rest == half_way && kept & 1 == 1);
    sign | (kept + up as u32) as u16
}

/// A 16-bit float as a 32-bit one, exactly.
pub fn from_half(half: u16) -> f32 {
    let sign = if half & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((half >> 10) & 0x1f) as i32;
    let mantissa = (half & 0x03ff) as f32;
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

/// One cached clip: the patient, its first slice, and where its tokens are.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub patient: String,
    pub start: usize,
    file: String,
    index: usize,
}

/// A folder of teacher tokens: `manifest.tsv` and one file per patient of
/// `clips * tokens * width` 16-bit floats, little-endian.
pub struct Cache {
    dir: PathBuf,
    pub tokens: usize,
    pub width: usize,
    /// What the manifest says about how the cache was made.
    pub notes: Vec<(String, String)>,
    pub entries: Vec<Entry>,
    table: Vec<f32>,
}

const MANIFEST: &str = "manifest.tsv";

/// Write one patient's clips (`starts.len() * tokens * width` values) and
/// return the name of the file.
pub fn write_patient(dir: &Path, patient: &str, values: &[f32]) -> Result<String, String> {
    let name = format!("{patient}.f16");
    let bytes: Vec<u8> = values.iter().flat_map(|v| to_half(*v).to_le_bytes()).collect();
    // Under another name first: a file with the final name is complete.
    let part = dir.join(format!("{name}.part"));
    std::fs::write(&part, bytes).map_err(|e| format!("{}: {e}", part.display()))?;
    std::fs::rename(&part, dir.join(&name)).map_err(|e| format!("{name}: {e}"))?;
    Ok(name)
}

/// Write the manifest: `# key<TAB>value` lines, then one line per clip.
pub fn write_manifest(dir: &Path, notes: &[(&str, String)], clips: &[(String, Vec<usize>)]) -> Result<(), String> {
    let mut text = String::new();
    for (key, value) in notes {
        text.push_str(&format!("# {key}\t{value}\n"));
    }
    text.push_str("patient\tstart slice\tfile\tclip in file\n");
    for (patient, starts) in clips {
        for (index, start) in starts.iter().enumerate() {
            text.push_str(&format!("{patient}\t{start}\t{patient}.f16\t{index}\n"));
        }
    }
    std::fs::write(dir.join(MANIFEST), text).map_err(|e| format!("{}: {e}", dir.join(MANIFEST).display()))
}

impl Cache {
    pub fn open(dir: &str) -> Result<Cache, String> {
        let path = Path::new(dir).join(MANIFEST);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e} (written by cache-teacher)", path.display()))?;
        let mut notes = Vec::new();
        let mut entries = Vec::new();
        for line in text.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            if let Some(key) = line.strip_prefix("# ") {
                let (key, value) = key.split_once('\t').ok_or_else(|| format!("{}: bad line {line}", path.display()))?;
                notes.push((key.to_string(), value.to_string()));
            } else if fields.len() == 4 && fields[0] != "patient" {
                let number = |text: &str| text.parse::<usize>().map_err(|_| format!("{}: bad line {line}", path.display()));
                entries.push(Entry { patient: fields[0].into(), start: number(fields[1])?, file: fields[2].into(), index: number(fields[3])? });
            }
        }
        let note = |key: &str| {
            notes.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.parse::<usize>().ok()).ok_or_else(|| format!("{}: no {key}", path.display()))
        };
        let (tokens, width) = (note("tokens")?, note("width")?);
        if entries.is_empty() {
            return Err(format!("{}: no clips", path.display()));
        }
        Ok(Cache { dir: dir.into(), tokens, width, notes, entries, table: (0..=u16::MAX).map(from_half).collect() })
    }

    pub fn note(&self, key: &str) -> Option<&str> {
        self.notes.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// The tokens of one clip, added to `out`: `tokens * width` values.
    pub fn read(&self, entry: &Entry, out: &mut Vec<f32>) -> Result<(), String> {
        let path = self.dir.join(&entry.file);
        let size = self.tokens * self.width * 2;
        let mut bytes = vec![0u8; size];
        let mut file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        file.seek(SeekFrom::Start((entry.index * size) as u64))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| format!("{}: clip {}: {e}", path.display(), entry.index))?;
        out.extend(bytes.chunks_exact(2).map(|b| self.table[u16::from_le_bytes([b[0], b[1]]) as usize]));
        Ok(())
    }
}

/// `cache-teacher <corpus> --hold-out K --vjepa weights --out dir`: the
/// large encoder's tokens for the clips of every training patient.
pub fn cache_command(mut options: Options) -> Result<(), String> {
    let hold_out = options.hold_out.ok_or("cache-teacher needs --hold-out K: the held-out patients are left out of the cache")?;
    let out = options.out.clone().ok_or("cache-teacher needs --out dir")?;
    let (device, backend) = device();
    let Some(encoder) = vjepa_encoder(&mut options, &device)? else {
        return Err("cache-teacher needs --vjepa weights.safetensors".into());
    };
    let Big::Vjepa(model) = &encoder else {
        return Err("cache-teacher takes a V-JEPA encoder".into());
    };
    if options.vjepa_size != 256 {
        return Err("cache-teacher works at 256 pixels: the cache does not record another size".into());
    }
    let c = MiniConfig::DEFAULT;
    let (gd, gh, gw) = c.grid();
    if model.config.grid() != 2 * GRID || (gh, gw) != (GRID, GRID) || c.frames / model.config.tubelet != gd {
        return Err("the teacher's tokens do not pool onto the MiniJepa3D token grid".into());
    }
    let (large, wide) = (encoder.image(), encoder.wide());
    // With --fine the teacher's own tokens are kept: four per MiniJepa3D token.
    let side = if options.fine { 2 * GRID } else { GRID };
    let tokens = gd * side * side;
    let stride = options.stride.unwrap_or(8);
    println!("teacher     {}, frozen, on {backend}: {}", encoder.family(), vjepa_input(&options));
    println!(
        "            {} x {large} x {large} per clip; {} x {} x {} tokens of {wide}{}",
        c.frames,
        gd,
        2 * GRID,
        2 * GRID,
        if options.fine { ", kept as they are".to_string() } else { format!(" averaged 2 x 2 in plane onto {gd} x {gh} x {gw}") }
    );

    let (patients, step_mm) = corpus_patients(&options, &c)?;
    let grid = patients.first().map(|p| p.grid).ok_or("no patient")?;
    let names: Vec<String> = patients.into_iter().map(|p| p.prepared.label).collect();
    let (mut training, _) = split(names.clone(), hold_out, |n| n.as_str())?;
    let mut folders = patient_folders(&options.study)?;
    // --also: patients of a second folder, none held out, slices averaged
    // to the corpus step. They follow the corpus's training patients.
    let corpus_training = training.len();
    for (folder, patient) in also_patients(&mut options, &c, step_mm, grid, &names, None)? {
        training.push(patient.prepared.label);
        folders.push(folder);
    }
    let dir = Path::new(&out);
    std::fs::create_dir_all(dir).map_err(|e| format!("{out}: {e}"))?;

    let started = Instant::now();
    let mut clips: Vec<(String, Vec<usize>)> = Vec::new();
    let (mut made, mut kept, mut bytes) = (0usize, 0usize, 0u64);
    for (index, name) in training.iter().enumerate() {
        let folder = folders.iter().find(|f| f.file_name().and_then(|n| n.to_str()) == Some(name.as_str())).ok_or("a patient folder is gone")?;
        options.regrid = (index >= corpus_training).then_some(step_mm);
        let mut patient = load_patient(folder, &options, &c, Some(large))?;
        let cuts = tubelets(patient.prepared.depth, c.frames, stride);
        let size = (cuts.len() * tokens * wide * 2) as u64;
        let file = dir.join(format!("{name}.f16"));
        if std::fs::metadata(&file).is_ok_and(|m| m.len() == size) {
            kept += 1;
        } else {
            let data = patient.large.take().ok_or_else(|| format!("{name}: no stack at {large} pixels"))?;
            let frame = large * large * options.vjepa_windows.len().max(1);
            let mut values = Vec::with_capacity(cuts.len() * tokens * wide);
            for cut in &cuts {
                let rows = encoder.tokens(&data[cut.start * frame..cut.end * frame], c.frames, gd, options.head_chunk, false)?;
                match options.fine {
                    true => values.extend(rows),
                    false => values.extend(halved(&rows, wide)),
                }
            }
            write_patient(dir, name, &values)?;
            made += 1;
            if made % 20 == 0 {
                println!("  {} of {} patients, {:.0} s", made + kept, training.len(), started.elapsed().as_secs_f64());
            }
        }
        bytes += size;
        clips.push((name.clone(), cuts.iter().map(|cut| cut.start).collect()));
    }
    let count: usize = clips.iter().map(|(_, starts)| starts.len()).sum();
    let windows = options.vjepa_windows.iter().map(|w| format!("{}/{}", w.center, w.width)).collect::<Vec<_>>().join(" ");
    let notes = [
        ("teacher", encoder.family().to_string()),
        ("weights", options.vjepa.clone().unwrap_or_default()),
        ("input", vjepa_input(&options)),
        ("windows", windows),
        ("image", large.to_string()),
        ("frames", c.frames.to_string()),
        ("stride", stride.to_string()),
        ("tokens", tokens.to_string()),
        ("grid", format!("{gd} x {side} x {side}")),
        ("width", wide.to_string()),
        ("values", "16-bit floats, little-endian".to_string()),
        (
            "patients",
            format!(
                "{corpus_training} training patients, {} to {}; {hold_out} held out and not in the cache{}",
                training[0],
                training[corpus_training - 1],
                match &options.also {
                    Some(also) => format!("; and {} of {also}", training.len() - corpus_training),
                    None => String::new(),
                }
            ),
        ),
    ];
    write_manifest(dir, &notes, &clips)?;
    println!(
        "cache       {out}: {count} clips of {} patients every {stride} slices, {:.2} GB; {made} patients encoded in {:.0} s, {kept} already there",
        training.len(),
        bytes as f64 / 1e9,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// What `distill` trains: the encoder, and the layer that takes its tokens
/// to the teacher's width. Only the encoder is saved.
#[derive(Module, Debug)]
pub struct Student {
    pub encoder: Encoder,
    pub head: Linear,
}

impl Student {
    pub fn new(c: &MiniConfig, wide: usize, device: &Device) -> Student {
        Student { encoder: Encoder::new(c, device), head: LinearConfig::new(c.width, wide).init(device) }
    }

    /// The encoder's tokens and their image at the teacher's width.
    pub fn forward(&self, patches: Tensor<3>, positions: Tensor<3>, heads: usize) -> (Tensor<3>, Tensor<3>) {
        let tokens = self.encoder.forward(patches, positions, None, heads);
        (tokens.clone(), self.head.forward(tokens))
    }
}

/// The distillation loss and its two parts, each a mean over all tokens:
/// `1 - cosine(predicted, target)` and `|predicted - target|`. The target
/// is the teacher's token with its own mean taken off and divided by its
/// own standard deviation over its dimensions.
pub fn distill_loss(predicted: Tensor<3>, teacher: Tensor<3>) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let target = normalise_tokens(teacher);
    let dot = (predicted.clone() * target.clone()).sum_dim(2);
    let norms = (predicted.clone().powi_scalar(2).sum_dim(2).sqrt() + 1e-6) * (target.clone().powi_scalar(2).sum_dim(2).sqrt() + 1e-6);
    let cosine = (dot / norms).mean();
    let distance = (predicted - target).abs().mean();
    (cosine.clone().neg().add_scalar(1.0) + distance.clone(), cosine, distance)
}

/// `tr(S)^2 / tr(S^2)` of the covariance `S` of `rows` (`width` values
/// each): how many dimensions the rows use, between 1 and `width`.
pub fn effective_rank(rows: &[f32], width: usize) -> f64 {
    let n = (rows.len() / width).max(1) as f64;
    let mut mean = vec![0f64; width];
    for row in rows.chunks_exact(width) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += *v as f64 / n;
        }
    }
    let mut cov = vec![0f64; width * width];
    let mut centred = vec![0f64; width];
    for row in rows.chunks_exact(width) {
        for ((c, v), m) in centred.iter_mut().zip(row).zip(&mean) {
            *c = *v as f64 - m;
        }
        for (i, a) in centred.iter().enumerate() {
            for (s, b) in cov[i * width..(i + 1) * width].iter_mut().zip(&centred) {
                *s += a * b / n;
            }
        }
    }
    let trace: f64 = (0..width).map(|i| cov[i * width + i]).sum();
    let squares: f64 = cov.iter().map(|v| v * v).sum();
    if squares > 0.0 {
        trace * trace / squares
    } else {
        0.0
    }
}

fn scalar(t: Tensor<1>) -> Result<f32, String> {
    t.into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?.first().copied().ok_or_else(|| "empty tensor".to_string())
}

/// `distill <corpus> --hold-out K --cache dir --save encoder.safetensors`
pub fn distill_command(mut options: Options) -> Result<(), String> {
    let hold_out = options.hold_out.ok_or("distill needs --hold-out K, as the cache was made")?;
    let cache = Cache::open(options.cache.as_deref().ok_or("distill needs --cache dir, written by cache-teacher")?)?;
    let windows = options.windows();
    let patch = options.patch.unwrap_or(MiniConfig::DEFAULT.patch);
    let image = options.image.unwrap_or(MiniConfig::DEFAULT.image);
    if patch == 0 || image % patch != 0 {
        return Err(format!("--patch {patch} does not divide the image of {image} pixels"));
    }
    // One attention head per 64 values of a token, as in the default.
    let width = options.width.unwrap_or(MiniConfig::DEFAULT.width);
    if width % 64 != 0 {
        return Err(format!("--width {width} is not a multiple of 64"));
    }
    let depth = options.blocks.unwrap_or(MiniConfig::DEFAULT.depth);
    if depth > 64 {
        return Err("--blocks: at most 64".into());
    }
    let c = MiniConfig { channels: windows.len(), image, patch, width, heads: width / 64, depth, ..MiniConfig::DEFAULT };
    if cache.tokens != c.tokens() {
        let (gd, gh, gw) = c.grid();
        return Err(format!(
            "the cache has {} tokens per clip, MiniJepa3D with patches of {patch} has {} ({gd} x {gh} x {gw}); cache-teacher --fine goes with --patch 8",
            cache.tokens,
            c.tokens()
        ));
    }
    let (patients, step_mm) = corpus_patients(&options, &c)?;
    let grid = patients.first().map(|p| p.grid).ok_or("no patient")?;
    let names: Vec<String> = patients.iter().map(|p| p.prepared.label.clone()).collect();
    let prepared: Vec<Prepared> = patients.into_iter().map(|p| p.prepared).collect();
    let (mut training, held_out) = split(prepared, hold_out, |p| p.label.as_str())?;
    training.extend(also_patients(&mut options, &c, step_mm, grid, &names, None)?.into_iter().map(|(_, p)| p.prepared));
    // Every cached clip must belong to a training patient and lie inside it.
    let mut clips = Vec::with_capacity(cache.entries.len());
    for entry in &cache.entries {
        if held_out.iter().any(|h| h.label == entry.patient) {
            return Err(format!("the cache holds {}, a held-out patient", entry.patient));
        }
        let stack = training.iter().position(|t| t.label == entry.patient).ok_or_else(|| format!("{}: in the cache, not among the training patients", entry.patient))?;
        if entry.start + c.frames > training[stack].depth {
            return Err(format!("{}: the cached clip at slice {} does not fit the stack", entry.patient, entry.start));
        }
        clips.push(stack);
    }
    let cached: std::collections::BTreeSet<usize> = clips.iter().copied().collect();
    let stats = input_stats(&training, &c);
    for (window, (mean, std)) in windows.iter().zip(&stats) {
        println!("input       window {}/{}: mean {mean:.4}, standard deviation {std:.4}", window.center, window.width);
    }
    // Larger inputs are held as 16-bit floats: four times the pixels would
    // not fit beside the model otherwise. The default size stays as it was.
    let compact: Vec<Vec<u16>> = if image > MiniConfig::DEFAULT.image {
        training.iter_mut().map(|t| std::mem::take(&mut t.data).into_iter().map(to_half).collect()).collect()
    } else {
        Vec::new()
    };
    let mut unpacked: Vec<f32> = Vec::new();
    println!(
        "teacher     {} ({}); {} clips of {} training patients from the cache, tokens of {}",
        cache.note("teacher").unwrap_or("?"),
        cache.note("input").unwrap_or("?"),
        clips.len(),
        cached.len(),
        cache.width
    );

    let (plain, backend) = device();
    let device = plain.autodiff();
    device.seed(options.seed);
    let mut rng = Rng(options.seed.max(1) ^ 0x9E37_79B9_7F4A_7C15);
    let mut model = Student::new(&c, cache.width, &device);
    let pos = positions(&c, c.width, &device);
    println!(
        "model       MiniJepa3D on {backend}: {} tokens of {} from patches of {}, encoder {} blocks; {} parameters, and {} in the layer to {} that is not saved",
        c.tokens(),
        c.width,
        c.patch,
        c.depth,
        model.encoder.num_params(),
        model.head.num_params(),
        cache.width
    );
    println!("loss        mean over all tokens of 1 - cosine(predicted, target) plus mean of |predicted - target|;");
    println!("            target: the teacher's token, standardised over its {} dimensions. No mask, no predictor, no SADL.", cache.width);

    let mut optimizer = AdamWConfig::new().with_weight_decay(0.05).init();
    let frame = c.frame_len();
    let warmup = (options.steps / 10).max(1);
    let log_every = (options.steps / 15).max(1);
    let started = Instant::now();
    let (mut first, mut last) = (None, (0f32, 0f32));
    for step in 0..options.steps {
        let mut patches = Vec::with_capacity(options.batch * c.tokens() * c.patch_len());
        let mut wanted = Vec::with_capacity(options.batch * cache.tokens * cache.width);
        for _ in 0..options.batch {
            let pick = rng.below(clips.len());
            let (entry, stack) = (&cache.entries[pick], &training[clips[pick]]);
            let range = entry.start * frame..(entry.start + c.frames) * frame;
            match compact.get(clips[pick]) {
                Some(halves) => {
                    unpacked.clear();
                    unpacked.extend(halves[range].iter().map(|h| from_half(*h)));
                    patchify(&unpacked, &c, &stats, &mut patches);
                }
                None => patchify(&stack.data[range], &c, &stats, &mut patches),
            }
            cache.read(entry, &mut wanted)?;
        }
        let patches = Tensor::<3>::from_data(TensorData::new(patches, [options.batch, c.tokens(), c.patch_len()]), &device);
        let teacher = Tensor::<3>::from_data(TensorData::new(wanted, [options.batch, cache.tokens, cache.width]), &device);
        let (tokens, predicted) = model.forward(patches, pos.clone(), c.heads);
        let (loss, cosine, distance) = distill_loss(predicted, teacher);

        let progress = step as f64 / options.steps as f64;
        let lr = if step < warmup {
            options.lr.unwrap_or(5e-4) * (step + 1) as f64 / warmup as f64
        } else {
            options.lr.unwrap_or(5e-4) * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()))
        };
        if step % log_every == 0 || step + 1 == options.steps {
            last = (scalar(loss.clone())?, scalar(cosine)?);
            first.get_or_insert(last);
            let rows: Vec<f32> = tokens.into_data().try_to_vec().map_err(|e| format!("{e:?}"))?;
            println!(
                "step {step:>5}  loss {:.4}  cosine to the teacher {:+.4}  distance {:.4}  effective rank {:.1}  lr {lr:.2e}  {:.1} s",
                last.0,
                last.1,
                scalar(distance)?,
                effective_rank(&rows, c.width),
                started.elapsed().as_secs_f64()
            );
            if !last.0.is_finite() {
                return Err("the loss is not finite".into());
            }
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(lr, model, grads);
    }
    device.sync().map_err(|e| format!("{e:?}"))?;
    let seconds = started.elapsed().as_secs_f64();
    println!("trained     {} steps of {} clips in {seconds:.1} s ({:.1} steps/s)", options.steps, options.batch, options.steps as f64 / seconds);
    let first = first.unwrap_or(last);
    println!(
        "verdict     loss {:.4} -> {:.4} ({}); cosine to the teacher {:+.4} -> {:+.4}",
        first.0,
        last.0,
        if last.0 < first.0 * 0.9 { "falling" } else { "NOT falling" },
        first.1,
        last.1
    );
    if let Some(path) = &options.save {
        let saved = crate::mini::Saved { config: c, stats: stats.clone(), windows: windows.clone() };
        let notes = [
            ("steps", options.steps.to_string()),
            ("batch", options.batch.to_string()),
            ("seed", options.seed.to_string()),
            ("trained_on", format!("{} cached clips of {} patients from {}", clips.len(), cached.len(), options.study)),
            ("final_loss", last.0.to_string()),
            ("distilled_from", format!("{}; {}", cache.note("teacher").unwrap_or("?"), cache.note("input").unwrap_or("?"))),
            ("teacher_cosine", last.1.to_string()),
        ];
        crate::mini::save_encoder(&model.encoder, &saved, &notes, path)?;
        println!("saved       the encoder, without the layer to {}, to {path}", cache.width);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::FINE;

    #[test]
    fn half_floats_round_to_nearest_and_read_back() {
        for (value, bits) in [(0.0f32, 0u16), (1.0, 0x3c00), (-2.0, 0xc000), (0.5, 0x3800), (65504.0, 0x7bff), (1e9, 0x7c00), (6.1035156e-5, 0x0400)] {
            assert_eq!(to_half(value), bits, "{value}");
        }
        // The smallest step below 1 is 2^-11: half of it rounds to even.
        assert_eq!(to_half(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(to_half(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        assert_eq!(from_half(0x0001), 2f32.powi(-24));
        assert!(from_half(0x7e00).is_nan() && to_half(f32::NAN) & 0x7c00 == 0x7c00);
        // Every finite 16-bit float survives the way there and back.
        for half in 0..=u16::MAX {
            let value = from_half(half);
            if value.is_finite() {
                assert_eq!(to_half(value), half);
            }
        }
        // Values of the size of tokens come back within 16-bit precision.
        let mut rng = Rng(5);
        for _ in 0..20000 {
            let value = (rng.unit() - 0.5) * 40.0;
            let back = from_half(to_half(value));
            assert!((back - value).abs() <= value.abs() * 2f32.powi(-11) + 2f32.powi(-24), "{value} -> {back}");
        }
    }

    #[test]
    fn pooling_is_the_probe_s_and_averages_two_by_two() {
        // An 8 x 16 x 16 grid of 3 values per token, as V-JEPA gives it.
        let (layers, width) = (8, 3);
        let rows: Vec<f32> = (0..layers * FINE * FINE * width).map(|i| ((i * 37) % 101) as f32).collect();
        let pooled = halved(&rows, width);
        assert_eq!(pooled.len(), layers * GRID * GRID * width);
        let at = |layer: usize, r: usize, c: usize, k: usize| rows[((layer * FINE + r) * FINE + c) * width + k];
        for (layer, r, c, k) in [(0, 0, 0, 0), (3, 5, 2, 1), (7, 7, 7, 2)] {
            let mean = (at(layer, 2 * r, 2 * c, k) + at(layer, 2 * r, 2 * c + 1, k) + at(layer, 2 * r + 1, 2 * c, k) + at(layer, 2 * r + 1, 2 * c + 1, k)) / 4.0;
            assert!((pooled[((layer * GRID + r) * GRID + c) * width + k] - mean).abs() < 1e-4);
        }
    }

    #[test]
    fn a_cache_reads_back_the_clip_it_was_asked_for() {
        let dir = std::env::temp_dir().join(format!("dicom-jepa-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (tokens, width) = (4, 6);
        // Every value says which patient, clip, token and dimension it is.
        let value = |patient: usize, clip: usize, i: usize| patient as f32 * 100.0 + clip as f32 * 10.0 + i as f32 * 0.123;
        let patients = [("A", vec![0usize, 8, 16]), ("B", vec![0, 8])];
        for (p, (name, starts)) in patients.iter().enumerate() {
            let values: Vec<f32> = (0..starts.len()).flat_map(|clip| (0..tokens * width).map(move |i| value(p, clip, i))).collect();
            write_patient(&dir, name, &values).unwrap();
        }
        let listed: Vec<(String, Vec<usize>)> = patients.iter().map(|(n, s)| (n.to_string(), s.clone())).collect();
        write_manifest(&dir, &[("tokens", tokens.to_string()), ("width", width.to_string()), ("teacher", "a test".into())], &listed).unwrap();

        let cache = Cache::open(dir.to_str().unwrap()).unwrap();
        assert_eq!((cache.tokens, cache.width, cache.entries.len()), (tokens, width, 5));
        assert_eq!(cache.note("teacher"), Some("a test"));
        let names: Vec<(&str, usize)> = cache.entries.iter().map(|e| (e.patient.as_str(), e.start)).collect();
        assert_eq!(names, [("A", 0), ("A", 8), ("A", 16), ("B", 0), ("B", 8)]);
        // Read out of order: each entry gives its own clip.
        for (entry, (p, clip)) in [(4, (1, 1)), (1, (0, 1)), (3, (1, 0)), (2, (0, 2))] {
            let mut out = Vec::new();
            cache.read(&cache.entries[entry], &mut out).unwrap();
            assert_eq!(out.len(), tokens * width);
            for (i, v) in out.iter().enumerate() {
                let wanted = value(p, clip, i);
                assert!((v - wanted).abs() <= wanted.abs() * 2f32.powi(-11) + 1e-6, "{v} against {wanted}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_student_learns_and_its_saved_encoder_has_no_extra_layer() {
        let (device, _) = device();
        let device = device.autodiff();
        device.seed(1);
        let c = MiniConfig { channels: 1, frames: 4, image: 8, tubelet: 2, patch: 4, width: 12, depth: 1, heads: 3, ..MiniConfig::DEFAULT };
        let wide = 20;
        let mut model = Student::new(&c, wide, &device);
        let pos = positions(&c, c.width, &device);
        let mut rng = Rng(9);
        let batch = 4;
        let input: Vec<f32> = (0..batch * c.tokens() * c.patch_len()).map(|_| rng.unit() - 0.5).collect();
        let teacher: Vec<f32> = (0..batch * c.tokens() * wide).map(|_| rng.unit() * 3.0).collect();
        let patches = || Tensor::<3>::from_data(TensorData::new(input.clone(), [batch, c.tokens(), c.patch_len()]), &device);
        let target = || Tensor::<3>::from_data(TensorData::new(teacher.clone(), [batch, c.tokens(), wide]), &device);
        let values = |t: Tensor<3>| -> Vec<f32> { t.into_data().try_to_vec().unwrap() };

        // A prediction equal to the standardised target: cosine 1, loss 0.
        let (loss, cosine, distance) = distill_loss(normalise_tokens(target()), target());
        assert!(scalar(loss).unwrap().abs() < 1e-3 && (scalar(cosine).unwrap() - 1.0).abs() < 1e-3 && scalar(distance).unwrap() < 1e-3);

        let before = values(model.encoder.forward(patches(), pos.clone(), None, c.heads));
        let mut optimizer = AdamWConfig::new().init();
        let mut losses = Vec::new();
        for step in 0..30 {
            let (_, predicted) = model.forward(patches(), pos.clone(), c.heads);
            let (loss, _, _) = distill_loss(predicted, target());
            losses.push(scalar(loss.clone()).unwrap());
            let grads = loss.backward();
            if step == 0 {
                let head: Vec<f32> = model.head.weight.grad(&grads).expect("a gradient for the layer").into_data().try_to_vec().unwrap();
                assert!(head.iter().all(|v| v.is_finite()) && head.iter().any(|v| *v != 0.0));
            }
            let grads = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(1e-2, model, grads);
        }
        assert!(losses.iter().all(|l| l.is_finite()));
        assert!(losses[29] < losses[0] * 0.9, "{losses:?}");
        // The encoder itself moved: the gradient reached it through the layer.
        let after = values(model.encoder.forward(patches(), pos.clone(), None, c.heads));
        assert!(after.iter().all(|v| v.is_finite()));
        assert!(after.iter().zip(&before).any(|(a, b)| (a - b).abs() > 1e-3));

        // Saved and read back the way `align` and `probe` read an encoder:
        // the same tokens of width 12, and no tensor of the layer's shape.
        let dir = std::env::temp_dir().join(format!("dicom-jepa-distill-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("student.safetensors");
        let saved = crate::mini::Saved { config: c, stats: vec![(0.0, 1.0)], windows: vec![crate::volume::Window::SOFT_TISSUE] };
        crate::mini::save_encoder(&model.encoder, &saved, &[("distilled_from", "a test".into())], path.to_str().unwrap()).unwrap();
        let (plain, _) = crate::device();
        let (loaded, read) = crate::mini::load_encoder(path.to_str().unwrap(), &plain).unwrap();
        assert_eq!(read.config.width, 12);
        assert_eq!(loaded.num_params(), model.encoder.num_params());
        assert_eq!(loaded.num_params() + model.head.num_params(), model.num_params());
        let again: Vec<f32> = loaded
            .forward(Tensor::<3>::from_data(TensorData::new(input.clone(), [batch, c.tokens(), c.patch_len()]), &plain), positions(&c, c.width, &plain), None, c.heads)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_eq!(again.len(), batch * c.tokens() * 12);
        assert!(again.iter().zip(&after).all(|(a, b)| (a - b).abs() < 1e-4));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn patches_of_8_give_the_teacher_s_grid_in_the_teacher_s_order() {
        let c = MiniConfig { channels: 3, patch: 8, depth: 1, ..MiniConfig::DEFAULT };
        assert_eq!(c.grid(), (8, FINE, FINE));
        // One pixel set, in the second channel: the only patch that is not
        // zero is the one at (slice pair, row of 16, column of 16), counted
        // as the teacher's tokens and `halved` count them.
        let (slice, y, x) = (5, 43, 90);
        let mut clip = vec![0f32; c.frames * c.frame_len()];
        clip[((slice * c.channels + 1) * c.image + y) * c.image + x] = 1.0;
        let mut patches = Vec::new();
        patchify(&clip, &c, &[(0.0, 1.0); 3], &mut patches);
        let lit: Vec<usize> = patches.chunks_exact(c.patch_len()).enumerate().filter(|(_, p)| p.iter().any(|v| *v != 0.0)).map(|(i, _)| i).collect();
        let token = (slice / 2 * FINE + y / 8) * FINE + x / 8;
        assert_eq!(lit, [token]);
        // Averaged 2 x 2, that token lands on the MiniJepa3D token over the
        // same pixels.
        let rows: Vec<f32> = (0..c.tokens()).map(|i| (i == token) as u8 as f32).collect();
        let coarse = halved(&rows, 1);
        let at: Vec<usize> = coarse.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, _)| i).collect();
        assert_eq!(at, [(slice / 2 * GRID + y / 16) * GRID + x / 16]);

        // The encoder gives one token of 192 per patch, and reads back with
        // its patch size.
        let (device, _) = device();
        let encoder = Encoder::new(&c, &device).no_grad();
        let input = Tensor::<3>::from_data(TensorData::new(patches.clone(), [1, c.tokens(), c.patch_len()]), &device);
        let out = encoder.forward(input.clone(), positions(&c, c.width, &device), None, c.heads);
        assert_eq!(out.dims(), [1, 8 * FINE * FINE, 192]);
        let dir = std::env::temp_dir().join(format!("dicom-jepa-fine-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fine.safetensors");
        let windows = vec![crate::volume::Window::SOFT_TISSUE; 3];
        crate::mini::save_encoder(&encoder, &crate::mini::Saved { config: c, stats: vec![(0.0, 1.0); 3], windows }, &[], path.to_str().unwrap()).unwrap();
        let (loaded, read) = crate::mini::load_encoder(path.to_str().unwrap(), &device).unwrap();
        assert_eq!((read.config.patch, read.config.grid()), (8, (8, FINE, FINE)));
        let a: Vec<f32> = out.into_data().try_to_vec().unwrap();
        let b: Vec<f32> = loaded.forward(input, positions(&c, c.width, &device), None, c.heads).into_data().try_to_vec().unwrap();
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-4));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn effective_rank_counts_the_dimensions_in_use() {
        // Two dimensions vary equally, the third never: rank 2.
        let rows: Vec<f32> = (0..400).flat_map(|i| [((i % 2) as f32) * 2.0 - 1.0, ((i / 2 % 2) as f32) * 2.0 - 1.0, 7.0]).collect();
        assert!((effective_rank(&rows, 3) - 2.0).abs() < 1e-6);
    }
}
