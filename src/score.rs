//! `dicom-jepa score`: one CT through a saved MiniJepa3D encoder and the
//! linear probe that `probe --out` wrote beside its tables. Nothing is
//! fitted here and no contour is read: the scan may be one the probe has
//! never seen.
//!
//! The output is research output on public data: not a medical device and
//! not for diagnosis.

use crate::eval::{halved, lung_range, Mini, BODY_HU};
use crate::mini::load_encoder;
use crate::train::{load_patient, FINE, GRID};
use crate::volume::tubelets;
use crate::{device, Options};
use std::collections::BTreeMap;
use std::time::Instant;

const FORMAT: &str = "dicom-jepa probe 1";

/// A probe as `probe --out` leaves it: the logistic fit on one encoder's
/// tokens, the score above which a brick is called, and which encoder.
#[derive(Debug, PartialEq)]
pub(crate) struct SavedProbe {
    /// Bricks per image side: the token grid or the fine one.
    pub grid: usize,
    pub threshold: f64,
    /// FNV-1a of the encoder file the probe was fitted on.
    pub encoder: u64,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub weights: Vec<f32>,
    pub bias: f32,
}

/// FNV-1a over the bytes of a file, to tell one encoder from another.
pub(crate) fn fingerprint(path: &str) -> Result<u64, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x0100_0000_01b3)))
}

impl SavedProbe {
    pub(crate) fn score(&self, row: &[f32]) -> f64 {
        let mut sum = self.bias;
        for j in 0..row.len() {
            sum += self.weights[j] * (row[j] - self.mean[j]) * self.scale[j];
        }
        sum as f64
    }

    /// Lines of `key<tab>value`; numbers in the shortest form that reads
    /// back to the same value.
    pub(crate) fn to_text(&self) -> String {
        let list = |v: &[f32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        format!(
            "format\t{FORMAT}\ngrid\t{}\nwidth\t{}\nthreshold\t{}\nencoder\t{:016x}\nbias\t{}\nmean\t{}\nscale\t{}\nweights\t{}\n",
            self.grid,
            self.weights.len(),
            self.threshold,
            self.encoder,
            self.bias,
            list(&self.mean),
            list(&self.scale),
            list(&self.weights)
        )
    }

    pub(crate) fn from_text(text: &str) -> Result<SavedProbe, String> {
        let fields: BTreeMap<&str, &str> = text.lines().filter_map(|l| l.split_once('\t')).collect();
        let field = |key: &str| fields.get(key).copied().ok_or_else(|| format!("no {key}"));
        if field("format")? != FORMAT {
            return Err("not a probe written by dicom-jepa probe --out".into());
        }
        let list = |key: &str| -> Result<Vec<f32>, String> {
            field(key)?.split(' ').map(|v| v.parse::<f32>().map_err(|_| format!("bad {key}"))).collect()
        };
        let probe = SavedProbe {
            grid: field("grid")?.parse().map_err(|_| "bad grid")?,
            threshold: field("threshold")?.parse().map_err(|_| "bad threshold")?,
            encoder: u64::from_str_radix(field("encoder")?, 16).map_err(|_| "bad encoder")?,
            mean: list("mean")?,
            scale: list("scale")?,
            weights: list("weights")?,
            bias: field("bias")?.parse().map_err(|_| "bad bias")?,
        };
        let width: usize = field("width")?.parse().map_err(|_| "bad width")?;
        if [probe.mean.len(), probe.scale.len(), probe.weights.len()] != [width; 3] {
            return Err("mean, scale and weights do not have the stated width".into());
        }
        if probe.grid != GRID && probe.grid != FINE {
            return Err(format!("grid {} is neither {GRID} nor {FINE}", probe.grid));
        }
        Ok(probe)
    }
}

/// One brick of the scan: the first of its slices, its row and column on
/// the grid, and the mean of its scores over the clips that hold it.
#[derive(Debug, PartialEq)]
pub(crate) struct Brick {
    pub place: [usize; 3],
    pub score: f64,
}

/// The mean score per place of `(place, score)` rows, in order of place.
pub(crate) fn mean_per_place(rows: &[([usize; 3], f64)]) -> Vec<Brick> {
    let mut sums: BTreeMap<[usize; 3], (f64, usize)> = BTreeMap::new();
    for (place, score) in rows {
        let entry = sums.entry(*place).or_insert((0.0, 0));
        *entry = (entry.0 + score, entry.1 + 1);
    }
    sums.into_iter().map(|(place, (sum, n))| Brick { place, score: sum / n as f64 }).collect()
}

pub fn score_command(mut options: Options) -> Result<(), String> {
    let started = Instant::now();
    let mini_path = options.mini.clone().ok_or("score needs --mini encoder.safetensors")?;
    let probe_path = options.probe.clone().ok_or("score needs --probe probe.txt, written by probe --out")?;
    let text = std::fs::read_to_string(&probe_path).map_err(|e| format!("{probe_path}: {e}"))?;
    let probe = SavedProbe::from_text(&text).map_err(|e| format!("{probe_path}: {e}"))?;
    if fingerprint(&mini_path)? != probe.encoder {
        return Err(format!("{probe_path} was fitted on another encoder than {mini_path}"));
    }
    let (device, backend) = device();
    let (encoder, saved) = load_encoder(&mini_path, &device)?;
    options.windows = saved.windows.clone();
    let c = saved.config;
    let (gd, gh, gw) = c.grid();
    if c.width != probe.weights.len() {
        return Err(format!("the probe is {} wide, the encoder {}", probe.weights.len(), c.width));
    }
    let g = probe.grid;
    if (gh, gw) != (g, g) && !((gh, gw) == (FINE, FINE) && g == GRID) {
        return Err(format!("the probe is for a {g} x {g} grid, the encoder gives {gh} x {gw} tokens"));
    }
    let mini = Mini::new(encoder, c, saved.stats.clone(), &device);
    let loaded = Instant::now();

    let folder = std::path::PathBuf::from(&options.study);
    let patient = load_patient(&folder, &options, &c, None)?;
    if patient.fine.is_empty() {
        return Err("the image does not divide into the brick grid".into());
    }
    let depth = patient.prepared.depth;
    let lungs = lung_range(&patient).ok_or("no lungs found in the scan: the probe was fitted on clips that overlap the lungs")?;
    let stride = options.stride.unwrap_or(8);
    let cuts = tubelets(depth, c.frames, stride);
    if cuts.is_empty() {
        return Err(format!("the stack has {depth} slices, a clip needs {}", c.frames));
    }
    let read = Instant::now();
    let own = mini.tokens(&patient.prepared.data, &cuts)?;
    let tokens = if (gh, gw) == (g, g) { own } else { halved(&own, c.width) };
    let stats = if g == FINE { &patient.fine } else { &patient.coarse };
    let per_slice = g * g;
    let mut rows = Vec::new();
    for (index, cut) in cuts.iter().enumerate() {
        if !(cut.start < lungs.end && lungs.start < cut.end) {
            continue;
        }
        for d in 0..gd {
            for cell in 0..per_slice {
                let mut mean = 0f32;
                for kt in 0..c.tubelet {
                    mean += stats[((cut.start + d * c.tubelet + kt) * per_slice + cell) * 2] / c.tubelet as f32;
                }
                // Bricks in the air around the patient were never fitted.
                if mean <= BODY_HU {
                    continue;
                }
                let at = (index * gd * per_slice + d * per_slice + cell) * c.width;
                rows.push(([cut.start + d * c.tubelet, cell / g, cell % g], probe.score(&tokens[at..at + c.width])));
            }
        }
    }
    let bricks = mean_per_place(&rows);
    let scored = Instant::now();

    let name = &patient.prepared.label;
    let (rows_px, cols_px) = patient.grid;
    let side = (patient.pixel_area.sqrt() * (rows_px / g) as f64, patient.pixel_area.sqrt() * (cols_px / g) as f64);
    println!("scan        {name}: {depth} slices of {cols_px} x {rows_px}, slice step {:.2} mm; lungs in slices {} to {}", patient.step, lungs.start + 1, lungs.end);
    println!(
        "model       {mini_path}: {} tokens of {} per clip of {} slices, on {backend}; probe {probe_path}",
        c.tokens(),
        c.width,
        c.frames
    );
    println!(
        "bricks      {} x {} mm in the slice, {} slices ({:.0} mm) deep; {} scored in {} clips, in the body and in clips that overlap the lungs",
        side.1.round(),
        side.0.round(),
        c.tubelet,
        c.tubelet as f64 * patient.step,
        bricks.len(),
        cuts.iter().filter(|cut| cut.start < lungs.end && lungs.start < cut.end).count()
    );
    let flagged: Vec<&Brick> = bricks.iter().filter(|b| b.score >= probe.threshold).collect();
    match (flagged.iter().map(|b| b.place[0]).min(), flagged.iter().map(|b| b.place[0]).max()) {
        (Some(first), Some(last)) => {
            let best = bricks.iter().max_by(|a, b| a.score.total_cmp(&b.score)).map_or(0, |b| b.place[0]);
            println!(
                "flagged     {} bricks at or above {:.2}, in slices {} to {}; the highest score is in slices {} to {}",
                flagged.len(),
                probe.threshold,
                first + 1,
                last + c.tubelet,
                best + 1,
                best + c.tubelet
            );
        }
        _ => println!("flagged     no brick at or above {:.2}", probe.threshold),
    }
    println!("            a flagged brick says where the probe leans towards tumour, not how large a tumour is");
    if let Some(path) = &options.out {
        let mut text = String::from("patient\tslice\trow\tcol\tscore\tflagged\n");
        for b in &bricks {
            text.push_str(&format!("{name}\t{}\t{}\t{}\t{:.4}\t{}\n", b.place[0], b.place[1], b.place[2], b.score, (b.score >= probe.threshold) as u8));
        }
        if let Some(parent) = std::path::Path::new(path).parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{path}: {e}"))?;
        }
        std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))?;
        println!("scores      one line per brick (slice counted from 0, the first of its {}): {path}", c.tubelet);
    }
    println!(
        "time        model {:.1} s, reading the scan {:.1} s, encoder and probe {:.1} s",
        (loaded - started).as_secs_f64(),
        (read - loaded).as_secs_f64(),
        (scored - read).as_secs_f64()
    );
    println!("note        research output on public data; not a medical device, not for diagnosis");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe() -> SavedProbe {
        SavedProbe {
            grid: FINE,
            threshold: 3.79,
            encoder: 0x0123_4567_89ab_cdef,
            mean: vec![0.1, -2.5e-7, 3.0],
            scale: vec![1.0 / 3.0, 2.0, 0.5],
            weights: vec![0.7, -1.3, 1e-9],
            bias: -0.25,
        }
    }

    #[test]
    fn a_probe_reads_back_as_written() {
        let p = probe();
        assert_eq!(SavedProbe::from_text(&p.to_text()).unwrap(), p);
        // The score is the fit's: bias + sum of w * (x - mean) * scale.
        let row = [0.4f32, 0.0, 5.0];
        let by_hand = -0.25 + 0.7 * (0.4 - 0.1) * (1.0 / 3.0) + -1.3 * (0.0 + 2.5e-7) * 2.0 + 1e-9 * (5.0 - 3.0) * 0.5;
        assert!((p.score(&row) - by_hand as f64).abs() < 1e-6);
    }

    #[test]
    fn a_damaged_probe_is_refused() {
        let text = probe().to_text();
        assert!(SavedProbe::from_text(&text.replace("width\t3", "width\t4")).is_err());
        assert!(SavedProbe::from_text(&text.replace("grid\t16", "grid\t12")).is_err());
        assert!(SavedProbe::from_text(&text.replace(FORMAT, "something else")).is_err());
        assert!(SavedProbe::from_text("").is_err());
    }

    #[test]
    fn a_brick_in_two_clips_gets_the_mean_of_its_scores() {
        let rows = [([8, 1, 2], 1.0), ([0, 0, 0], -3.0), ([8, 1, 2], 2.0)];
        let bricks = mean_per_place(&rows);
        assert_eq!(bricks, vec![Brick { place: [0, 0, 0], score: -3.0 }, Brick { place: [8, 1, 2], score: 1.5 }]);
    }
}
