//! Diagnostic pictures of what saved encoders do on real scans. Every
//! picture is 1280 x 720 with the top 90 and the bottom 90 rows left black
//! for a title and a caption.
//!
//! * `scan/`: the first patient's slices, head to feet.
//! * `windows/`: one slice in three HU windows, and the three as colours.
//! * `mask/`: a clip of 16 slices with the block the encoder must predict.
//! * `tokens/`: per encoder, each token coloured by its embedding, slice by
//!   slice, and `coronal.png`, the same seen from the front.
//! * `match/`: per encoder, a slab of the first patient and the slab of
//!   two other patients whose embedding is nearest.
//! * `heat/`: with `--scores` from `probe --out`, where the probe on each
//!   kind of features says tumour, and the outline the radiation
//!   oncologist drew (segment GTV-1).
//!
//! The colours of `tokens/`: the three directions in which the encoder's
//! tokens inside the patient vary most become red, green and blue, **all
//! on the scale of the first**. Tokens of air, table and clothing are left
//! out, of the picture and of finding the directions. An encoder that tells positions apart along one
//! direction only shows one colour axis; that is the point of the picture,
//! and scaling each direction by itself would hide it.

use crate::eval::{pooled, Mini};
use crate::mini::load_encoder;
use crate::study::Stack;
use crate::volume::{tubelets, Volume, Window};
use crate::{device, open, select, Options};
use std::ops::Range;

const W: usize = 1280;
const H: usize = 720;
/// Top of the picture area and its height.
const TOP: usize = 90;
const AREA: usize = 540;

struct Canvas {
    px: Vec<u8>,
}

impl Canvas {
    fn new() -> Canvas {
        Canvas { px: vec![0; W * H * 3] }
    }

    fn set(&mut self, x: usize, y: usize, rgb: [f32; 3], alpha: f32) {
        if x < W && y < H {
            for (k, v) in rgb.iter().enumerate() {
                let old = self.px[(y * W + x) * 3 + k] as f32 / 255.0;
                self.px[(y * W + x) * 3 + k] = ((old * (1.0 - alpha) + v * alpha) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    fn fill(&mut self, x: usize, y: usize, w: usize, h: usize, rgb: [f32; 3], alpha: f32) {
        for yy in y..y + h {
            for xx in x..x + w {
                self.set(xx, yy, rgb, alpha);
            }
        }
    }

    /// A square grey picture of `side * side` values in `0..=1`.
    fn grey(&mut self, image: &[f32], side: usize, x: usize, y: usize) {
        for yy in 0..side {
            for xx in 0..side {
                let v = image[yy * side + xx];
                self.set(x + xx, y + yy, [v, v, v], 1.0);
            }
        }
    }

    fn save(&self, path: &std::path::Path) -> Result<(), String> {
        let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), W as u32, H as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .and_then(|mut w| w.write_image_data(&self.px))
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

struct Scan {
    name: String,
    volume: Volume,
    /// Whether slice 0 is the one nearest the head.
    head_first: bool,
    /// Per slice, the voxels inside the tumour outline (segment GTV-1);
    /// empty where the outline does not reach, or when there is none.
    tumour: Vec<Vec<bool>>,
    /// Per slice, which blocks of an 8 x 8 division belong to the patient.
    body: Vec<Vec<bool>>,
}

impl Scan {
    fn load(corpus: &str, name: &str, options: &Options) -> Result<Scan, String> {
        let study = open(&format!("{corpus}/{name}"))?;
        let stacks: Vec<Stack> = study.series.iter().flat_map(|s| s.stacks()).collect();
        let stack = select(&stacks, options, 16)?;
        let ends = (stack.slices.first().and_then(|s| s.position), stack.slices.last().and_then(|s| s.position));
        let up = stack
            .slices
            .first()
            .and_then(|s| s.orientation)
            .map(|o| if crate::study::normal(&o)[2] >= 0.0 { 1.0 } else { -1.0 })
            .unwrap_or(1.0);
        let head_first = matches!(ends, (Some(a), Some(b)) if a * up > b * up);
        let volume = Volume::load(&study, stack)?;
        // The tumour outline, voxel by voxel: a segmentation read with one
        // block per voxel.
        let mut tumour = vec![Vec::new(); volume.depth];
        let normal = stack.slices.first().and_then(|s| s.orientation).map(|o| crate::study::normal(&o));
        let z: Vec<f64> = stack.slices.iter().filter_map(|s| s.position).collect();
        if let (Some(normal), true, true) = (normal, z.len() == volume.depth, volume.rows == volume.cols) {
            for (path, why) in &study.skipped {
                if !why.starts_with("multi-frame") {
                    continue;
                }
                let Ok(seg) = crate::seg::read(path, volume.rows) else { continue };
                if (seg.rows, seg.cols) != (volume.rows, volume.cols) {
                    continue;
                }
                // The same segments as the probe takes for the tumour.
                let wanted: Vec<u16> = seg
                    .segments
                    .iter()
                    .filter(|(_, l)| l.to_ascii_lowercase().starts_with("gtv") || l.to_ascii_lowercase().contains("neoplasm"))
                    .map(|(n, _)| *n)
                    .collect();
                for frame in seg.frames.iter().filter(|f| wanted.contains(&f.segment) && f.voxels > 0) {
                    let at: f64 = frame.position.iter().zip(&normal).map(|(p, n)| p * n).sum();
                    if let Some((index, _)) = z.iter().enumerate().min_by(|a, b| (a.1 - at).abs().total_cmp(&(b.1 - at).abs())) {
                        if tumour[index].is_empty() {
                            tumour[index] = vec![false; volume.rows * volume.cols];
                        }
                        for (set, count) in tumour[index].iter_mut().zip(&frame.blocks) {
                            *set |= *count > 0;
                        }
                    }
                }
            }
        }
        let mut scan = Scan { name: name.to_string(), volume, head_first, tumour, body: Vec::new() };
        scan.body = (0..scan.volume.depth).map(|z| scan.body_blocks(z, 8)).collect();
        Ok(scan)
    }

    /// Slice number `i` counted from the head.
    fn from_head(&self, i: usize) -> usize {
        if self.head_first {
            i
        } else {
            self.volume.depth - 1 - i
        }
    }

    fn picture(&self, z: usize, window: Window, side: usize) -> Vec<f32> {
        self.volume.tubelet(z..z + 1, window, side)
    }

    /// Which blocks of a `grid x grid` division of slice `z` belong to the
    /// patient: at least an eighth of the block is denser than fat-and-air
    /// mixtures (above -300 HU), or the block has such blocks on both sides
    /// in its row and in its column (the inside of the lungs). The table is
    /// thin and has nothing below it, so it stays out.
    fn body_blocks(&self, z: usize, grid: usize) -> Vec<bool> {
        let v = &self.volume;
        let (bh, bw) = (v.rows / grid, v.cols / grid);
        let slice = v.slice(z);
        let dense: Vec<bool> = (0..grid * grid)
            .map(|i| {
                let (by, bx) = (i / grid, i % grid);
                let count: usize = (by * bh..(by + 1) * bh)
                    .map(|y| slice[y * v.cols + bx * bw..y * v.cols + (bx + 1) * bw].iter().filter(|x| **x > -300.0).count())
                    .sum();
                count * 8 >= bh * bw
            })
            .collect();
        (0..grid * grid)
            .map(|i| {
                let (by, bx) = (i / grid, i % grid);
                dense[i]
                    || ((0..bx).any(|x| dense[by * grid + x])
                        && (bx + 1..grid).any(|x| dense[by * grid + x])
                        && (0..by).any(|y| dense[y * grid + bx])
                        && (by + 1..grid).any(|y| dense[y * grid + bx]))
            })
            .collect()
    }
}

/// The three directions of largest variance of `rows` (each of `width`):
/// the mean, the directions, and the standard deviation along the first.
fn principal(rows: &[f32], width: usize) -> (Vec<f64>, [Vec<f64>; 3], f64) {
    let n = rows.len() / width;
    let mut mean = vec![0f64; width];
    for row in rows.chunks_exact(width) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += *v as f64 / n as f64;
        }
    }
    let mut cov = vec![0f64; width * width];
    let mut centred = vec![0f64; width];
    for row in rows.chunks_exact(width) {
        for (c, (v, m)) in centred.iter_mut().zip(row.iter().zip(&mean)) {
            *c = *v as f64 - m;
        }
        for i in 0..width {
            let ci = centred[i] / n as f64;
            for j in 0..width {
                cov[i * width + j] += ci * centred[j];
            }
        }
    }
    let mut directions: [Vec<f64>; 3] = Default::default();
    let mut first = 0f64;
    for k in 0..3 {
        // Power iteration from a fixed start, with the earlier directions removed.
        let mut v: Vec<f64> = (0..width).map(|i| ((i * 2654435761 + k * 97) % 1000) as f64 / 1000.0 - 0.5).collect();
        let mut value = 0f64;
        for _ in 0..300 {
            for d in directions.iter().take(k) {
                let dot: f64 = v.iter().zip(d).map(|(a, b)| a * b).sum();
                for (a, b) in v.iter_mut().zip(d) {
                    *a -= dot * b;
                }
            }
            let next: Vec<f64> = (0..width).map(|i| cov[i * width..(i + 1) * width].iter().zip(&v).map(|(a, b)| a * b).sum()).collect();
            value = next.iter().map(|a| a * a).sum::<f64>().sqrt();
            if value < 1e-30 {
                break;
            }
            v = next.iter().map(|a| a / value).collect();
        }
        if k == 0 {
            first = value.sqrt();
        }
        directions[k] = v;
    }
    (mean, directions, first)
}

/// One encoder's tokens for a scan, as colours.
struct Colours {
    cuts: Vec<Range<usize>>,
    /// Per clip, per token: red, green, blue in `0..=1`.
    rgb: Vec<[f32; 3]>,
    grid: (usize, usize, usize),
    tubelet: usize,
    /// How much the tokens vary along the second and third direction.
    note: String,
}

impl Colours {
    fn new(model: &Mini, windows: &[Window], scan: &Scan) -> Result<Colours, String> {
        let c = model.c;
        let depth = scan.volume.depth;
        let mut cuts: Vec<Range<usize>> = (0..depth / c.frames).map(|k| k * c.frames..(k + 1) * c.frames).collect();
        if depth % c.frames != 0 {
            cuts.push(depth - c.frames..depth);
        }
        let data = scan.volume.tubelet_windows(0..depth, windows, c.image);
        let tokens = model.tokens(&data, &cuts)?;
        // Only tokens inside the patient count: a token is two slices deep.
        let (per_clip, per_slice) = (c.tokens(), c.grid().1 * c.grid().2);
        let inside = |i: usize| {
            let (clip, token) = (i / per_clip, i % per_clip);
            let slice = cuts[clip].start + token / per_slice * c.tubelet;
            (0..c.tubelet).any(|k| scan.body[slice + k][token % per_slice])
        };
        let mut body = Vec::new();
        for (i, token) in tokens.chunks_exact(c.width).enumerate() {
            if inside(i) {
                body.extend_from_slice(token);
            }
        }
        let (mean, directions, first) = principal(&body, c.width);
        let scale = 1.5 * first.max(1e-12);
        let mut spread = [0f64; 3];
        let rgb: Vec<[f32; 3]> = tokens
            .chunks_exact(c.width)
            .enumerate()
            .map(|(i, token)| {
                let mut out = [0f32; 3];
                for k in 0..3 {
                    let p: f64 = token.iter().zip(&mean).zip(&directions[k]).map(|((v, m), d)| (*v as f64 - m) * d).sum();
                    if inside(i) {
                        spread[k] += p * p;
                    }
                    // A little more colour for small differences; the
                    // three directions still share one scale.
                    let t = (p / scale).clamp(-1.0, 1.0);
                    out[k] = (0.5 + 0.5 * t.signum() * t.abs().powf(0.75)) as f32;
                }
                out
            })
            .collect();
        let note = format!(
            "inside the patient, standard deviation along directions 2 and 3, relative to direction 1: {:.2}, {:.2}",
            (spread[1] / spread[0].max(1e-30)).sqrt(),
            (spread[2] / spread[0].max(1e-30)).sqrt()
        );
        Ok(Colours { cuts, rgb, grid: c.grid(), tubelet: c.tubelet, note })
    }

    /// The colour of the token that covers slice `z` and block `(by, bx)`.
    fn at(&self, z: usize, by: usize, bx: usize) -> [f32; 3] {
        // The clips do not overlap, except the last when the depth is not a
        // multiple of the clip length; the first clip that holds `z` wins.
        let clip = self.cuts.iter().position(|cut| cut.contains(&z)).unwrap_or(0);
        let d = (z - self.cuts[clip].start) / self.tubelet;
        let per_clip = self.grid.0 * self.grid.1 * self.grid.2;
        self.rgb[clip * per_clip + (d * self.grid.1 + by) * self.grid.2 + bx]
    }
}

/// Where the token probes say tumour, slice by slice, with the outline of
/// segment GTV-1. `path` is the table `probe --out` writes. A panel each
/// for position alone, the trained MiniJepa3D and V-JEPA 2, as far as the
/// table has them.
fn heat(path: &str, scan: &Scan, out: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().ok_or("empty score table")?.split('\t').collect();
    let columns: Vec<usize> = ["position", "MiniJepa3D, trained", "V-JEPA 2"]
        .iter()
        .filter_map(|want| header.iter().position(|h| if *want == "V-JEPA 2" { h.starts_with(want) } else { h == want }))
        .collect();
    if columns.is_empty() {
        return Err(format!("{path}: no score column to show"));
    }
    // Per slice and block: sums of scores and how many clips gave one.
    let depth = scan.volume.depth;
    let mut sums = vec![vec![0f64; columns.len()]; depth * 64];
    let mut counts = vec![0usize; depth * 64];
    for line in lines {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != header.len() || fields[0] != scan.name {
            continue;
        }
        let number = |i: usize| fields[i].parse::<usize>().map_err(|_| format!("{path}: bad number {}", fields[i]));
        let (slice, row, col) = (number(1)?, number(2)?, number(3)?);
        for z in slice..(slice + 2).min(depth) {
            let at = z * 64 + row * 8 + col;
            counts[at] += 1;
            for (k, column) in columns.iter().enumerate() {
                sums[at][k] += fields[*column].parse::<f64>().map_err(|_| format!("{path}: bad score"))?;
            }
        }
    }
    let covered: Vec<usize> = (0..depth).map(|i| scan.from_head(i)).filter(|z| counts[z * 64..(z + 1) * 64].iter().any(|n| *n > 0)).collect();
    if covered.is_empty() {
        return Err(format!("{path}: no scores for {}", scan.name));
    }
    let dir = folder(out, "heat")?;
    let count = columns.len();
    let panel = ((W - 40) / count - 20).min(AREA);
    let left = (W - count * (panel + 20) + 20) / 2;
    let block = panel / 8;
    let v = &scan.volume;
    for (frame, z) in covered.iter().enumerate() {
        let mut canvas = Canvas::new();
        for k in 0..count {
            let (x0, y0) = (left + k * (panel + 20), TOP + (AREA - panel) / 2);
            canvas.grey(&scan.picture(*z, Window::LUNG, panel), panel, x0, y0);
            for cell in 0..64 {
                let at = z * 64 + cell;
                if counts[at] > 0 {
                    // The probes were fitted on as many tumour tokens as
                    // others, so a score above 0 leans towards tumour.
                    let p = 1.0 / (1.0 + (-sums[at][k] / counts[at] as f64).exp());
                    if p > 0.5 {
                        canvas.fill(x0 + cell % 8 * block, y0 + cell / 8 * block, block, block, [1.0, 0.15, 0.1], ((p - 0.5) * 1.5) as f32);
                    }
                }
            }
            // The outline: tumour voxels with a neighbour outside.
            let mask = &scan.tumour[*z];
            if !mask.is_empty() {
                for y in 1..v.rows - 1 {
                    for x in 1..v.cols - 1 {
                        let i = y * v.cols + x;
                        if mask[i] && !(mask[i - 1] && mask[i + 1] && mask[i - v.cols] && mask[i + v.cols]) {
                            let (px, py) = (x0 + x * panel / v.cols, y0 + y * panel / v.rows);
                            canvas.fill(px, py, 2, 2, [0.3, 1.0, 1.0], 1.0);
                        }
                    }
                }
            }
        }
        canvas.save(&dir.join(format!("{frame:04}.png")))?;
    }
    println!(
        "heat        {} slices of {} with scores ({} with a tumour outline); panels: {}",
        covered.len(),
        scan.name,
        covered.iter().filter(|z| !scan.tumour[**z].is_empty()).count(),
        columns.iter().map(|c| header[*c]).collect::<Vec<_>>().join(" | ")
    );
    Ok(())
}

fn folder(out: &str, name: &str) -> Result<std::path::PathBuf, String> {
    let path = std::path::Path::new(out).join(name);
    std::fs::create_dir_all(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

pub fn frames_command(options: Options) -> Result<(), String> {
    let out = options.out.clone().ok_or("frames needs --out, a folder for the pictures")?;
    if options.patients.is_empty() {
        return Err("frames needs --patients A,B,C: patient folders inside the corpus folder".into());
    }
    let scans: Vec<Scan> = options.patients.iter().map(|p| Scan::load(&options.study, p, &options)).collect::<Result<_, _>>()?;
    let first = &scans[0];
    let depth = first.volume.depth;
    println!("patients    {}", scans.iter().map(|s| format!("{} ({} slices)", s.name, s.volume.depth)).collect::<Vec<_>>().join(", "));
    let centre = (W - AREA) / 2;

    // The scan, head to feet.
    let dir = folder(&out, "scan")?;
    for i in 0..depth {
        let mut canvas = Canvas::new();
        canvas.grey(&first.picture(first.from_head(i), options.window, AREA), AREA, centre, TOP);
        // Where the slice is: a bar on the right, head at the top.
        canvas.fill(centre + AREA + 30, TOP, 4, AREA, [0.35, 0.35, 0.35], 1.0);
        canvas.fill(centre + AREA + 22, TOP + i * (AREA - 4) / depth.max(1), 20, 4, [1.0, 0.8, 0.2], 1.0);
        canvas.save(&dir.join(format!("{i:04}.png")))?;
    }

    // Three windows of one slice in the upper chest, and the three as colours.
    let dir = folder(&out, "windows")?;
    let z = first.from_head(depth * 2 / 5);
    let three = [Window::SOFT_TISSUE, Window::LUNG, Window::BONE];
    let side = 400;
    let mut canvas = Canvas::new();
    for (k, window) in three.iter().enumerate() {
        canvas.grey(&first.picture(z, *window, side), side, 20 + k * 420, TOP + (AREA - side) / 2);
    }
    canvas.save(&dir.join("three.png"))?;
    let mut canvas = Canvas::new();
    let planes: Vec<Vec<f32>> = three.iter().map(|w| first.picture(z, *w, AREA)).collect();
    for y in 0..AREA {
        for x in 0..AREA {
            let i = y * AREA + x;
            canvas.set(centre + x, TOP + y, [planes[0][i], planes[1][i], planes[2][i]], 1.0);
        }
    }
    canvas.save(&dir.join("colour.png"))?;

    // The task: a clip of 16 slices, and the block of tokens that is hidden.
    let dir = folder(&out, "mask")?;
    let start = (depth * 2 / 5).min(depth - 16);
    let cell = AREA / 8;
    for (shown, hide) in [("clip", false), ("hidden", true)] {
        for i in 0..16 {
            let mut canvas = Canvas::new();
            canvas.grey(&first.picture(first.from_head(start + i), options.window, AREA), AREA, centre, TOP);
            for k in 1..8 {
                canvas.fill(centre + k * cell, TOP, 1, AREA, [1.0, 1.0, 1.0], 0.18);
                canvas.fill(centre, TOP + k * cell, AREA, 1, [1.0, 1.0, 1.0], 0.18);
            }
            // A 6 x 6 x 6 block of the 8 x 8 x 8 tokens; a token is 2 slices deep.
            if hide && (2..14).contains(&i) {
                canvas.fill(centre + cell, TOP + cell, 6 * cell, 6 * cell, [0.05, 0.08, 0.16], 0.96);
            }
            // The 16 slices as a strip on the right.
            for k in 0..16 {
                let tone = if k == i { [1.0, 0.8, 0.2] } else { [0.35, 0.35, 0.35] };
                canvas.fill(centre + AREA + 24, TOP + 150 + k * 15, 28, 11, tone, 1.0);
            }
            canvas.save(&dir.join(format!("{shown}-{i:04}.png")))?;
        }
    }

    if let Some(path) = &options.scores {
        heat(path, first, &out)?;
    }

    let Some(paths) = &options.mini else {
        println!("pictures    scan, windows and mask in {out}; no --mini, so no encoder pictures");
        return Ok(());
    };
    let (device, _) = device();
    let mut models = Vec::new();
    for path in paths.split(',') {
        let (encoder, saved) = load_encoder(path, &device)?;
        if saved.config.grid().1 != 8 || saved.config.grid().2 != 8 {
            return Err(format!("{path}: the pictures assume 8 x 8 tokens per slice"));
        }
        models.push((Mini::new(encoder, saved.config, saved.stats.clone(), &device), saved.windows.clone(), path.to_string()));
    }
    let count = models.len();
    let panel = ((W - 40) / count - 20).min(AREA);
    let left = (W - count * (panel + 20) + 20) / 2;

    // Each token coloured by its embedding.
    let dir = folder(&out, "tokens")?;
    let colours: Vec<Colours> = models.iter().map(|(m, w, _)| Colours::new(m, w, first)).collect::<Result<_, _>>()?;
    for ((_, _, path), c) in models.iter().zip(&colours) {
        println!("tokens      {path}: {}", c.note);
    }
    let block = panel / 8;
    for i in 0..depth {
        let z = first.from_head(i);
        let mut canvas = Canvas::new();
        for (k, c) in colours.iter().enumerate() {
            let x0 = left + k * (panel + 20);
            let y0 = TOP + (AREA - panel) / 2;
            canvas.grey(&first.picture(z, Window::LUNG, panel), panel, x0, y0);
            for by in 0..8 {
                for bx in 0..8 {
                    if first.body[z][by * 8 + bx] {
                        canvas.fill(x0 + bx * block, y0 + by * block, block, block, c.at(z, by, bx), 0.7);
                    }
                }
            }
        }
        canvas.save(&dir.join(format!("{i:04}.png")))?;
    }
    // From the front: the coronal plane through the middle of the image.
    let mut canvas = Canvas::new();
    let v = &first.volume;
    let row = v.rows / 2;
    for (k, c) in colours.iter().enumerate() {
        let x0 = left + k * (panel + 20);
        for y in 0..AREA {
            let z = first.from_head(y * depth / AREA);
            for x in 0..panel {
                let col = x * v.cols / panel;
                let grey = Window::LUNG.normalize(v.slice(z)[row * v.cols + col]);
                canvas.set(x0 + x, TOP + y, [grey, grey, grey], 1.0);
                let (by, bx) = (row * 8 / v.rows, col * 8 / v.cols);
                if first.body[z][by * 8 + bx] {
                    canvas.set(x0 + x, TOP + y, c.at(z, by, bx), 0.7);
                }
            }
        }
    }
    canvas.save(&dir.join("coronal.png"))?;

    // Which slab of the other patients each encoder finds nearest.
    if scans.len() >= 3 {
        let dir = folder(&out, "match")?;
        let cell = (AREA - (count - 1) * 10) / count;
        let cell = cell.min(300);
        let x_left = (W - 3 * (cell + 50)) / 2;
        let mut embeddings = Vec::new();
        for (model, windows, _) in &models {
            let mut per_scan = Vec::new();
            for scan in scans.iter().take(3) {
                let c = model.c;
                let cuts = tubelets(scan.volume.depth, c.frames, 4);
                let data = scan.volume.tubelet_windows(0..scan.volume.depth, windows, c.image);
                let pooled = pooled(&model.tokens(&data, &cuts)?, c.tokens(), c.width);
                per_scan.push((cuts, pooled));
            }
            embeddings.push(per_scan);
        }
        // Height of a clip's centre, 0 at the head and 1 at the feet.
        let height = |scan: &Scan, cut: &Range<usize>| {
            let h = (cut.start + cut.end) as f64 / 2.0 / scan.volume.depth as f64;
            if scan.head_first {
                h
            } else {
                1.0 - h
            }
        };
        let cosine = |a: &[f32], b: &[f32]| {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            dot / (a.iter().map(|x| x * x).sum::<f32>() * b.iter().map(|x| x * x).sum::<f32>()).sqrt().max(1e-12)
        };
        // Queries from the head down.
        let mut order: Vec<usize> = (0..embeddings[0][0].0.len()).collect();
        order.sort_by(|a, b| height(first, &embeddings[0][0].0[*a]).total_cmp(&height(first, &embeddings[0][0].0[*b])));
        let mut errors = vec![0f64; count];
        for (frame, q) in order.iter().enumerate() {
            let mut canvas = Canvas::new();
            for (row, per_scan) in embeddings.iter().enumerate() {
                let y0 = TOP + (AREA - count * cell - (count - 1) * 10) / 2 + row * (cell + 10);
                let query = &per_scan[0].0[*q];
                let wanted = height(first, query);
                for (col, scan) in scans.iter().take(3).enumerate() {
                    let (cuts, pooled) = &per_scan[col];
                    let best = if col == 0 {
                        *q
                    } else {
                        (0..cuts.len()).max_by(|a, b| cosine(&per_scan[0].1[*q], &pooled[*a]).total_cmp(&cosine(&per_scan[0].1[*q], &pooled[*b]))).unwrap_or(0)
                    };
                    let cut = &cuts[best];
                    let x0 = x_left + col * (cell + 50);
                    canvas.grey(&scan.picture((cut.start + cut.end) / 2, options.window, cell), cell, x0, y0);
                    // Head at the top: where the query is (yellow), where the match is (white).
                    canvas.fill(x0 + cell + 12, y0, 4, cell, [0.35, 0.35, 0.35], 1.0);
                    let tick = |h: f64| y0 + (h * (cell - 4) as f64) as usize;
                    let found = height(scan, cut);
                    canvas.fill(x0 + cell + 4, tick(wanted), 20, 4, [1.0, 0.8, 0.2], 1.0);
                    if col > 0 {
                        canvas.fill(x0 + cell + 4, tick(found), 20, 4, [1.0, 1.0, 1.0], 1.0);
                        errors[row] += (found - wanted).abs() / (2 * order.len()) as f64;
                    }
                }
            }
            canvas.save(&dir.join(format!("{frame:04}.png")))?;
        }
        for ((_, _, path), error) in models.iter().zip(&errors) {
            println!("match       {path}: mean difference in relative height on these three patients {:.1} %", 100.0 * error);
        }
    }
    println!("pictures    in {out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn principal_directions_of_points_on_a_line_and_a_little_across() {
        // Points along (1, 1, 0) with a tenth as much along (1, -1, 0).
        let mut rows = Vec::new();
        for i in 0..200 {
            let (a, b) = ((i as f32 / 100.0 - 1.0), ((i * 37 % 200) as f32 / 100.0 - 1.0) * 0.1);
            rows.extend([a + b, a - b, 5.0]);
        }
        let (mean, directions, first) = principal(&rows, 3);
        assert!((mean[2] - 5.0).abs() < 1e-6);
        let d = &directions[0];
        assert!((d[0].abs() - 0.5f64.sqrt()).abs() < 1e-3 && (d[0] - d[1]).abs() < 1e-3 && d[2].abs() < 1e-6);
        let e = &directions[1];
        assert!((e[0] + e[1]).abs() < 1e-3 && (e[0].abs() - 0.5f64.sqrt()).abs() < 1e-3);
        // Standard deviation of a uniform spread over -1..1 times sqrt(2).
        assert!((first - (2.0f64 / 3.0).sqrt()).abs() < 0.02);
    }
}
