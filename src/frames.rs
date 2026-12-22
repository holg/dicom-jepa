//! Diagnostic pictures of what saved encoders do on real scans. Every
//! picture is 1920 x 1080 with the top 135 and the bottom 135 rows left black
//! for a title and a caption.
//!
//! * `scan/`: the first patient's slices, head to feet.
//! * `windows/`: one slice in three HU windows, and the three as colours.
//! * `mask/`: a clip of 16 slices with the block the encoder must predict.
//! * `spectrum/`: per encoder, how the variance of its tokens spreads over
//!   their dimensions.
//! * `similar/`: per encoder, which tokens of the first and the second
//!   patient it finds similar to one token of the first, seen from the front.
//! * `match/`: per encoder, a slab of the first patient and the slab of
//!   two other patients whose embedding is nearest, seen from the front.
//! * `heat/`: with `--scores` from `probe --out`, where the probe on each
//!   kind of features says tumour, and the outline the radiation
//!   oncologist drew (segment GTV-1).

use crate::eval::{pooled, Mini};
use crate::mini::load_encoder;
use crate::study::Stack;
use crate::volume::{tubelets, Volume, Window};
use crate::{device, open, select, Options};
use std::ops::Range;

const W: usize = 1920;
const H: usize = 1080;
/// Top of the picture area and its height.
const TOP: usize = 135;
const AREA: usize = 810;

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
    /// Height over width of the scan seen from the front, in mm.
    aspect: f64,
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
        let g = stack.geometry();
        let aspect = match (g.step_mm, g.spacing) {
            (Some((_, step, _)), Some((_, col))) => volume.depth as f64 * step / (volume.cols as f64 * col as f64),
            _ => 0.6,
        };
        let mut scan = Scan { name: name.to_string(), volume, head_first, tumour, body: Vec::new(), aspect };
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

    /// The largest front view with the scan's proportions inside a box.
    fn fit(&self, box_w: usize, box_h: usize) -> (usize, usize) {
        let h = (box_w as f64 * self.aspect).round() as usize;
        if h <= box_h {
            (box_w, h.max(8))
        } else {
            (((box_h as f64 / self.aspect).round() as usize).max(8), box_h)
        }
    }

    /// The scan from the front, head at the top: the coronal plane through
    /// the middle of the image, in the lung window. `tint` may give a
    /// colour and its strength for a slice and a block column.
    fn front(&self, canvas: &mut Canvas, x0: usize, y0: usize, w: usize, h: usize, tint: &dyn Fn(usize, usize) -> Option<([f32; 3], f32)>) {
        let v = &self.volume;
        let row = v.rows / 2;
        for y in 0..h {
            let z = self.from_head(y * v.depth / h);
            for x in 0..w {
                let col = x * v.cols / w;
                let grey = Window::LUNG.normalize(v.slice(z)[row * v.cols + col]);
                canvas.set(x0 + x, y0 + y, [grey, grey, grey], 1.0);
                if let Some((rgb, alpha)) = tint(z, col * 8 / v.cols) {
                    canvas.set(x0 + x, y0 + y, rgb, alpha);
                }
            }
        }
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

/// Mean and covariance (`width * width`) of `rows`, each of `width`.
fn covariance(rows: &[f32], width: usize) -> (Vec<f64>, Vec<f64>) {
    let n = (rows.len() / width).max(1);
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
    (mean, cov)
}

/// The eigenvalues of a symmetric `n * n` matrix, by Jacobi rotations.
fn eigenvalues(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j] * a[i * n + j]).sum();
        let diagonal: f64 = (0..n).map(|i| a[i * n + i] * a[i * n + i]).sum();
        if off <= 1e-22 * diagonal.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}

/// One encoder's tokens for a scan, in clips that do not overlap (except
/// the last, when the depth is not a multiple of the clip length).
struct Tokens {
    cuts: Vec<Range<usize>>,
    values: Vec<f32>,
    width: usize,
    grid: (usize, usize, usize),
    tubelet: usize,
}

impl Tokens {
    fn new(model: &Mini, windows: &[Window], scan: &Scan) -> Result<Tokens, String> {
        let c = model.c;
        let depth = scan.volume.depth;
        let mut cuts: Vec<Range<usize>> = (0..depth / c.frames).map(|k| k * c.frames..(k + 1) * c.frames).collect();
        if depth % c.frames != 0 {
            cuts.push(depth - c.frames..depth);
        }
        let data = scan.volume.tubelet_windows(0..depth, windows, c.image);
        Ok(Tokens { values: model.tokens(&data, &cuts)?, cuts, width: c.width, grid: c.grid(), tubelet: c.tubelet })
    }

    /// The token that covers slice `z` and block `(by, bx)`; of two clips
    /// that hold `z`, the first.
    fn at(&self, z: usize, by: usize, bx: usize) -> &[f32] {
        let clip = self.cuts.iter().position(|cut| cut.contains(&z)).unwrap_or(0);
        let d = (z - self.cuts[clip].start) / self.tubelet;
        let i = clip * self.grid.0 * self.grid.1 * self.grid.2 + (d * self.grid.1 + by) * self.grid.2 + bx;
        &self.values[i * self.width..(i + 1) * self.width]
    }

    /// Whether token `i` lies inside the patient; a token is `tubelet` slices deep.
    fn inside(&self, scan: &Scan, i: usize) -> bool {
        let (per_clip, per_slice) = (self.grid.0 * self.grid.1 * self.grid.2, self.grid.1 * self.grid.2);
        let (clip, token) = (i / per_clip, i % per_clip);
        let slice = self.cuts[clip].start + token / per_slice * self.tubelet;
        (0..self.tubelet).any(|k| scan.body[slice + k][token % per_slice])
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
    // With an outline, only the slices around it: eight to either side.
    let outlined: Vec<usize> = (0..depth).filter(|z| !scan.tumour[*z].is_empty()).collect();
    let covered: Vec<usize> = covered.into_iter().filter(|z| outlined.is_empty() || outlined.iter().any(|t| t.abs_diff(*z) <= 8)).collect();
    if covered.is_empty() {
        return Err(format!("{path}: no scores for {}", scan.name));
    }
    let dir = folder(out, "heat")?;
    let count = columns.len();
    let panel = ((W - 60) / count - 30).min(AREA);
    let left = (W - count * (panel + 30) + 30) / 2;
    let block = panel / 8;
    let v = &scan.volume;
    for (frame, z) in covered.iter().enumerate() {
        let mut canvas = Canvas::new();
        for k in 0..count {
            let (x0, y0) = (left + k * (panel + 30), TOP + (AREA - panel) / 2);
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
                            canvas.fill(px, py, 3, 3, [0.3, 1.0, 1.0], 1.0);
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

    // The colour of encoder `k`: from `--colours`, or one for all.
    let colour = |k: usize| options.colours.get(k).copied().unwrap_or([1.0, 0.75, 0.1]);
    // `--only a,b` keeps it to some of the pictures.
    let wanted = |name: &str| options.only.is_empty() || options.only.iter().any(|o| o == name);

    // The scan, head to feet.
    let dir = folder(&out, "scan")?;
    for i in (0..depth).filter(|_| wanted("scan")) {
        let mut canvas = Canvas::new();
        canvas.grey(&first.picture(first.from_head(i), options.window, AREA), AREA, centre, TOP);
        // Where the slice is: a bar on the right, head at the top.
        canvas.fill(centre + AREA + 45, TOP, 6, AREA, [0.35, 0.35, 0.35], 1.0);
        canvas.fill(centre + AREA + 33, TOP + i * (AREA - 6) / depth.max(1), 30, 6, [1.0, 0.8, 0.2], 1.0);
        canvas.save(&dir.join(format!("{i:04}.png")))?;
    }

    // Three windows of one slice in the upper chest, and the three as colours.
    if wanted("windows") {
        let dir = folder(&out, "windows")?;
        let z = first.from_head(depth * 2 / 5);
        let three = [Window::SOFT_TISSUE, Window::LUNG, Window::BONE];
        let side = 600;
        let mut canvas = Canvas::new();
        for (k, window) in three.iter().enumerate() {
            canvas.grey(&first.picture(z, *window, side), side, 30 + k * 630, TOP + (AREA - side) / 2);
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
    }

    // The task: a clip of 16 slices, and the block of tokens that is hidden.
    let dir = folder(&out, "mask")?;
    let start = (depth * 2 / 5).min(depth - 16);
    let cell = AREA / 8;
    for (shown, hide) in [("clip", false), ("hidden", true)].into_iter().filter(|_| wanted("mask")) {
        for i in 0..16 {
            let mut canvas = Canvas::new();
            canvas.grey(&first.picture(first.from_head(start + i), options.window, AREA), AREA, centre, TOP);
            for k in 1..8 {
                canvas.fill(centre + k * cell, TOP, 2, AREA, [1.0, 1.0, 1.0], 0.18);
                canvas.fill(centre, TOP + k * cell, AREA, 2, [1.0, 1.0, 1.0], 0.18);
            }
            // A 6 x 6 x 6 block of the 8 x 8 x 8 tokens; a token is 2 slices deep.
            if hide && (2..14).contains(&i) {
                canvas.fill(centre + cell, TOP + cell, 6 * cell, 6 * cell, [0.05, 0.08, 0.16], 0.96);
            }
            // The 16 slices as a strip on the right.
            for k in 0..16 {
                let tone = if k == i { [1.0, 0.8, 0.2] } else { [0.35, 0.35, 0.35] };
                canvas.fill(centre + AREA + 36, TOP + 225 + k * 22, 42, 16, tone, 1.0);
            }
            canvas.save(&dir.join(format!("{shown}-{i:04}.png")))?;
        }
    }

    if let (Some(path), true) = (&options.scores, wanted("heat")) {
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
    // One row per encoder; the cells of a row are boxes a front view is fitted into.
    let box_h = (AREA - (count - 1) * 15) / count;
    let box_w = if count == 1 { 600 } else { 450 };
    let row_top = |row: usize| TOP + row * (box_h + 15);
    let place = |scan: &Scan, columns: usize, col: usize, row: usize| {
        let (w, h) = scan.fit(box_w, box_h);
        let left = (W - columns * (box_w + 45) + 45) / 2;
        (left + col * (box_w + 45) + (box_w - w) / 2, row_top(row) + (box_h - h) / 2, w, h)
    };

    // How the tokens of each encoder spread over their dimensions: the
    // variances along the principal directions, largest first.
    let dir = folder(&out, "spectrum")?;
    let tokens: Vec<Vec<Tokens>> = models
        .iter()
        .map(|(m, w, _)| scans.iter().map(|s| Tokens::new(m, w, s)).collect::<Result<Vec<_>, _>>())
        .collect::<Result<_, _>>()?;
    let panel = ((W - 60) / count - 30).min(AREA);
    let left = (W - count * (panel + 30) + 30) / 2;
    let mut canvas = Canvas::new();
    let mut means = Vec::new();
    for (k, per_scan) in tokens.iter().enumerate() {
        let width = per_scan[0].width;
        let mut rows = Vec::new();
        for (t, scan) in per_scan.iter().zip(&scans) {
            for i in 0..t.values.len() / width {
                if t.inside(scan, i) {
                    rows.extend_from_slice(&t.values[i * width..(i + 1) * width]);
                }
            }
        }
        let (mean, cov) = covariance(&rows, width);
        let mut values = eigenvalues(cov, width);
        values.sort_by(|a, b| b.total_cmp(a));
        let total: f64 = values.iter().sum();
        let squares: f64 = values.iter().map(|v| v * v).sum();
        println!(
            "spectrum    {}: {} tokens inside {} patients; largest direction holds {:.0} % of the variance, the first three {:.0} %; effective rank {:.1} of {width}",
            models[k].2,
            rows.len() / width,
            scans.len(),
            100.0 * values[0] / total,
            100.0 * values.iter().take(3).sum::<f64>() / total,
            total * total / squares
        );
        let x0 = left + k * (panel + 30);
        let bar = (panel / width).max(1);
        canvas.fill(x0, TOP + AREA - 2, bar * width, 2, [0.5, 0.5, 0.5], 1.0);
        for (i, v) in values.iter().enumerate() {
            let h = ((v / values[0]) * (AREA - 30) as f64).round() as usize;
            canvas.fill(x0 + i * bar, TOP + AREA - 1 - h, bar.max(2) - 1, h.max(1), colour(k), 1.0);
        }
        means.push(mean);
    }
    canvas.save(&dir.join("spectrum.png"))?;

    // What each encoder finds similar to one brick: a brick of the first
    // patient, moved from head to feet, and for every brick of the front
    // plane of the first and the second patient the cosine to it, after
    // taking the mean token away. Only what is more similar than not shows.
    if scans.len() >= 2 && wanted("similar") {
        let dir = folder(&out, "similar")?;
        let (by, bx) = (4, 2);
        let width = tokens[0][0].width;
        let centred_cosine = |a: &[f32], b: &[f32], mean: &[f64]| {
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for i in 0..width {
                let (x, y) = (a[i] as f64 - mean[i], b[i] as f64 - mean[i]);
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            dot / (na * nb).sqrt().max(1e-30)
        };
        let mut frame = 0;
        for i in (0..depth).step_by(2) {
            let zq = first.from_head(i);
            if !first.body[zq][by * 8 + bx] {
                continue;
            }
            let mut canvas = Canvas::new();
            for (row, per_scan) in tokens.iter().enumerate() {
                let query = per_scan[0].at(zq, by, bx).to_vec();
                for (col, scan) in scans.iter().take(2).enumerate() {
                    let (x0, y0, w, h) = place(scan, 2, col, row);
                    scan.front(&mut canvas, x0, y0, w, h, &|z, cx| {
                        if !scan.body[z][by * 8 + cx] {
                            return None;
                        }
                        let s = centred_cosine(&query, per_scan[col].at(z, by, cx), &means[row]);
                        (s > 0.0).then(|| (colour(row), (s * 0.9) as f32))
                    });
                    if col == 0 {
                        // The brick asked about.
                        let (bw, bh) = (w / 8, (2 * h / depth).max(5));
                        let (qx, qy) = (x0 + bx * w / 8, y0 + i * h / depth);
                        for (rx, ry, rw, rh) in [(qx, qy, bw, 3), (qx, qy + bh, bw, 3), (qx, qy, 3, bh), (qx + bw - 3, qy, 3, bh + 3)] {
                            canvas.fill(rx, ry, rw, rh, [1.0, 1.0, 1.0], 1.0);
                        }
                    }
                }
            }
            canvas.save(&dir.join(format!("{frame:04}.png")))?;
            frame += 1;
        }
    }

    // Which slab of the other patients each encoder finds nearest, from the front.
    if scans.len() >= 3 && wanted("match") {
        let dir = folder(&out, "match")?;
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
                let wanted = height(first, &per_scan[0].0[*q]);
                for (col, scan) in scans.iter().take(3).enumerate() {
                    let (cuts, pooled) = &per_scan[col];
                    let best = if col == 0 {
                        *q
                    } else {
                        (0..cuts.len()).max_by(|a, b| cosine(&per_scan[0].1[*q], &pooled[*a]).total_cmp(&cosine(&per_scan[0].1[*q], &pooled[*b]))).unwrap_or(0)
                    };
                    let (x0, y0, w, h) = place(scan, 3, col, row);
                    scan.front(&mut canvas, x0, y0, w, h, &|_, _| None);
                    let found = height(scan, &cuts[best]);
                    let thick = (cuts[best].len() * h / scan.volume.depth).max(6);
                    let band = |centre: f64| (y0 + (centre * h as f64) as usize).saturating_sub(thick / 2).max(y0).min(y0 + h - thick);
                    if col == 0 {
                        // The slab asked about.
                        canvas.fill(x0, band(wanted), w, thick, [1.0, 0.8, 0.2], 0.45);
                    } else {
                        // The slab the encoder picked, and a line at the
                        // height the slab asked about has in its own scan.
                        canvas.fill(x0, band(found), w, thick, [1.0, 1.0, 1.0], 0.45);
                        canvas.fill(x0, (y0 + (wanted * h as f64) as usize).min(y0 + h - 4), w, 4, [1.0, 0.8, 0.2], 1.0);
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
    fn eigenvalues_of_a_small_symmetric_matrix() {
        // [[2, 1], [1, 2]] has eigenvalues 1 and 3; a third, separate, 5.
        let mut values = eigenvalues(vec![2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0], 3);
        values.sort_by(|a, b| a.total_cmp(b));
        for (got, want) in values.iter().zip([1.0, 3.0, 5.0]) {
            assert!((got - want).abs() < 1e-9, "{got} against {want}");
        }
    }

    #[test]
    fn covariance_of_points_on_a_line() {
        let rows: Vec<f32> = (0..100).flat_map(|i| [i as f32, 2.0 * i as f32, 7.0]).collect();
        let (mean, cov) = covariance(&rows, 3);
        assert!((mean[0] - 49.5).abs() < 1e-9 && (mean[2] - 7.0).abs() < 1e-9);
        // Var(0..100) = (100^2 - 1) / 12.
        let var = (100.0f64 * 100.0 - 1.0) / 12.0;
        assert!((cov[0] - var).abs() < 1e-6 && (cov[1] - 2.0 * var).abs() < 1e-6 && (cov[4] - 4.0 * var).abs() < 1e-6 && cov[8].abs() < 1e-9);
    }
}
