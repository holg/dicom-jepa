//! `dicom-jepa`: DICOM volumes into JEPA encoders.
//!
//! * `dicom-jepa volume <study>` checks every series as a 3-D volume: slice
//!   order, spacing, gaps, merged acquisitions, value range, tubelets.
//! * `dicom-jepa embed <study>` pushes one stack through a frozen V-JEPA 2
//!   encoder and reports shape, latency, memory and how the embeddings
//!   relate along the scan axis.
//!
//! * `dicom-jepa score <folder>` scores one CT with a saved encoder and the
//!   probe that `probe --out` wrote.
//!
//! * `dicom-jepa fetch <collection>` downloads series of one collection from
//!   the NCI Imaging Data Commons.
//!
//! No unsafe code. Only `fetch` touches the network; everything else works
//! on local files.

#![forbid(unsafe_code)]

mod adapt;
mod augment;
mod clinical;
mod ctfm;
mod distill;
mod eval;
mod fetch;
mod frames;
mod mini;
mod model;
mod paired;
mod sadl;
mod score;
mod seg;
mod similarity;
mod study;
mod train;
mod volume;
mod weights;

use burn::tensor::Device;
use model::{Config, Encoder};
use std::time::Instant;
use study::{Stack, Study};
use volume::{tubelets, Volume, Window};

/// ImageNet statistics, from the checkpoint's `video_preprocessor_config.json`.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

const USAGE: &str = "usage:
  dicom-jepa volume <folder | study.zip> [--series N] [--acquisition A] [--depth D] [--stride S] [--window W]
  dicom-jepa embed  <folder | study.zip> [--series N] [--acquisition A] [--frames F] [--stride S] [--clips K]
                    [--window W] [--weights file.safetensors] [--head-chunk H] [--map out.png]
  dicom-jepa train  <folder | study.zip> [--series N] [--acquisition A] [--steps N] [--batch B] [--lr R]
                                        [--momentum M] [--seed S] [--window W] [--map out.png]
                    [--sadl-weight L] [--sadl-eps E] [--sadl-alpha A] [--sadl-target-q Q] [--var-weight V] [--context-weight C]
                    [--windows soft+lung+bone]   one input channel per window
                    [--conv-stem]     tokens from three 3-D convolutions instead of a linear patch embedding
                    [--tissue-mask]   the hidden block more often where there is tissue (above -950 HU)
                    [--augment]       per clip, on HU: crop of 85-100 % resized back, rotation within 10 degrees,
                                      shift within 20 HU, noise of 10 HU; never in align or probe
  dicom-jepa train  <folder of patient folders> --hold-out K [the train options] [--save encoder.safetensors] [--save-every N]
  dicom-jepa adapt  <folder of patient folders> --hold-out K [--steps N] [--batch B] [--lr R] [--momentum M] [--seed S]
                    [--lora-blocks N] [--lora-rank R] [--sadl-weight L] [--vjepa-windows soft+lung+bone]
                    [--weights file.safetensors] [--save lora.safetensors]   V-JEPA 2 with adapters, trained on CT
  dicom-jepa cache-teacher <folder of patient folders> --hold-out K --vjepa file.safetensors [--vjepa-windows soft+lung+bone]
                    --out dir [--stride S]   the frozen encoder's tokens for the training patients' clips, pooled onto
                    the MiniJepa3D token grid, as 16-bit floats with a manifest; the held-out patients are left out
                    [--fine]          its own 16 x 16 tokens per slice pair, not pooled: for distill --patch 8
  dicom-jepa distill <folder of patient folders> --hold-out K --cache dir [--steps N] [--batch B] [--lr R] [--seed S]
                    [--windows soft+lung+bone] [--save encoder.safetensors]   MiniJepa3D trained to give the cached tokens
                    [--patch 8]       patches of 8 pixels, 16 x 16 tokens per slice pair, for a cache made with --fine
                    [--width W]       tokens of W values instead of 192, a multiple of 64; one attention head per 64
                    [--blocks N]      N encoder blocks instead of 6, at most 64
                    [--image 256]     the student sees slices of 256 pixels in place of 128; with --patch 16 the
                    same 16 x 16 tokens per slice pair. The size is kept in the checkpoint
  cache-teacher and distill: [--also folder[,folder]]   the patients of further folders train along with the training
                    patients of the corpus, their slices averaged to its slice step; none of them is held out
  dicom-jepa align  <folder of patient folders> --hold-out K --mini encoder.safetensors [--stride S]
  dicom-jepa probe  <folder of patient folders> --hold-out K --mini encoder.safetensors [--stride S]
                    [--vjepa file.safetensors] [--vjepa-windows soft+lung+bone] [--vjepa-lora lora.safetensors]
                    [--vjepa-size 384]   V-JEPA at 384 pixels (24 x 24 tokens per slice pair, area-averaged onto the
                    16 x 16 bricks) instead of 256; align and probe
                    [--ctfm file.safetensors]   CT-FM in place of V-JEPA (align and probe)
                    [--test folder]   probe: judge the probes on the patients of this folder in place of the held-out
                    ones, which are not read; slices thinner than the corpus's are averaged to its slice step
                    and a segmentation with a single segment is taken as the tumour whatever its label
                    [--also folder]   probe: fit the probes on the patients of this folder as well, treated as test
                    patients are; a segment is tumour if its label starts with GTV or holds neoplasm or tumor
                    [--out dir]   also write dir/patients.tsv, one row per patient and encoder, for `clinical`
                    [--out dir --patients A,B]   also write the token scores of these held-out patients, for `frames`,
                    and with a 16 x 16 grid the fine bricks' scores (fine-token-scores.tsv)
                    [--out dir]   also dir/probe.txt: the probe on the trained MiniJepa3D with its threshold, for `score`
  dicom-jepa score  <folder of one CT> --mini encoder.safetensors --probe dir/probe.txt [--out scores.tsv] [--stride S]
                    one scan through the encoder and that probe: a score per brick and which are flagged;
                    nothing is fitted and no contour is read. Research output, not for diagnosis
  dicom-jepa paired <a/brick-dice.tsv,b/brick-dice.tsv[,more]> [--seed S]
                    the last feature set of each per-patient file of `probe --out`, compared patient by patient
  dicom-jepa clinical <patients.tsv[,more.tsv]> --clinical table.csv [--seed S]
                    stage and survival from the patient rows of `probe --out`; no images are read
  dicom-jepa frames <folder of patient folders> --patients A,B,C --mini a.safetensors,b.safetensors --out dir
                    [--scores dir/token-scores.tsv] [--only scan,windows,mask,heat,similar,match] [--colours ffcc33,8ab4f8]
                    diagnostic pictures: the scan, the windows, the hidden block, each encoder's spectrum,
                    what it finds similar to one token, and which slab of B and C it matches to a slab of A
  W is soft, lung, bone or center,width in HU";

fn device() -> (Device, &'static str) {
    #[cfg(feature = "metal")]
    return (Device::metal(Default::default()), "metal");
    #[cfg(all(feature = "wgpu", not(feature = "metal")))]
    return (Device::wgpu(Default::default()), "wgpu");
    #[cfg(all(feature = "flex", not(any(feature = "metal", feature = "wgpu"))))]
    return (Device::flex(), "flex (cpu)");
}

/// Command-line options, shared by the subcommands; each reads what it needs.
struct Options {
    study: String,
    series: Option<i32>,
    acquisition: Option<i32>,
    depth: usize,
    stride: Option<usize>,
    clips: usize,
    window: Window,
    /// Several windows, one input channel each, for MiniJepa3D; empty means
    /// `window` alone.
    windows: Vec<Window>,
    weights: String,
    head_chunk: usize,
    map: Option<String>,
    steps: usize,
    batch: usize,
    /// Peak learning rate; each training command has its own default.
    lr: Option<f64>,
    momentum: f32,
    seed: u64,
    /// Corpus mode of `train`: this many patients are held out.
    hold_out: Option<usize>,
    /// Where `train` writes the target encoder.
    save: Option<String>,
    /// `train`: also save the target encoder every this many steps.
    save_every: Option<usize>,
    /// A MiniJepa3D encoder written by `train --save`.
    mini: Option<String>,
    /// V-JEPA 2 weights, to include that encoder in `probe`.
    vjepa: Option<String>,
    /// The CT-FM feature extractor, in place of `vjepa`.
    ctfm: Option<String>,
    /// `frames`: where the pictures go, and which patient folders to show.
    out: Option<String>,
    patients: Vec<String>,
    /// `clinical`: the table of stage and survival per patient.
    clinical: Option<String>,
    /// `frames`: token scores written by `probe --out`.
    scores: Option<String>,
    /// `score`: the probe written by `probe --out`.
    probe: Option<String>,
    /// `frames`: the pictures to make; empty for all.
    only: Vec<String>,
    /// `frames`: one colour per encoder, as red, green and blue in 0 to 1.
    colours: Vec<[f32; 3]>,
    /// Adapters for V-JEPA 2 written by `adapt`.
    vjepa_lora: Option<String>,
    /// `adapt`: how many of the encoder's last blocks get an adapter, and its rank.
    lora_blocks: usize,
    lora_rank: usize,
    /// Three windows for the colour channels of V-JEPA 2; empty: `window`
    /// copied to all three.
    vjepa_windows: Vec<Window>,
    /// Pixels per image side given to V-JEPA: 256, or 384 with `--vjepa-size`.
    vjepa_size: usize,
    /// `probe`: a second folder of patient folders; the probes fitted on the
    /// training patients are judged on these and not on the held-out ones.
    test: Option<String>,
    /// `cache-teacher` and `distill`: a second folder of patient folders that
    /// train along with the corpus's training patients.
    also: Option<String>,
    /// Set by `probe --test` while it loads a test patient: the slice step
    /// in mm that thinner slices are averaged to.
    regrid: Option<f64>,
    /// Weight of the SADL penalty in `train`; 0 leaves it out.
    sadl_weight: f32,
    sadl: sadl::SadlConfig,
    /// Weight of the variance term in `train`; 0 leaves it out.
    var_weight: f32,
    /// `train`: weight of the loss on visible tokens (V-JEPA 2.1); 0 leaves it out.
    context_weight: f32,
    /// `train`: tokens from 3-D convolutions instead of a linear patch embedding.
    conv_stem: bool,
    /// `train`: place the hidden block more often where there is tissue.
    tissue_mask: bool,
    /// `train`: crop, rotate, shift and add noise to every training clip.
    augment: bool,
    /// `distill`: the folder of teacher tokens written by `cache-teacher`.
    cache: Option<String>,
    /// `cache-teacher`: keep the teacher's own 16 x 16 tokens, not pooled.
    fine: bool,
    /// `distill`: the side of a patch in pixels, if not the default.
    patch: Option<usize>,
    /// `distill`: the student's input size in pixels, in place of 128.
    image: Option<usize>,
    /// `distill`: the width of a token, if not the default.
    width: Option<usize>,
    /// `distill`: the number of encoder blocks, if not the default.
    blocks: Option<usize>,
}

impl Options {
    /// The windows MiniJepa3D reads, one channel each.
    fn windows(&self) -> Vec<Window> {
        if self.windows.is_empty() {
            vec![self.window]
        } else {
            self.windows.clone()
        }
    }
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut out = Options {
        study: String::new(),
        series: None,
        acquisition: None,
        depth: 16,
        stride: None,
        clips: 3,
        window: Window::SOFT_TISSUE,
        windows: Vec::new(),
        weights: "tmp/weights/vjepa2-vitl-fpc64-256.safetensors".into(),
        head_chunk: 16,
        map: None,
        steps: 300,
        batch: 16,
        lr: None,
        momentum: 0.99,
        seed: 1,
        hold_out: None,
        save: None,
        save_every: None,
        mini: None,
        vjepa: None,
        ctfm: None,
        out: None,
        scores: None,
        probe: None,
        only: Vec::new(),
        colours: Vec::new(),
        patients: Vec::new(),
        clinical: None,
        vjepa_lora: None,
        lora_blocks: 8,
        lora_rank: 8,
        vjepa_windows: Vec::new(),
        vjepa_size: 256,
        test: None,
        also: None,
        regrid: None,
        sadl_weight: 0.0,
        sadl: sadl::SadlConfig::DEFAULT,
        var_weight: 0.0,
        context_weight: 0.0,
        conv_stem: false,
        tissue_mask: false,
        augment: false,
        cache: None,
        fine: false,
        patch: None,
        image: None,
        width: None,
        blocks: None,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !flag.starts_with('-') {
            if !out.study.is_empty() {
                return Err(format!("unexpected argument {flag}"));
            }
            out.study = flag.to_string();
            i += 1;
            continue;
        }
        // Switches take no value.
        if matches!(flag, "--conv-stem" | "--tissue-mask" | "--augment" | "--fine") {
            out.fine |= flag == "--fine";
            out.augment |= flag == "--augment";
            out.conv_stem |= flag == "--conv-stem";
            out.tissue_mask |= flag == "--tissue-mask";
            i += 1;
            continue;
        }
        let value = args.get(i + 1).ok_or_else(|| format!("{flag} needs a value"))?;
        let positive = || -> Result<usize, String> {
            value
                .parse::<usize>()
                .ok()
                .filter(|n| *n >= 1)
                .ok_or_else(|| format!("{flag} needs a positive integer"))
        };
        let number = || value.parse::<i32>().map_err(|_| format!("{flag} needs a number"));
        match flag {
            "--series" => out.series = Some(number()?),
            "--acquisition" => out.acquisition = Some(number()?),
            "--depth" | "--frames" => out.depth = positive()?,
            "--stride" => out.stride = Some(positive()?),
            "--clips" => out.clips = positive()?,
            "--steps" => out.steps = positive()?,
            "--hold-out" => out.hold_out = Some(positive()?),
            "--batch" => out.batch = positive()?,
            "--seed" => out.seed = positive()? as u64,
            "--lr" => out.lr = Some(value.parse().ok().filter(|v: &f64| *v > 0.0).ok_or("--lr needs a positive number")?),
            "--vjepa-lora" => out.vjepa_lora = Some(value.clone()),
            "--lora-blocks" => out.lora_blocks = positive()?,
            "--lora-rank" => out.lora_rank = positive()?,
            "--momentum" => out.momentum = value.parse().ok().filter(|v: &f32| (0.0..1.0).contains(v)).ok_or("--momentum needs a number in 0..1")?,
            "--head-chunk" => out.head_chunk = positive()?,
            "--weights" => out.weights = value.clone(),
            "--map" => out.map = Some(value.clone()),
            "--save" => out.save = Some(value.clone()),
            "--save-every" => out.save_every = Some(positive()?),
            "--mini" => out.mini = Some(value.clone()),
            "--vjepa" => out.vjepa = Some(value.clone()),
            "--ctfm" => out.ctfm = Some(value.clone()),
            "--out" => out.out = Some(value.clone()),
            "--scores" => out.scores = Some(value.clone()),
            "--probe" => out.probe = Some(value.clone()),
            "--only" => out.only = value.split(',').map(String::from).collect(),
            "--colours" => {
                out.colours = value
                    .split(',')
                    .map(|hex| {
                        let n = u32::from_str_radix(hex, 16).ok().filter(|_| hex.len() == 6)?;
                        Some([(n >> 16) as f32 / 255.0, (n >> 8 & 255) as f32 / 255.0, (n & 255) as f32 / 255.0])
                    })
                    .collect::<Option<_>>()
                    .ok_or("--colours needs colours like ffcc33,8ab4f8")?
            }
            "--clinical" => out.clinical = Some(value.clone()),
            "--cache" => out.cache = Some(value.clone()),
            "--patch" => out.patch = Some(positive()?),
            "--width" => out.width = Some(positive()?),
            "--blocks" => out.blocks = Some(positive()?),
            "--image" => out.image = Some(positive()?),
            "--patients" => out.patients = value.split(',').map(String::from).collect(),
            "--var-weight" => out.var_weight = value.parse().ok().filter(|v: &f32| *v >= 0.0 && v.is_finite()).ok_or("--var-weight needs a number, 0 or more")?,
            "--context-weight" => out.context_weight = value.parse().ok().filter(|v: &f32| *v >= 0.0 && v.is_finite()).ok_or("--context-weight needs a number, 0 or more")?,
            "--sadl-weight" => out.sadl_weight = value.parse().ok().filter(|v: &f32| *v >= 0.0 && v.is_finite()).ok_or("--sadl-weight needs a number, 0 or more")?,
            "--sadl-eps" => out.sadl.eps = value.parse().ok().filter(|v: &f64| *v > 0.0).ok_or("--sadl-eps needs a positive number")?,
            "--sadl-alpha" => out.sadl.alpha = value.parse().ok().filter(|v: &f64| (0.0..=1.0).contains(v)).ok_or("--sadl-alpha needs a number in 0..=1")?,
            "--sadl-target-q" => out.sadl.target_q = Some(value.parse().ok().filter(|v: &f64| *v > 0.0 && *v <= 1.0).ok_or("--sadl-target-q needs a number in 0..=1, above 0")?),
            "--test" => out.test = Some(value.clone()),
            "--also" => out.also = Some(value.clone()),
            "--vjepa-size" => out.vjepa_size = Some(positive()?).filter(|s| [256, 384].contains(s)).ok_or("--vjepa-size is 256 or 384")?,
            "--vjepa-windows" => {
                out.vjepa_windows = value
                    .split('+')
                    .map(Window::parse)
                    .collect::<Option<Vec<_>>>()
                    .filter(|w| w.len() == 3)
                    .ok_or("bad --vjepa-windows: three of soft, lung, bone or center,width joined by +")?
            }
            "--windows" => {
                out.windows = value
                    .split('+')
                    .map(Window::parse)
                    .collect::<Option<Vec<_>>>()
                    .filter(|w| !w.is_empty() && w.len() <= 8)
                    .ok_or("bad --windows: up to eight of soft, lung, bone or center,width joined by +")?
            }
            "--window" => {
                out.window = Window::parse(value)
                    .ok_or("bad --window: soft, lung, bone or center,width")?
            }
            _ => return Err(format!("unknown option {flag}")),
        }
        i += 2;
    }
    if out.study.is_empty() {
        return Err(USAGE.into());
    }
    Ok(out)
}

/// The stack `--series`/`--acquisition` name, or the largest regular one
/// with at least `min_slices`.
fn select<'a>(stacks: &'a [Stack<'a>], options: &Options, min_slices: usize) -> Result<&'a Stack<'a>, String> {
    let named = options.series.is_some() || options.acquisition.is_some();
    stacks
        .iter()
        .filter(|s| s.slices.len() >= min_slices)
        .filter(|s| {
            if named {
                options.series.is_none_or(|n| s.series.number == Some(n))
                    && options.acquisition.is_none_or(|a| s.acquisition == Some(a))
            } else {
                s.geometry().problems().is_empty()
            }
        })
        .max_by_key(|s| s.slices.len())
        .ok_or_else(|| {
            if named {
                "no stack matches --series/--acquisition with enough slices".to_string()
            } else {
                "no stack with enough slices on a regular grid".to_string()
            }
        })
}

fn open(path: &str) -> Result<Study, String> {
    let study = Study::open(path)?;
    if study.series.is_empty() {
        return Err(format!(
            "{path}: no image series ({} file(s) skipped{})",
            study.skipped.len(),
            study
                .skipped
                .first()
                .map(|(name, why)| format!("; first: {name}: {why}"))
                .unwrap_or_default()
        ));
    }
    Ok(study)
}

fn volume_command(options: Options) -> Result<(), String> {
    let study = open(&options.study)?;
    let stacks: Vec<Stack> = study.series.iter().flat_map(|s| s.stacks()).collect();
    for series in &study.series {
        let parts = series.stacks();
        if parts.len() > 1 {
            println!(
                "series {} holds {} acquisitions over the same positions: split",
                series.label(),
                parts.len()
            );
        }
    }
    for stack in &stacks {
        let g = stack.geometry();
        println!("stack {}", stack.label());
        println!("  grid        {} x {} x {}", g.cols, g.rows, g.slices);
        match g.spacing {
            Some((row, col)) => println!("  pixel       {col} x {row} mm"),
            None => println!("  pixel       unknown"),
        }
        match g.step_mm {
            Some((min, median, max)) => println!(
                "  slice step  {median} mm (min {min}, max {max}); Slice Thickness {}",
                g.thickness.map(|t| format!("{t} mm")).unwrap_or_else(|| "absent".into())
            ),
            None => println!("  slice step  unknown"),
        }
        if let Some(t) = g.tilt_deg {
            println!("  tilt        {t:.2} degrees");
        }
        println!(
            "  order       by position; Instance Number: {}; file name: {}",
            g.instance_number_order.label(),
            g.file_name_order.label()
        );
        println!(
            "  rescale     slope {} intercept {}{}",
            g.rescale.0,
            g.rescale.1,
            if g.mixed_rescale > 0 { " (varies by slice; applied per slice)" } else { "" }
        );
        for p in g.problems() {
            println!("  PROBLEM     {p}");
        }
    }
    for (name, why) in study.skipped.iter().take(5) {
        println!("skipped {name}: {why}");
    }

    let stack = select(&stacks, &options, 2)?;
    let started = Instant::now();
    let volume = Volume::load(&study, stack)?;
    let (lo, hi) = volume.range();
    println!("volume {}", stack.label());
    println!(
        "  decoded     {} voxels, {:.0} MB as f32, {:.1} s",
        volume.data.len(),
        volume.data.len() as f64 * 4.0 / 1e6,
        started.elapsed().as_secs_f64()
    );
    println!("  values      {lo} .. {hi} (modality units; HU for CT)");
    println!(
        "  air         {:.1}% of voxels at or below -900",
        volume.fraction_at_or_below(-900.0) * 100.0
    );
    let w = options.window;
    let (floor, ceiling) = (w.center - w.width / 2.0, w.center + w.width / 2.0);
    println!(
        "  window      {floor} .. {ceiling} -> 0..1; {:.1}% clamped low, {:.1}% clamped high",
        volume.fraction_at_or_below(floor) * 100.0,
        (1.0 - volume.fraction_at_or_below(ceiling)) * 100.0
    );
    let stride = options.stride.unwrap_or(options.depth);
    let cuts = tubelets(volume.depth, options.depth, stride);
    println!(
        "  tubelets    {} of depth {}, stride {stride}; {} slice(s) left over at the end",
        cuts.len(),
        options.depth,
        volume.depth - cuts.last().map_or(0, |r| r.end)
    );
    let problems = stack.geometry().problems();
    if !problems.is_empty() {
        return Err(format!("stack {} is not a regular grid", stack.label()));
    }
    Ok(())
}

fn embed_command(options: Options) -> Result<(), String> {
    let config = Config::VIT_L_256;
    let frames = options.depth;
    if frames % config.tubelet != 0 {
        return Err(format!("--frames must be a multiple of {}", config.tubelet));
    }
    let study = open(&options.study)?;
    let stacks: Vec<Stack> = study.series.iter().flat_map(|s| s.stacks()).collect();
    let stack = select(&stacks, &options, frames)?;
    let g = stack.geometry();
    println!("stack       {}", stack.label());
    if let Some((x, y, z)) = g.voxel_mm() {
        println!("voxel       {x} x {y} x {z} mm");
    }
    let problems = g.problems();
    for p in &problems {
        println!("PROBLEM     {p}");
    }
    if !problems.is_empty() {
        return Err("the stack is not a regular grid; its tubelets would mix positions".into());
    }

    let started = Instant::now();
    let volume = Volume::load(&study, stack)?;
    let (lo, hi) = volume.range();
    println!(
        "volume      {} x {} x {}, {lo} .. {hi} HU, decoded in {:.1} s",
        volume.cols,
        volume.rows,
        volume.depth,
        started.elapsed().as_secs_f64()
    );
    let stride = options.stride.unwrap_or(frames);
    let cuts = tubelets(volume.depth, frames, stride);
    let wanted = if options.map.is_some() { cuts.len() } else { options.clips };
    // Spread the clips over the volume rather than taking neighbours only.
    let picks: Vec<usize> = match wanted.min(cuts.len()) {
        0 => return Err("the stack is shorter than one tubelet".into()),
        1 => vec![cuts.len() / 2],
        n => (0..n).map(|i| i * (cuts.len() - 1) / (n - 1)).collect(),
    };
    println!(
        "tubelets    {} of {frames} slices, stride {stride}; running {}",
        cuts.len(),
        picks.len()
    );

    let (device, backend) = device();
    let started = Instant::now();
    let mut checkpoint = weights::Checkpoint::open(&options.weights)
        .map_err(|e| format!("{e}\n(fetch the weights with scripts/fetch-weights.sh)"))?;
    let encoder = Encoder::load(&mut checkpoint, config, &device)?;
    device.sync().map_err(|e| format!("{e:?}"))?;
    println!(
        "encoder     {} ViT-L/16, {} layers, on {backend}; weights loaded in {:.1} s",
        encoder.family(),
        config.layers,
        started.elapsed().as_secs_f64()
    );
    println!(
        "input       {frames} frames x {}x{} -> {} tokens of {}",
        config.image,
        config.image,
        config.tokens(frames),
        config.hidden
    );

    // One embedding per frame pair: the mean of its grid of tokens.
    let per_position = config.grid() * config.grid();
    let mut rows = Vec::new();
    let mut seconds_total = 0.0;
    for (run, pick) in picks.iter().enumerate() {
        let range = cuts[*pick].clone();
        let clip = volume.tubelet(range.clone(), options.window, config.image);
        let started = Instant::now();
        let out = encoder.forward(&clip, frames, MEAN, STD, options.head_chunk);
        let dims = out.dims();
        let values: Vec<f32> = out
            .into_data()
            .try_to_vec()
            .map_err(|e| format!("reading the embeddings back: {e:?}"))?;
        let seconds = started.elapsed().as_secs_f64();
        if run > 0 {
            seconds_total += seconds;
        }
        let finite = values.iter().all(|v| v.is_finite());
        if picks.len() <= 8 || run == 0 || !finite {
            let mean = values.iter().sum::<f32>() / values.len() as f32;
            let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32).sqrt();
            println!(
                "clip {run:<6} slices {}..{}: embeddings {dims:?}, {seconds:.2} s{}, mean {mean:.4}, std {std:.4}",
                range.start,
                range.end,
                if run == 0 { " (includes shader compilation)" } else { "" },
            );
        }
        if !finite {
            return Err("the encoder produced NaN or infinite values".into());
        }
        for (pair, tokens) in values.chunks_exact(per_position * dims[1]).enumerate() {
            let mut centre = vec![0f32; dims[1]];
            for token in tokens.chunks_exact(dims[1]) {
                for (c, v) in centre.iter_mut().zip(token) {
                    *c += v / per_position as f32;
                }
            }
            // The frame index inside the clip leaves its own mark on the
            // embedding; grouping by it lets the analysis remove that.
            rows.push(similarity::Row {
                slice: range.start + pair * config.tubelet,
                group: pair,
                values: centre,
            });
        }
    }
    if picks.len() > 1 {
        println!(
            "latency     {:.2} s per clip after the first ({} clips)",
            seconds_total / (picks.len() - 1) as f64,
            picks.len()
        );
    }
    if let Some(usage) = device.memory_pool_usage() {
        println!(
            "memory pool {:.0} MB in use, {:.0} MB reserved",
            usage.bytes_in_use as f64 / 1e6,
            usage.bytes_reserved as f64 / 1e6
        );
    }
    let report = similarity::analyse(rows);
    report.print(g.step_mm.map_or(1.0, |(_, median, _)| median), 10);
    if let Some(path) = &options.map {
        report.write_png(path)?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("volume") => parse(&args[1..]).and_then(volume_command),
        Some("embed") => parse(&args[1..]).and_then(embed_command),
        Some("train") => parse(&args[1..]).and_then(train::train_command),
        Some("adapt") => parse(&args[1..]).and_then(adapt::adapt_command),
        Some("frames") => parse(&args[1..]).and_then(frames::frames_command),
        Some("align") => parse(&args[1..]).and_then(eval::align_command),
        Some("probe") => parse(&args[1..]).and_then(eval::probe_command),
        Some("score") => parse(&args[1..]).and_then(score::score_command),
        Some("paired") => parse(&args[1..]).and_then(paired::paired_command),
        Some("cache-teacher") => parse(&args[1..]).and_then(distill::cache_command),
        Some("distill") => parse(&args[1..]).and_then(distill::distill_command),
        Some("clinical") => parse(&args[1..]).and_then(clinical::clinical_command),
        Some("fetch") => fetch::fetch_command(&args[1..]),
        _ => Err(format!("{USAGE}\n{}", fetch::USAGE.trim_start_matches("usage:\n"))),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
