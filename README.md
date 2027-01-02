# dicom-jepa

DICOM volumes into JEPA encoders, in Rust. No Python anywhere: DICOM is read
with [dicom-rs](https://github.com/Enet4/dicom-rs), tensors run on
[Burn](https://burn.dev) (Metal, Vulkan/DX12/WebGPU, or CPU).

Status: a smoke test. It proves the path from a DICOM study to an embedding,
and to a training step,
runs end to end and says what it costs; it is not a trained medical model
and not a diagnostic tool.

## What it does

`dicom-jepa volume <folder | study.zip>` checks every series as a 3-D
volume, the things that go wrong silently on the way to a tensor:

- **Order.** Slices are placed by Image Position (Patient) projected on the
  slice normal. The report says whether Instance Number or file-name order
  would have matched, been reversed, or scrambled the volume.
- **Geometry.** In-plane spacing; the slice step measured from positions and
  compared with Slice Thickness; gaps, repeated positions, mixed
  orientation, gantry tilt.
- **Merged acquisitions.** A contrast series often holds several passes over
  the same anatomy under one Series Instance UID. They are split by
  Acquisition Number; stacked by position they would interleave two points
  in time.
- **Intensity.** Values are stored values with Rescale Slope/Intercept
  applied (HU for CT). A window (`soft`, `lung`, `bone` or `center,width`)
  maps them to `0..1`, and the report says how much it clamps.
- **Tubelets.** The stack is cut into fixed-depth sub-volumes.

`dicom-jepa embed <folder | study.zip>` pushes one stack through a frozen
[V-JEPA 2](https://github.com/facebookresearch/vjepa2) ViT-L encoder, slices
standing in for video frames, and prints the embedding shape, seconds per
clip, the memory pool, and how embeddings relate along the scan axis.
`--map out.png` runs every tubelet and writes the position-by-position
similarity matrix.

`dicom-jepa train <folder | study.zip>` fits **MiniJepa3D**, a small JEPA
(context encoder, predictor, exponential-moving-average target encoder,
about 3.1 M parameters) on the stacks of one study. Tubelets of
16 x 128 x 128 become 512 tokens; one 6 x 6 x 6 block of tokens is hidden
and predicted in latent space with an L1 loss. One stack is held out. The
run reports the loss, the spread of the target embeddings (the collapse
monitor), and how the held-out stack's embeddings relate along the scan
axis before and after.

With `--hold-out K` the folder is a corpus: each subfolder is one patient,
the largest regular stack of each is used, and the last `K` patients in
name order are held out, so the check runs on patients the model never
saw. Patients without a regular stack are skipped and named.
`--save encoder.safetensors` writes the target encoder with its sizes, input
statistics and window in the file's metadata.

`dicom-jepa align` and `dicom-jepa probe` evaluate a saved encoder on a
corpus without retraining: nearest-neighbour matching between held-out
patients, and linear probes for the tumour, on clips and on single
tokens, from DICOM Segmentation objects in the patient folders. The probe
penalty is chosen by cross-validation over whole training patients and
every held-out score comes with an interval from resampling patients. Results are in [TIMELINE.md](TIMELINE.md).

## Run it

```sh
scripts/fetch-weights.sh          # 1.3 GB into tmp/weights/, not committed
cargo run --release -- volume path/to/study
cargo run --release -- embed  path/to/study --map tmp/zsim.png
cargo run --release -- train  path/to/study --steps 300
cargo run --release -- train  samples/idc/nsclc_radiomics --hold-out 16 --steps 3000 --save tmp/runs/enc.safetensors
cargo run --release -- align  samples/idc/nsclc_radiomics --hold-out 16 --mini tmp/runs/enc.safetensors
cargo run --release -- probe  samples/idc/nsclc_radiomics --hold-out 16 --mini tmp/runs/enc.safetensors \
    --vjepa tmp/weights/vjepa2-vitl-fpc64-256.safetensors
cargo run --release -- probe  samples/idc/nsclc_radiomics --hold-out 80 --mini tmp/runs/enc.safetensors \
    --ctfm tmp/weights/ct-fm-feature-extractor.safetensors --out tmp/runs/ctfm   # CT-FM; also writes patients.tsv
cargo run --release -- paired tmp/runs/a/fine-brick-dice.tsv,tmp/runs/b/fine-brick-dice.tsv   # two encoders, patient by patient
cargo run --release -- clinical tmp/runs/ctfm/patients.tsv --clinical lung1-clinical.csv   # stage and survival
cargo run --release -- score  path/to/ct --mini tmp/runs/enc.safetensors --probe tmp/runs/out/probe.txt \
    --out tmp/runs/scores.tsv   # one scan, with the probe that `probe --out` wrote; nothing is fitted
cargo run --release -- adapt  samples/idc/nsclc_radiomics --hold-out 80 --steps 600 --batch 4 \
    --vjepa-windows soft+lung+bone --save tmp/runs/lora.safetensors      # V-JEPA 2 with adapters, see below
cargo test --release -- --ignored reference                 # the V-JEPA 2 port against reference values
cargo run --release -- fetch  nsclc_radiomics --count 100   # see "Public data"
/usr/bin/time -l target/release/dicom-jepa embed path/to/study   # peak memory on macOS
```

The default build targets Apple GPUs. Elsewhere:
`--no-default-features --features wgpu` (Vulkan, DX12) or `--features flex`
(CPU, slow).

## Where it stands

The path works end to end on public data: fetch a collection, check and
load the volumes, train MiniJepa3D across patients, save the encoder, and
evaluate it on patients it never saw. The measurements so far, in order
and with their caveats, are in [TIMELINE.md](TIMELINE.md). In short:

- Frozen V-JEPA 2 ViT-L on 16 x 256 x 256 clips: 0.55 s per clip, 2.9 GB
  peak, on an Apple M2 Max.
- MiniJepa3D, 3.1 M parameters, trains for 3,000 steps in about 15
  minutes. Without a repair its context encoder collapses to an effective
  rank of about 1.5 out of 192. Two repairs are in: the SADL penalty and a
  plain variance term.
- The current evaluation is the whole of NSCLC-Radiomics: 336 patients to
  train, 80 held out, intervals from resampling patients.
- Matching anatomy between held-out patients: 75 mm median error at
  random initialisation, 42 mm with the variance term, 36 mm with SADL,
  33 mm with frozen V-JEPA 2 (30 mm when it gets three HU windows as
  colours), 30 mm with frozen V-JEPA 2.1, 27 mm with frozen CT-FM, and
  24 mm with MiniJepa3D distilled from V-JEPA 2.1.
- Linear probes for the tumour segmentation, AUROC on the 80 patients:

  | | 48 mm clips | Single tokens |
  |---|---|---|
  | Height or position only | 0.83 | 0.88 |
  | MiniJepa3D, random init | 0.75 | 0.87 |
  | MiniJepa3D, variance term | 0.80 | 0.88 |
  | MiniJepa3D, SADL | 0.81 | 0.89 |
  | MiniJepa3D, SADL, three HU windows | 0.82 | 0.91 |
  | MiniJepa3D, distilled from frozen V-JEPA 2.1 | 0.84 | 0.96 |
  | V-JEPA 2 ViT-L, frozen | 0.85 | 0.96 |
  | V-JEPA 2 ViT-L, frozen, three HU windows as colours | 0.87 | 0.96 |
  | V-JEPA 2.1 ViT-L, frozen | 0.84 | 0.97 |
  | V-JEPA 2.1 ViT-L, frozen, three HU windows as colours | 0.85 | 0.97 |
  | CT-FM, frozen | 0.83 | 0.96 |

- The three large frozen encoders side by side (V-JEPA with three HU
  windows; CT-FM is a 3-D CNN of 78 M parameters pretrained on 148,000 CTs). Bricks are a
  quarter of a token, about 6 x 30 x 30 mm; Dice is the tumour's volume
  from thresholded brick scores, where the best any choice of whole
  bricks can reach is 0.52:

  | | V-JEPA 2 | V-JEPA 2.1 | CT-FM |
  |---|---|---|---|
  | Matching anatomy, median error | 30 mm | 30 mm | 27 mm |
  | Tumour touches the 48 mm clip, AUROC | 0.87 | 0.85 | 0.83 |
  | Tumour fills the token, AUROC | 0.96 | 0.97 | 0.96 |
  | Tumour fills the brick, AUROC | 0.96 | 0.98 | 0.96 |
  | Brick Dice | 0.20 | 0.26 | 0.18 |
  | Brick average precision | 0.39 | 0.53 | 0.37 |

  CT-FM matches anatomy best; V-JEPA 2.1 traces the tumour best. Patient
  by patient on the same 80, V-JEPA 2.1 is ahead of V-JEPA 2 by 0.06
  [0.03, 0.09] in brick Dice and 0.14 [0.10, 0.18] in average precision,
  and ahead of CT-FM by 0.08 [0.05, 0.11] and 0.16 [0.10, 0.21];
  V-JEPA 2 against CT-FM is not decided. No such comparison was made for
  matching anatomy. The NSCLC-Radiomics scans may have been among
  CT-FM's unlabelled pretraining data. Position alone gives a brick Dice
  of 0.03.
- Stage and survival from one row per patient (the mean token over the
  thorax, or over the tumour): no encoder is better than tumour volume,
  age and sex together on two-year survival, overall stage, T stage or
  lymph nodes. A mean of tokens and a linear fit is a weak test, and 80
  held-out patients leave wide intervals.

- So: trained MiniJepa3D encoders are clearly better than random
  initialisation, none beats knowing the clip's height, and a frozen
  general video model a hundred times their size is well ahead of all of
  them. That is the gap to close.
- With three HU windows the variance term collapses again (effective rank
  3.8, no better than random) while SADL holds. With one mean and standard
  deviation per channel, SADL on three windows is the best MiniJepa3D so
  far.
- Four times the steps (12,000) lifts that encoder's average precision
  on tumour bricks from 0.18 to 0.24 (paired difference +0.06
  [+0.03, +0.10]) and leaves clips, tokens and alignment where they
  were. A convolutional stem with tissue-biased masking (`--conv-stem
  --tissue-mask`), at 3,000 steps, was no better and worse in alignment
  (54 mm against 36 mm).
  Augmenting the training clips (`--augment`: crop, small rotation, HU
  shift, noise) at 12,000 steps changed nothing on the tumour and also
  made alignment worse (57 mm).
- Distillation closes most of the gap. `cache-teacher` stores frozen
  V-JEPA 2.1's tokens for the training patients' clips; `distill` trains
  MiniJepa3D (3.0 M parameters, 128 x 128 input) to give them. On the
  held-out patients' tumour bricks its average precision is 0.47,
  against 0.24 from scratch and 0.64 for the teacher (about 300 M
  parameters, 256 x 256 input); both differences are clear of zero
  patient by patient. What it gains comes from an encoder trained on
  video, not from CT alone. A second seed gives the same numbers to
  about 0.01.
- With patches of 8 pixels (`cache-teacher --fine`, `distill --patch 8`)
  the distilled MiniJepa3D has the teacher's own grid, 16 x 16 tokens
  per slice pair, and is probed on the fine bricks of the table above:
  brick Dice 0.21 and average precision 0.42 with 2.7 M parameters (0.22
  and 0.41 with a second seed), against 0.26 and 0.53 for V-JEPA 2.1 and
  0.03 and 0.05 for position. Averaged back onto the token grid it
  gives what the student with patches of 16 gives; a gain in average
  precision there (+0.04, +0.03) is clear of zero in one seed of two.
  It trains in about six hours against one and a half.
- Both together (`distill --patch 8 --width 384`, 10.8 M parameters,
  12,000 steps, ten hours) give fine-brick Dice 0.26 and average
  precision 0.48, against 0.21 and 0.42 for the 192-wide student at the
  same steps (both differences clear of zero patient by patient) and
  0.26 and 0.53 for V-JEPA 2.1: in Dice the difference to the teacher is
  not shown (-0.006 [-0.03, +0.02]), in average precision the teacher
  stays ahead (-0.05). A second seed gives 0.25 and 0.50 and reads the
  same way: ahead of the 192-wide student in both, level with the
  teacher in Dice (-0.012 [-0.04, +0.02]), behind in average precision
  (-0.035 [-0.07, -0.00]).
  Twice the steps (24,000, twenty hours) are not shown to help: 0.26
  and 0.50 with one seed, 0.25 and 0.48 with the other, a gain over
  12,000 steps in one seed of two. Over the four runs the student is
  level with the teacher in Dice within about 0.04 and behind by about
  0.04 in average precision.
  A deeper student (`--blocks 9`, 16.1 M parameters) gives 0.26 and
  0.50 and is not ahead of both seeds either.
- On a second collection (NSCLC Radiogenomics, 139 patients, another
  hospital, thinner slices, smaller tumours; `probe --test`, nothing
  fitted there) the students stay well above position and density
  (average precision 0.19 and 0.12 in two seeds against 0.01) and fall
  far behind the teacher (0.35), which they were level with in Dice on
  the held-out patients above. The two seeds, alike on those, differ
  there, and the wider student is not reliably ahead of the 2.7 M one
  (0.13). What is said above about the student holds for patients like
  its training patients.
- Taught on both collections (336 and 143 patients, `distill --also`,
  nothing else changed) and judged on a third (RIDER Lung CT, 29
  patients, nothing fitted there), the student reaches average
  precision 0.37 and 0.35 in two seeds against 0.19 and 0.10 for the
  one-collection student and 0.42 for the teacher: ahead of both old
  seeds in both new ones, still behind the teacher (-0.05 and -0.07).
  On the held-out patients of the first collection it loses nothing
  (0.25 Dice, 0.51 and 0.52 average precision). Whether more patients
  or a second kind of scan did it is not separated.
- On a fourth collection (NLSTSeg, 574 patients, low-dose screening
  scans of four makers, small lesions, nothing fitted there) the
  two-collection student has average precision 0.25 and 0.27 against
  0.09 and 0.07 for the one-collection student and 0.32 for the
  teacher. Fitting the probe on both collections as well (`probe
  --also`) lifts all three by the same +0.20 to +0.22: 0.45 and 0.49
  for the student, 0.53 for the teacher. So the linear probe was as
  much a part of the fall on foreign scans as the encoder, for the
  teacher too; the student stays behind the teacher by 0.03 to 0.08
  under either probe. Dice is 0.11 and 0.12 of a ceiling of 0.34.
- Teaching on 579 more scans without outlines (screening CT of other
  NLST patients, 1,058 training patients in place of 479, same steps)
  is not shown to help on any of the three sets: it brings the weaker
  seed up to the better one on NLSTSeg (0.49 both) and moves nothing
  else. The student stays 0.03 to 0.07 behind the teacher in average
  precision.
- V-JEPA 2.1 was trained at 384 pixels and is run at 256 above. At 384
  (`--vjepa-size 384`, 3.4 times the time per clip) it gives fine-brick
  Dice 0.28 and average precision 0.54; the difference to 256 is not
  clear of zero patient by patient (+0.018 [-0.00, +0.04], +0.014
  [-0.01, +0.04]).
- On fine bricks the 2.7 M student is level with frozen V-JEPA 2 (0.20
  and 0.39) and ahead of frozen CT-FM in Dice (0.18; +0.03 and +0.04 in
  two seeds, clear of zero), with CT-FM probed on its own coarser grid.
- For survival (`clinical`, a ridge Cox model) no encoder adds to tumour
  volume, age and sex on the 80 held-out patients: not the students, not
  V-JEPA 2, V-JEPA 2.1 or CT-FM. The reference itself reaches a
  concordance of 0.54.
- A student twice as wide (`distill --width 384`, 11.2 M parameters) on
  the token grid raises brick average precision from 0.47 to 0.51 (0.46
  to 0.52 with a second seed; both differences clear of zero patient by
  patient) and the token AUROC from 0.96 to 0.97. Brick Dice stays at
  0.12 and matching anatomy at 24 mm.
- `score` puts one CT through a saved encoder and the probe that
  `probe --out` wrote beside its tables, and gives a score per brick and
  the bricks at or above the threshold fixed on the training patients.
  For a held-out patient it gives the probe's own scores. On an M2 Max
  a scan of 131 slices takes 1.0 s and 2.2 GB at peak with the 2.7 M
  student on patches of 8, and 1.5 s and 3.9 GB with the 10.8 M one. It
  is research output on public data, not a medical device, and in 22 of
  the 80 held-out patients (16 to 22 with the wider student, by seed) no brick it flags
  holds tumour.
- One seed per configuration, except where a second is named.

### SADL, an ablation

`train --sadl-weight L` adds the Supply And Demand Loss of Sun et al.
([arXiv:2611.21596](https://arxiv.org/abs/2611.21596)) to the context
encoder: a one-sided penalty that is active only while the encoder's
representation has less capacity than the targets demand. It adds no
parameters and nothing at inference; saved encoders have the same format
and work with `align` and `probe` unchanged. The default weight is 0,
which trains exactly as before and only reports the same quantities
(demand, supply, effective rank) in the log.

It is an ablation against the moving-average and L1 baseline, not the
paper's setup: there is no demand regulariser here, so only the supply
side of the method is tested. `--sadl-eps`, `--sadl-alpha` and
`--sadl-target-q` (a fixed demand) are the other switches; the math and
every deviation from the reference code are in `src/sadl.rs`.

`train --var-weight V` is the simpler repair to compare it with: the
variance term of VICReg on the same tokens, without the covariance term.

### Several HU windows as input channels

`train --windows soft+lung+bone` gives MiniJepa3D one input channel per
window instead of the single `--window`. Up to eight of `soft`, `lung`,
`bone` or `center,width`, joined by `+`. The windows are stored in the
saved encoder, and `align` and `probe` read them from there. Each channel
has its own input mean and standard deviation, from the training stacks;
the first three-window measurements in the timeline shared one pair.

```sh
cargo run --release -- train samples/idc/nsclc_radiomics --hold-out 16 --steps 3000 \
    --sadl-weight 0.01 --save tmp/runs/enc-sadl.safetensors
```

### Adapting V-JEPA 2

`adapt` trains low-rank adapters (LoRA, rank 8 by default) on the query
and value projections of the last eight encoder blocks and of all
predictor blocks, with the JEPA task on CT clips of 16 x 256 x 256; the
pretrained weights stay frozen. The target is the pretrained encoder plus
a moving average of the adapters, so the first step sees exactly the
pretrained model. `--sadl-weight` adds the SADL penalty as in `train`.
Only the target encoder's adapters are saved (about 1 MB); `align` and
`probe` fold them into the weights with `--vjepa-lora`.

On an Apple M2 Max a clip takes 1.5 to 5 s and the run peaks near 15 GB.

Result, on the 80 held-out patients with three HU windows: no measurable
change. 600 steps of 4 clips, with or without SADL, leave alignment at
30 mm, the clip probe at 0.87 and the token probe at 0.96, the same as
the frozen encoder, although the model's own loss on CT fell (0.555 to
0.496 without SADL). This is a light adaptation, about 7 % of one pass
over the training clips; it shows that this much does not help, not that
adaptation cannot. Details in the timeline.

## What is verified, and what is not

- The V-JEPA 2 encoder is a port of the `transformers` implementation.
  Its output is compared with the reference on one synthetic clip of
  16 x 256 x 256: relative error 1.7e-5 over all 2,048 x 1,024 values,
  largest single difference 3e-3 on values with a standard deviation of
  3, smallest cosine between matching tokens 0.99999997. The reference
  values were produced once, outside this repository, with `transformers`
  5.27.1 on PyTorch 2.16.0; a sample of them is in
  [fixtures/](fixtures/vjepa2-vitl-fpc64-256.reference.txt) and
  `cargo test --release -- --ignored reference` checks the port against
  it (it needs the checkpoint). The predictor is ported and checked the
  same way (relative error 3e-6 on 256 predicted tokens). Folding adapters
  into the weights is checked against applying them beside the weights.
  Other clip lengths are not covered.
- The V-JEPA 2.1 encoder (ViT-L, `scripts/fetch-weights.sh 2.1`) is read by
  the same code and checked against Meta's own model code and checkpoint:
  relative error 4e-6 at 16 x 256 x 256 and 3e-6 at 8 x 384 x 384
  ([fixture](fixtures/vjepa2.1-vitl-384.reference.txt)). Its predictor is
  not ported. `--vjepa` takes either checkpoint.
- The CT-FM feature extractor (`scripts/fetch-weights.sh ct-fm`, `--ctfm`),
  a 3-D CNN pretrained on CT, is a port of MONAI's `SegResEncoder`, checked
  against MONAI with the published weights on a synthetic volume: all five
  levels agree to 6e-5 ([fixture](fixtures/ct-fm.reference.txt)).
- Preprocessing differs from the video pipeline on purpose: the full field
  of view is resized to 256 x 256 (the reference resizes to 292 and
  centre-crops), and one grey channel is copied to three.
- Multi-frame (enhanced) DICOM instances are skipped.
- The tumour labels are segment GTV-1 of NSCLC-Radiomics: the primary
  tumour only. Involved lymph nodes are not in it, so nodal disease counts
  as negative and no encoder can reach a perfect score on the probe.
- The lungs are found by a threshold on air-like area per slice, not by a
  segmentation.

## Data and weights

No studies and no weights are in this repository. The V-JEPA 2 checkpoint
is `facebook/vjepa2-vitl-fpc64-256` on Hugging Face, MIT licence, by Meta
FAIR. Bring your own DICOM; do not commit patient data, anonymised or not.

## Public data

`fetch` downloads series of one collection of the NCI Imaging Data Commons
(IDC), one per patient, patients in order, into `samples/idc/<collection>/<patient>/<series>/`
(ignored by git), with a `series-<modality>.tsv` beside them. It reads the IDC index,
which it does not download itself:

```sh
curl -fL --create-dirs -o tmp/idc/idc_index.parquet \
  https://github.com/ImagingDataCommons/idc-index-data/releases/download/26.0.0/idc_index.parquet
cargo run --release -- fetch nsclc_radiomics --count 100 --list   # what it would fetch
cargo run --release -- fetch nsclc_radiomics --count 100
cargo run --release -- fetch nsclc_radiomics --count 100 --modality SEG --min-slices 1   # tumour segmentations
```

Files come from the public `idc-open-data` bucket over anonymous HTTPS; a
second run fetches only what is missing. Each collection has its own
licence, printed before the download: NSCLC-Radiomics is CC BY-NC 3.0
(non-commercial, cite DOI 10.7937/k9/tcia.2015.pf0m9rei).

## Licence

MIT or Apache-2.0, at your option.
