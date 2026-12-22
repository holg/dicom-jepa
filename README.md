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
patients, and a linear probe for tumour presence from DICOM Segmentation
objects in the patient folders. See "Measured".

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
cargo run --release -- fetch  nsclc_radiomics --count 100   # see "Public data"
/usr/bin/time -l target/release/dicom-jepa embed path/to/study   # peak memory on macOS
```

The default build targets Apple GPUs. Elsewhere:
`--no-default-features --features wgpu` (Vulkan, DX12) or `--features flex`
(CPU, slow).

## Measured

One anonymised five-series abdominal CT (970 files) on an Apple M2 Max,
16-slice tubelets at 256 x 256, giving 2,048 tokens of width 1,024 per clip:

| | |
|---|---|
| Seconds per clip, after the first | 0.55 |
| First clip, with shader compilation | 1.05 |
| Weights loaded | 1.7 s |
| Peak memory footprint of the process | 2.9 GB |

On that study the checks found that file-name order scrambles every series,
that Instance Number order is the reverse of position order, and that the
501-slice contrast series is two acquisitions (217 and 284 slices) sharing
217 positions.

Embeddings of frame pairs 5 mm apart have a mean cosine of +0.79 after
centring, falling steadily to about -0.7 at 400 mm: position along the body
is the dominant structure, with no training on CT.

### MiniJepa3D, 300 steps

Same study and machine: trained on the non-contrast stack and the first
contrast pass (454 distinct tubelet start positions), the second contrast
pass held out. Batch 16, 81 s in all, 3.7 steps per second.

| | start | step 100 | step 299 |
|---|---|---|---|
| Latent L1 loss | 0.92 | 0.23 | 0.29 |
| Target embedding spread | 0.60 | 0.33 | 0.50 |

The loss falls and the spread dips, then recovers: no collapse. On the
held-out stack the variance across positions doubles (0.005 to 0.010) and
the cosine between positions 80 mm apart drops from +0.21 to +0.08 while
neighbours at 5 mm stay at +0.9. That is a loop that learns, on one
patient, in 81 seconds. It is not evidence of a useful encoder: an
untrained encoder with fixed position embeddings already scores +0.88 for
neighbours, and train and held-out stacks are the same anatomy.

### MiniJepa3D across patients: the v0.1 baseline

The first 100 patients of NSCLC-Radiomics (see "Public data"); four have
missing slices and are skipped. 80 patients train (8,294 distinct tubelet
start positions at 3 mm slice step), 16 are held out (LUNG1-083 to
LUNG1-100). 3,000 steps, batch 16, soft-tissue window, seed 1: 815 s on the
same machine, 3.7 steps per second, 1.5 GB reserved in the memory pool.

| | start | step 1000 | step 2000 | step 2999 |
|---|---|---|---|---|
| Latent L1 loss | 0.92 | 0.31 | 0.17 | 0.19 |
| Target embedding spread | 0.58 | 0.73 | 0.69 | 0.65 |

On the 16 held-out patients, target encoder, before and after training:

| | before | after |
|---|---|---|
| Variance across positions | 0.004 | 0.046 |
| Cosine at 6 mm | +0.86 | +0.93 |
| Cosine at 24 mm | +0.55 | +0.72 |
| Cosine at 96 mm | -0.20 | -0.11 |
| Cosine at 156 mm | -0.33 | -0.39 |

The encoder separates positions along the body about twelve times more
strongly than at initialisation, on patients it never saw. These are
within-patient similarities: they do not show that the same anatomy in two
patients lands close together, nor that the features help any task.

### Two checks of that encoder

Both use the encoder saved by `train --save` and the same 16 held-out
patients, one embedding per 16-slice clip (the mean of its tokens), and
compare against the same architecture at random initialisation.

**Cross-patient alignment, no labels** (`align`). Each clip of one held-out
patient is matched to its nearest clip by cosine in every other held-out
patient (6,900 matches); the error is the difference in relative height in
the scan.

| | median error | matches within 10 % | rank correlation |
|---|---|---|---|
| A random match | 26.3 % | | |
| Random init | 20.0 % | 28.8 % | +0.23 |
| Trained | 17.9 % | 31.2 % | +0.30 |

Training helps a little; it is not a dramatic result. Relative height is
also a blunt ruler here: scans in this collection cover between 25 and
90 cm of body, so the same anatomy sits at different relative heights in
different patients and a perfect matcher would still show an error.

**Linear probe** (`probe`). A clip is positive when the radiation
oncologist's tumour segmentation (segment GTV-1 of the collection's SEG
objects) touches it. Logistic regression on the 80 training patients
(1,069 clips, 33 % positive), AUROC on the 16 held-out ones (233 clips,
24 % positive).

| Features | Width | AUROC train | AUROC held out |
|---|---|---|---|
| Relative height of the clip, and its square | 2 | 0.76 | 0.77 |
| MiniJepa3D, random init | 192 | 0.84 | 0.67 |
| MiniJepa3D, trained | 192 | 0.80 | 0.68 |
| V-JEPA 2 ViT-L, frozen | 1,024 | 0.99 | 0.68 |

No embedding beats knowing where in the scan the clip is, and the trained
MiniJepa3D is not distinguishable from its random initialisation. That is
the baseline to beat. What limits the reading of it:

- 16 held-out patients is a small test set; differences of a few
  hundredths are noise.
- Mean pooling over a 48 mm slab of the whole field of view may wash out a
  tumour that fills a few tokens.
- The probe's regularisation is one fixed value, not tuned; V-JEPA 2 fits
  the training clips almost perfectly and does not transfer, which is
  overfitting of the probe as much as a statement about the features.
- The V-JEPA 2 port is unverified (see below).

## What is not verified

- The encoder is a port of the `transformers` implementation, checked by
  reading, by tensor shapes against the checkpoint, and by the behaviour
  above. **Its outputs have not been compared number for number with the
  reference implementation.** Treat the embeddings as plausible, not as
  certified V-JEPA 2 features, until that comparison exists.
- Preprocessing differs from the video pipeline on purpose: the full field
  of view is resized to 256 x 256 (the reference resizes to 292 and
  centre-crops), and one grey channel is copied to three.
- Multi-frame (enhanced) DICOM instances are skipped.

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
