# Timeline

What was tried, in order, with the numbers each step produced. Entries are
not rewritten afterwards: a later entry corrects an earlier one by saying
so. The README says where things stand; this file says how they got there.

All timings are from one Apple M2 Max on Burn's Metal backend.

## 2026-12-21 · One CT study: volume checks and a frozen V-JEPA 2 pass

Commit `af211f4`. The first question was whether a DICOM study can be turned
into encoder input at all, and what one forward pass costs.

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

Not verified at this point, and still not: the V-JEPA 2 encoder is a port
whose outputs have not been compared number for number with the reference.

## 2026-12-21 · MiniJepa3D, 300 steps on the same study

Commit `5ad27ca`. A small trainable JEPA, to prove the training loop.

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

A bug found on the way: the target encoder was first made with
`encoder.clone().no_grad()`. In Burn a clone shares its parameters, so
this froze the online encoder too and only the predictor trained; before
and after numbers were identical. The target now owns its parameters.

## 2026-12-22 · 100 CT series from NSCLC-Radiomics

Commit `0f521df`. `fetch` reads the IDC index and downloads one CT series
per patient, LUNG1-001 to LUNG1-100: 12,048 files, 5.9 GB, 205 s. All are
512 x 512 at a 3 mm slice step; 98 have 0.977 mm pixels. 82 to 297 slices
per series. Four series are irregular in the source data and are skipped
from here on: LUNG1-014, -021 and -085 have missing slices (6 mm gaps),
LUNG1-095 has steps down to 1 mm. The collection is CC BY-NC 3.0.

## 2026-12-22 · MiniJepa3D across patients: the v0.1 baseline

Commit `8e166e1`.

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

## 2026-12-22 · Checkpoints, cross-patient alignment, a linear probe

Commit `7c827ef`. `train --save` writes the target encoder; the retrained
run reproduced the numbers above exactly. The 100 matching tumour
segmentations (DICOM SEG, 2 GB) were fetched; all 96 regular patients have
a usable GTV-1 segment.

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
- The V-JEPA 2 port is unverified (see the first entry).
