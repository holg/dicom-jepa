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

## 2026-12-22 · The probe redone: tuned, token-level, de-confounded, with intervals

The first probe had one fixed penalty, one pooled vector per clip, no
handle on scan height and no error bars. This entry replaces its protocol;
its numbers above stay as they were measured.

What changed:

- **Penalty by cross-validation.** The L2 penalty is chosen from seven
  values between 1e-4 and 100 by 5-fold cross-validation over whole
  training patients (never over clips), with features standardised inside
  each fold. Nothing is chosen on the held-out patients.
- **Intervals.** Every held-out AUROC has a 95 % interval from resampling
  whole held-out patients (1,000 resamples for clips, 300 for tokens);
  differences between feature sets use the same resamples.
- **Token-level labels.** The GTV-1 masks are mapped onto the token grid:
  a token (2 slices by one eighth of the image each way) is positive when
  the tumour fills at least 5 % of it, negative when untouched, and left
  out of the scoring in between. Tokens in the air around the patient
  (mean below -950 HU) are left out. Training uses at most 150 tokens per
  patient and class; the held-out side uses all of them. V-JEPA 2 tokens
  are averaged 2 x 2 in plane onto the same grid.
- **Height.** Three handles: height beside the embedding as extra
  features; clips restricted to those that overlap the lungs; and, for
  tokens, an AUROC that counts only pairs from the same slab (same
  patient, clip and depth layer), which removes height altogether.
- **Lungs.** Found per scan from the area of voxels between -950 and
  -500 HU. Every slice in this collection carries about 200 cm2 of such
  voxels from table and padding, so the scan's smallest value is taken as
  background and the lungs must add 40 % of their largest addition to it.
  My first version used a fixed 30 cm2 threshold and called every slice
  lung; that was caught because "lungs only" changed nothing.

Same encoder (`nsclc-3000`), same 80 / 16 patients. AUROC on the held-out
patients, interval in brackets; "cv" is the cross-validated AUROC inside
the training patients.

**Clips: does the tumour touch the clip?** (233 held-out clips, 24 %
positive; one mean-pooled vector per clip)

| Features | Width | Penalty | cv | Train | Held out |
|---|---|---|---|---|---|
| Height and its square | 2 | 1e-4 | 0.76 | 0.76 | 0.77 [0.68, 0.86] |
| MiniJepa3D, random init | 192 | 0.01 | 0.63 | 0.83 | 0.68 [0.58, 0.78] |
| MiniJepa3D, trained | 192 | 0.1 | 0.71 | 0.76 | 0.67 [0.54, 0.79] |
| V-JEPA 2 ViT-L, frozen | 1,024 | 0.1 | 0.82 | 0.94 | 0.72 [0.59, 0.83] |

Differences: trained minus height -0.10 [-0.18, -0.03]; V-JEPA 2 minus
height -0.05 [-0.13, +0.03]; trained minus random init -0.01
[-0.18, +0.16]. Putting height beside the embedding does not help: 0.72
(random init), 0.69 (trained), 0.72 (V-JEPA 2), all below height alone.

**Clips that overlap the lungs only** (161 held-out clips, 34 % positive)

| Features | cv | Train | Held out |
|---|---|---|---|
| Height and its square | 0.69 | 0.69 | 0.67 [0.53, 0.81] |
| MiniJepa3D, random init | 0.54 | 0.83 | 0.57 [0.43, 0.71] |
| MiniJepa3D, trained | 0.61 | 0.66 | 0.57 [0.40, 0.72] |
| V-JEPA 2 ViT-L, frozen | 0.77 | 0.94 | 0.62 [0.47, 0.76] |

**Tokens: does the tumour fill the token?** (42,642 held-out tokens, 1 %
positive; training 14,707 sampled tokens, 18 % positive)

| Features | Width | cv | Held out | Same slab only |
|---|---|---|---|---|
| Position (height, row, column, squares) | 6 | 0.85 | 0.84 [0.72, 0.91] | 0.86 [0.82, 0.94] |
| Position, mean and spread of HU | 8 | 0.85 | 0.87 [0.73, 0.94] | 0.88 [0.77, 0.92] |
| MiniJepa3D, random init | 192 | 0.85 | 0.87 [0.82, 0.90] | 0.90 [0.81, 0.93] |
| MiniJepa3D, trained | 192 | 0.85 | 0.89 [0.83, 0.92] | 0.92 [0.82, 0.95] |
| V-JEPA 2 ViT-L, frozen | 1,024 | 0.95 | 0.90 [0.81, 0.97] | 0.90 [0.82, 0.99] |

Differences to position: V-JEPA 2 +0.06 [+0.01, +0.12]; trained +0.05
[-0.05, +0.15]; random init +0.03 [-0.04, +0.14]. Trained minus random
init +0.01 [-0.02, +0.04].

**Clips scored from their tokens' probe scores** (clips that overlap the
lungs, held out): taking the best token, or the mean of the best eight,
is worse than mean pooling for MiniJepa3D (0.43 and 0.49 trained, 0.51
and 0.54 random init) and about the same for V-JEPA 2 (0.67 and 0.67).

**Alignment, anchored to the lungs** (`align`, 6,900 matches): error in mm
below the top of the lungs instead of relative height.

| | Median error | Within 30 mm | Rank correlation |
|---|---|---|---|
| A random match | 108 mm | | |
| Random init | 81 mm | 23.2 % | +0.23 |
| Trained | 72 mm | 25.7 % | +0.30 |

What this says:

- Tuning the penalty did what it should: V-JEPA 2 no longer fits the
  training clips perfectly (0.94, was 0.99) and its held-out score rose
  from 0.68 to 0.72. It did not change the picture: on clips, nothing
  beats height.
- On tokens the embeddings carry something beyond position, most clearly
  V-JEPA 2, whose interval for the difference excludes zero. For
  MiniJepa3D the gain over position, and the gain of training over random
  initialisation, are inside the intervals. The same-slab numbers point
  the same way and are no sharper.
- The trained MiniJepa3D is still not distinguishable from its random
  initialisation on any tumour measure. On alignment it is a little
  better by either ruler, and the lung anchor did not sharpen that either.
- 16 held-out patients give intervals about 0.2 wide for clips. The
  comparisons that matter are smaller than that. More held-out patients,
  or cross-validation over all 96, would be needed to separate them.

What limits the labels themselves: in NSCLC-Radiomics, GTV-1 is the
primary tumour only. Involved lymph nodes are not part of it, so a clip
full of mediastinal nodal disease counts as negative, and small primaries
fill few tokens. A perfect encoder would not reach 1.0 on this task.

Not done from the list this entry answers:

- The V-JEPA 2 port is still not checked number for number. The reference
  is the Python `transformers` implementation, and this project keeps
  Python out; that check needs a decision on how to get reference values.
- No attentive or multiple-instance pooling probe; only best-token and
  best-eight pooling of linear token scores.
- No cross-validation over all 96 patients; the 80 / 16 split is kept so
  the numbers stay comparable with the entries above.
- The lung anchor is a threshold on air-like area, not a segmentation,
  and has not been checked against one.

## 2026-12-22 · SADL as an ablation: the baseline encoder was close to one direction

`train --sadl-weight` adds the Supply And Demand Loss of Sun et al.
(arXiv:2611.21596) to the context encoder. With weight 0 nothing changes
in training, but the same quantities are measured on the logged steps,
and that measurement is the first finding of this entry.

What this is and is not. The paper pairs SADL with a demand regulariser
on the endpoint (SIGReg and others) and reads part of the demand from it.
MiniJepa3D has no such regulariser, so that part (`q_reg`) is 1 and the
demand is the excitation of the targets to the power 0.5. This run
therefore tests SADL's push on the supply side alone, together with the
moving-average target and the L1 loss. It is a minimal adaptation, not a
reproduction of the paper's setup. The other choices (the normalised
target tokens as `Z`, tokens as rows, how the log-determinants are
differentiated) are in the documentation of `src/sadl.rs`.

**The baseline, measured.** Effective rank is the participation ratio of
the covariance of the context encoder's output over the tokens of a
batch, between 1 and 192. "Varies" is the share of that output's energy
that differs between tokens, the rest being a vector all tokens share.

| 300 steps | Weight 0 | Weight 0.01 |
|---|---|---|
| Effective rank, start | 7.2 | 7.2 |
| Effective rank, step 100 / 200 / 299 | 1.5 / 1.8 / 1.5 | 12.4 / 18.5 / 18.3 |
| Energy that varies, step 299 | 27 % | 83 % |
| Supply k, step 299 | 0.09 | 0.52 |
| Target spread, step 299 | 0.56 | 0.85 |
| Task loss, step 299 | 0.31 | 0.61 |
| Held-out variance across positions | 0.011 | 0.116 |
| Steps per second | 3.6 | 3.3 |

Without the penalty the encoder's output falls to an effective rank of
about 1.5 within 100 steps and stays there. The "target spread" monitor
that every earlier entry reports did not show this: it never went near
zero. The task losses of the two columns are not comparable, because the
targets are different: richer targets are harder to predict.

A numerical failure on the way: the first weight-0 run aborted at step
220 because one matrix of the transmission term stopped being positive
definite in f32, exactly when the encoder was that close to one
direction. That matrix is now formed in f64 on the CPU.

**3,000 steps at weight 0.01** (the paper's default, chosen before the
run and not changed after it; seed 1; `nsclc-3000-sadl`). 912 s, against
815 to 885 s for the baseline runs.

| | start | step 1000 | step 2000 | step 2999 |
|---|---|---|---|---|
| Task loss | 0.92 | 0.53 | 0.37 | 0.45 |
| Target spread | 0.58 | 0.94 | 0.92 | 0.91 |
| Demand q | 0.52 | 0.74 | 0.77 | 0.78 |
| Supply k | 0.19 | 0.48 | 0.61 | 0.56 |
| Energy that varies | 23 % | 87 % | 96 % | 91 % |
| Effective rank | 7.2 | 18.9 | 40.0 | 30.8 |

The effective rank rises to about 30 by step 1,200 and then moves between
28 and 40 without settling. Supply never reaches demand, so the penalty
is active to the end; the binding term is always the excitation, the
transmission stays above 0.9.

**The same evaluation as the baseline encoder**, same 16 held-out
patients, same protocol, no V-JEPA 2 this time. Random init is the same
in both columns by construction.

| | Random init | Baseline, trained | SADL 0.01, trained |
|---|---|---|---|
| Held-out variance across positions | 0.004 | 0.046 | 0.110 |
| Alignment: median error, relative height | 20.0 % | 17.9 % | 10.0 % |
| Alignment: median error below lung top | 81 mm | 72 mm | 42 mm |
| Alignment: rank correlation | +0.23 | +0.30 | +0.67 |
| Clips, all: AUROC | 0.68 [0.58, 0.78] | 0.67 [0.54, 0.79] | 0.80 [0.74, 0.86] |
| Clips over the lungs: AUROC | 0.57 [0.43, 0.71] | 0.57 [0.40, 0.72] | 0.72 [0.61, 0.81] |
| Tokens: AUROC | 0.87 [0.82, 0.90] | 0.89 [0.83, 0.92] | 0.89 [0.84, 0.92] |
| Tokens, same slab only | 0.90 [0.81, 0.93] | 0.92 [0.82, 0.95] | 0.91 [0.83, 0.95] |
| Clips from the best 8 token scores | 0.54 [0.42, 0.63] | 0.49 [0.35, 0.63] | 0.65 [0.52, 0.76] |

Differences on the same resamples of patients, SADL encoder:

- Clips, trained minus random init: +0.12 [+0.04, +0.20]. For the
  baseline encoder this was -0.01 [-0.18, +0.16].
- Clips over the lungs, trained minus random init: +0.15 [+0.02, +0.28].
- Clips, trained minus height: +0.03 [-0.05, +0.12].
- Tokens, trained minus random init: +0.01 [-0.01, +0.04].

What this says:

- For the first time a trained MiniJepa3D is separable from its random
  initialisation on a tumour probe: the clip-level difference has an
  interval that excludes zero, on all clips and on clips over the lungs.
- Cross-patient alignment roughly halves its error (42 mm against 72 mm)
  and the rank correlation more than doubles.
- It still does not beat height on clips by a margin the 16 patients can
  resolve: 0.80 against 0.77, interval of the difference across zero.
- The token probe did not move. Whatever SADL added, it is not visible in
  a linear read-out of single tokens for this label.

What limits it:

- One seed, one weight, one run. The paper's claim is about collapse
  rates over ten seeds; nothing here speaks to that.
- The weight was not tuned, and must not be tuned on these 16 patients.
- The comparison is with a baseline whose encoder had collapsed to about
  one direction. That SADL beats it says the baseline was broken as much
  as that SADL is good; a baseline repaired by other means (a variance
  term, a different target normalisation, a longer warm-up) is the fair
  comparison and has not been run.
- Effective rank here is measured over tokens of a batch, which are not
  independent samples, and it had not settled by the end of the run.

## 2026-12-22 · The fair comparison: a baseline repaired with a variance term

The SADL entry ended on an open point: it beat a baseline whose encoder
had collapsed, which says little about SADL against a simpler repair.
This is that repair. `train --var-weight V` adds the variance term of
VICReg (Bardes et al., 2022) to the context encoder's tokens: each of the
192 dimensions should have a standard deviation of at least 1 over the
tokens of a batch, `mean(max(0, 1 - sqrt(Var + 1e-4)))`. No covariance
term. Weight 1.0, the ratio VICReg uses between its prediction and
variance terms, chosen before the run and not changed after it. Same 80 /
16 patients, 3,000 steps, seed 1 (`nsclc-3000-var`); 837 s, the same
speed as the baseline.

| | start | step 1000 | step 2000 | step 2999 |
|---|---|---|---|---|
| Task loss | 0.92 | 0.23 | 0.19 | 0.25 |
| Variance term | 0.54 | 0.00005 | 0.00006 | 0.00000 |
| Target spread | 0.58 | 1.07 | 1.07 | 1.06 |
| Energy that varies | 23 % | 99 % | 99 % | 97 % |
| Effective rank | 7.2 | 6.1 | 7.6 | 6.8 |

The variance term is satisfied within the first thousand steps and
removes the shared vector: almost all of the encoder's energy now varies
between tokens. It does not raise the rank. The effective rank stays
between 5.6 and 7.9 for the whole run, where SADL reached about 30 and
the unrepaired baseline fell to 1.5. By SADL's own measure the supply is
0.22, well under the demand of 0.50.

The three encoders, same evaluation, same 16 held-out patients:

| | Baseline | Variance term | SADL 0.01 |
|---|---|---|---|
| Effective rank at the end | about 1.5 (300-step run) | 6.8 | 30.8 |
| Held-out variance across positions | 0.046 | 0.036 | 0.110 |
| Alignment: median error below lung top | 72 mm | 45 mm | 42 mm |
| Alignment: rank correlation | +0.30 | +0.53 | +0.67 |
| Clips, all: AUROC | 0.67 [0.54, 0.79] | 0.77 [0.69, 0.84] | 0.80 [0.74, 0.86] |
| Clips over the lungs: AUROC | 0.57 [0.40, 0.72] | 0.68 [0.55, 0.79] | 0.72 [0.61, 0.81] |
| Tokens: AUROC | 0.89 [0.83, 0.92] | 0.90 [0.85, 0.92] | 0.89 [0.84, 0.92] |
| Tokens, same slab only | 0.92 [0.82, 0.95] | 0.93 [0.85, 0.96] | 0.91 [0.83, 0.95] |
| Clips from the best 8 token scores | 0.49 [0.35, 0.63] | 0.56 [0.41, 0.70] | 0.65 [0.52, 0.76] |
| Clips, trained minus random init | -0.01 [-0.18, +0.16] | +0.09 [+0.01, +0.17] | +0.12 [+0.04, +0.20] |
| Clips, trained minus height | -0.10 [-0.18, -0.03] | +0.00 [-0.08, +0.10] | +0.03 [-0.05, +0.12] |
| Tokens, trained minus random init | +0.01 [-0.02, +0.04] | +0.02 [+0.01, +0.04] | +0.01 [-0.01, +0.04] |

(The baseline's effective rank was only measured in the 300-step run;
its 3,000-step run predates the measurement.)

What this says:

- Most of what the SADL entry reported was the repair of the collapse,
  not SADL in particular. One hinge on the variance, with no matrices and
  no extra cost, recovers most of it: alignment error 45 mm against
  SADL's 42 mm, clip probe 0.77 against 0.80, and it too is separable
  from random initialisation on clips.
- SADL is ahead of the variance term on every clip and alignment number,
  clearly so only on the rank correlation of the alignment (+0.67 against
  +0.53). The probe intervals of the two overlap almost entirely. The two
  were not compared on the same resamples, so there is no interval for
  their difference.
- On tokens the variance term is the only one of the three whose gain
  over random initialisation has an interval that excludes zero, by a
  small margin.
- A sixfold difference in effective rank (6.8 against 30.8) shows up as a
  small difference in these evaluations. Either the extra directions SADL
  opens are not what these probes read, or 16 patients cannot show it.
- Neither repaired encoder beats height on clips.

What limits it: one seed and one untuned weight for each method; the
paper's claims about SADL concern collapse rates over many seeds and a
setup with a demand regulariser, neither of which is tested here; and
the comparison between the two repairs rests on overlapping intervals
from 16 patients.

## 2026-12-22 · The whole collection: 336 patients to train, 80 held out, one window against three

Commit `df5d855` for the code. Two changes at once, planned before any
of these runs: the full NSCLC-Radiomics collection instead of its first
100 patients, and `train --windows soft+lung+bone`, which gives the
encoder one input channel per HU window.

The plan, fixed in advance: all usable patients in name order, the last
80 held out; four encoders (variance term at weight 1.0 or SADL at weight
0.01, each with the soft-tissue window alone or with three windows);
3,000 steps, batch 16, seed 1; then `align` and `probe` unchanged. No
weight, step count or model size was changed after seeing results.

The data: 422 CT series (27 GB) and 422 segmentations (8 GB). 416
patients have a regular stack; six do not (LUNG1-014, -021, -085, -095,
-194, -246). 336 train (LUNG1-001 to -342), 80 are held out (LUNG1-343
to -422). One more, LUNG1-128, has no GTV-1 segment (its only
segmentation in the index is an nnU-Net result of four organs) and is
left out of the probe. 35,296 distinct tubelet start positions, so 3,000
steps of 16 are about 1.4 passes, against about 6 over 80 patients
before. The step count was kept so compute stays comparable with the
entries above.

**Training**, last logged step:

| | A: variance, 1 window | B: SADL, 1 window | C: variance, 3 windows | D: SADL, 3 windows |
|---|---|---|---|---|
| Task loss | 0.25 | 0.45 | 0.16 | 0.42 |
| Energy that varies | 97 % | 92 % | 97 % | 92 % |
| Effective rank | 7.6 | 27.9 | 3.8 | 26.8 |
| Held-out variance across positions | 0.026 | 0.086 | 0.0035 | 0.077 |
| Seconds for 3,000 steps | 886 | 945 | 919 | 948 |

**Evaluation on the 80 held-out patients.** Random init differs between
one and three windows, so each pair of columns has its own.

| One window | Random init | A: variance | B: SADL |
|---|---|---|---|
| Alignment: median error below lung top | 75 mm | 42 mm | 36 mm |
| Alignment: rank correlation | +0.28 | +0.68 | +0.78 |
| Clips, all: AUROC | 0.75 [0.71, 0.79] | 0.80 [0.76, 0.84] | 0.81 [0.76, 0.85] |
| Clips over the lungs | 0.65 [0.60, 0.70] | 0.70 [0.65, 0.75] | 0.70 [0.65, 0.76] |
| Tokens | 0.87 [0.84, 0.88] | 0.88 [0.85, 0.90] | 0.89 [0.86, 0.91] |
| Tokens, same slab only | 0.90 [0.87, 0.93] | 0.90 [0.87, 0.93] | 0.91 [0.87, 0.94] |
| Clips from the best 8 token scores | 0.40 [0.35, 0.46] | 0.48 [0.43, 0.54] | 0.58 [0.52, 0.63] |
| Clips, trained minus random init | | +0.05 [+0.03, +0.08] | +0.06 [+0.04, +0.08] |
| Clips, trained minus height | | -0.03 [-0.06, +0.00] | -0.02 [-0.06, +0.01] |
| Tokens, trained minus random init | | +0.01 [+0.00, +0.02] | +0.02 [+0.01, +0.03] |
| Tokens, trained minus position | | +0.00 [-0.02, +0.02] | +0.01 [-0.01, +0.04] |

| Three windows | Random init | C: variance | D: SADL |
|---|---|---|---|
| Alignment: median error below lung top | 87 mm | 87 mm | 39 mm |
| Alignment: rank correlation | +0.22 | +0.24 | +0.65 |
| Clips, all: AUROC | 0.77 [0.73, 0.81] | 0.78 [0.75, 0.82] | 0.80 [0.76, 0.84] |
| Clips over the lungs | 0.68 [0.64, 0.72] | 0.69 [0.64, 0.74] | 0.69 [0.63, 0.75] |
| Tokens | 0.88 [0.85, 0.90] | 0.87 [0.84, 0.89] | 0.91 [0.89, 0.93] |
| Tokens, same slab only | 0.91 [0.88, 0.94] | 0.90 [0.87, 0.93] | 0.92 [0.89, 0.95] |
| Clips from the best 8 token scores | 0.46 [0.40, 0.51] | 0.45 [0.39, 0.50] | 0.62 [0.57, 0.67] |
| Clips, trained minus random init | | +0.01 [-0.01, +0.04] | +0.03 [+0.00, +0.06] |
| Clips, trained minus height | | -0.04 [-0.08, -0.01] | -0.03 [-0.06, +0.00] |
| Tokens, trained minus random init | | -0.01 [-0.01, -0.00] | +0.03 [+0.02, +0.04] |
| Tokens, trained minus position | | -0.01 [-0.03, +0.02] | +0.03 [+0.01, +0.06] |

**References on the same 80 patients** (from the probe run of encoder A):

| | Clips, all | Clips over the lungs | Tokens | Tokens, same slab |
|---|---|---|---|---|
| Height (clips) or position (tokens) | 0.83 [0.79, 0.86] | 0.72 [0.67, 0.78] | 0.88 [0.85, 0.90] | 0.85 [0.82, 0.88] |
| Position, mean and spread of HU | | | 0.88 [0.86, 0.91] | 0.89 [0.85, 0.92] |
| V-JEPA 2 ViT-L, frozen | 0.85 [0.82, 0.88] | 0.77 [0.72, 0.81] | 0.96 [0.95, 0.97] | 0.96 [0.94, 0.98] |

V-JEPA 2 minus height on clips: +0.02 [-0.00, +0.05]; over the lungs
+0.05 [+0.00, +0.09]. V-JEPA 2 minus position on tokens: +0.09
[+0.07, +0.11]. Clips scored from its best 8 token scores: 0.80
[0.76, 0.85], above its own mean pooling over the lungs (0.77).

What this says:

- **The intervals are what was hoped for.** About 0.08 wide for clips and
  0.05 for tokens, against 0.2 and 0.1 with 16 patients. Differences of
  three points are now visible.
- **Frozen V-JEPA 2 is the best encoder here by a wide margin**, on every
  measure: 0.96 on tokens against 0.87 to 0.91 for MiniJepa3D, and the
  only one whose clip score is not below height. A general video model,
  never trained on CT, with unverified port and soft-tissue window only.
  It is 300 M parameters against 3 M and reads 256 x 256, so this is not
  a like-for-like comparison, but it is the number to beat.
- **Both repairs work with one window and are close.** SADL is ahead on
  alignment (36 mm against 42 mm; rank correlation +0.78 against +0.68)
  and level on the probes.
- **With three windows the variance term fails and SADL does not.**
  Encoder C satisfies the variance term (97 % of energy varies) at an
  effective rank of 3.8, has the lowest task loss of any run, and is no
  better than its random initialisation: alignment 87 mm for both, token
  probe slightly below. This is the weakness noted when the variance term
  was introduced: every dimension can vary while they all vary together.
  Encoder D, same input, keeps its rank at 27 and works.
- **Three windows help SADL on tokens and nowhere else.** D has the best
  MiniJepa3D token score (0.91) and is the first whose gain over position
  excludes zero (+0.03 [+0.01, +0.06]). On clips and alignment it is
  level with or slightly behind B.
- **No MiniJepa3D beats height on clips.** With 80 patients this is now a
  finding, not a lack of power: A, C and D are below height with
  intervals that exclude or touch zero.
- **More data did not move the single-window encoders much.** Alignment
  42 mm for the variance term on 80 patients and on 336; SADL 42 mm then,
  36 mm now. The runs are the same length, so each patient was seen far
  less often.

Readings that are hypotheses, not findings:

- Why C collapses. A plausible story is that lung and bone windows give
  each patch a strong coarse density signature that makes the masked
  block easy to predict without anatomy. I have not looked at what the
  few directions of C encode. That its effective rank (3.8) is near the
  number of channels may be coincidence; the unrepaired one-window
  baseline sat at 1.5.
- Why three windows help tokens only. It fits the idea that telling
  tumour from surrounding lung needs the lung window, while position
  along the body is already in the soft-tissue window.

What limits it:

- One seed per cell. The four-way table has no repeat.
- The three channels share one input mean and standard deviation. Lung
  and bone windows have very different value distributions, so this may
  be part of C's failure and of D's lack of gain on clips. It should be
  per channel before concluding anything about three windows.
- Step count was held at 3,000. With four times the data the encoders are
  probably under-trained relative to the earlier entries.
- Best-token pooling of linear token scores stays worse than mean pooling
  for every MiniJepa3D, and better for V-JEPA 2.
- The V-JEPA 2 port is still unverified against the reference.

## 2026-12-22 · Loose ends of the four-way table: per-channel statistics, V-JEPA 2 alignment, the port checked

Commit `14ff847`. Three things the previous entry left open.

**The V-JEPA 2 port is now checked against the reference.** The
reference implementation (`transformers` 5.27.1, PyTorch 2.16.0, CPU,
float32) was run once, outside this repository, on a synthetic clip of
16 x 256 x 256 given by a formula. Against it the Rust port on Metal has
a relative error of 1.7e-5 over all 2,048 x 1,024 output values; the
largest single difference is 3e-3 (the values have a standard deviation
of 3), and the smallest cosine between matching tokens is 0.99999997.
A sample of the reference values is in `fixtures/`, and
`cargo test --release -- --ignored reference` compares the port with
them. This removes the caveat carried since the first entry, for clips
of 16 frames; the predictor is not ported or checked.

**Run E: D again with one mean and standard deviation per channel.**
Same settings as D (SADL 0.01, soft + lung + bone, 3,000 steps, batch
16, seed 1). The statistics: soft 0.09 / 0.21, lung 0.40 / 0.28, bone
0.06 / 0.12; D used 0.18 / 0.26 for all three. End of training: loss
0.42, effective rank 24.3, 90 % of energy varies.

| 80 held-out patients | B: SADL, 1 window | D: SADL, 3 windows, shared statistics | E: SADL, 3 windows, per channel |
|---|---|---|---|
| Alignment: median error below lung top | 36 mm | 39 mm | 36 mm |
| Alignment: rank correlation | +0.78 | +0.65 | +0.82 |
| Clips, all: AUROC | 0.81 [0.76, 0.85] | 0.80 [0.76, 0.84] | 0.82 [0.78, 0.86] |
| Clips, trained minus height | -0.02 [-0.06, +0.01] | -0.03 [-0.06, +0.00] | -0.01 [-0.04, +0.02] |
| Clips over the lungs | 0.70 [0.65, 0.76] | 0.69 [0.63, 0.75] | 0.72 [0.67, 0.77] |
| Tokens | 0.89 [0.86, 0.91] | 0.91 [0.89, 0.93] | 0.91 [0.89, 0.93] |
| Tokens, same slab only | 0.91 [0.87, 0.94] | 0.92 [0.89, 0.95] | 0.93 [0.89, 0.95] |
| Tokens, trained minus position | +0.01 [-0.01, +0.04] | +0.03 [+0.01, +0.06] | +0.04 [+0.01, +0.06] |
| Clips from the best 8 token scores | 0.58 [0.52, 0.63] | 0.62 [0.57, 0.67] | 0.60 [0.55, 0.64] |

Random init with per-channel statistics, for reference: alignment 81 mm,
clips 0.78, tokens 0.88.

**V-JEPA 2 in the alignment check** (soft-tissue window, mean of its
tokens per clip): median error 33 mm below the lung top, rank
correlation +0.83. MiniJepa3D E: 36 mm and +0.82.

What this says:

- Per-channel statistics repair what three windows lost on alignment
  (rank correlation +0.65 to +0.82) and keep the gain on tokens. E is
  the best MiniJepa3D on every row but the last, and the first that is
  level with height on clips instead of below it.
- On alignment a 3 M parameter encoder trained on 336 patients is close
  to frozen V-JEPA 2 (36 mm against 33 mm). On the tumour probes it is
  not: tokens 0.91 against 0.96, clips 0.82 against 0.85.
- E against D and B is one seed each, and the intervals overlap widely;
  only the alignment change is large.

The variance-term run with three windows (C) was not repeated with
per-channel statistics, so whether its collapse was partly due to the
shared statistics is not known.

## 2026-12-22 · Frozen V-JEPA 2 with three HU windows as its colour channels

Commit `ccae3ed` for the code (`--vjepa-windows soft+lung+bone`). No
training: the same frozen encoder, given soft-tissue, lung and bone
windows as red, green and blue instead of one window copied three times.
One run, declared before looking, as a first step towards adapting
V-JEPA 2 to CT.

| 80 held-out patients | Soft-tissue window copied | Soft, lung, bone as colours |
|---|---|---|
| Alignment: median error below lung top | 33 mm | 30 mm |
| Alignment: within 30 mm | 47.1 % | 50.2 % |
| Alignment: rank correlation | +0.83 | +0.88 |
| Clips, all: AUROC | 0.85 [0.82, 0.88] | 0.87 [0.83, 0.89] |
| Clips, minus height | +0.02 [-0.00, +0.05] | +0.04 [+0.01, +0.06] |
| Clips over the lungs | 0.77 [0.72, 0.81] | 0.79 [0.74, 0.83] |
| Clips over the lungs, minus height | +0.05 [+0.00, +0.09] | +0.06 [+0.02, +0.11] |
| Tokens | 0.96 [0.95, 0.97] | 0.96 [0.94, 0.98] |
| Tokens, same slab only | 0.96 [0.94, 0.98] | 0.96 [0.93, 0.98] |
| Tokens, minus position | +0.09 [+0.07, +0.11] | +0.09 [+0.06, +0.11] |
| Clips from the best 8 token scores | 0.80 [0.76, 0.85] | 0.80 [0.76, 0.84] |

- Three windows help where the whole slab matters: alignment is the best
  of any encoder so far, and the clip probe is now clearly above height.
  The gains on the probe are one to two points, inside the intervals;
  no paired difference between the two inputs was computed.
- On tokens there is no change. This is the opposite of MiniJepa3D,
  where three windows helped tokens first.
- The colour order was fixed in advance and not varied.

## 2026-12-22 · `adapt`: V-JEPA 2 with adapters, built and smoke-tested

No result on held-out patients yet; this entry records what was built
and what the runs that follow were set to before they started.

- The V-JEPA 2 predictor is ported and checked against the reference
  like the encoder: relative error 3e-6 on 256 predicted tokens.
- `adapt` trains LoRA adapters on V-JEPA 2 with its own task: a
  6 x 12 x 12 block of the 8 x 16 x 16 tokens is hidden (42 %, the share
  MiniJepa3D hides), the pretrained predictor predicts the target
  encoder's normalised tokens there, mean absolute error. The target is
  the pretrained encoder plus a moving average of the adapters.
- Smoke test on 12 patients, 8 steps of 2 clips: 5.4 s per clip, 14.7 GB
  peak. On CT the pretrained model starts at a loss of 0.57 and a cosine
  of 0.57 between predictions and targets. The context tokens of one
  clip have an effective rank of about 27 of 1,024 before any training.

Set before the runs: 336 training patients as before, three HU windows
as colours (the better frozen input above), rank 8, last 8 encoder
blocks, 600 steps of 4 clips, learning rate 1e-4, momentum 0.99, seed 1.
Two runs: with SADL at 0.01 (the weight used for MiniJepa3D, not
re-tuned) and without. 2,400 clips are about 7 % of one pass over the
start positions: this is a light adaptation, chosen by what one machine
does in under four hours per run. The comparison is frozen V-JEPA 2 with
the same three windows: alignment 30 mm, clips 0.87, tokens 0.96.

## 2026-12-22 · V-JEPA 2.1 encoder ported and checked; frozen runs set up

No result on held-out patients yet.

V-JEPA 2.1 (Meta, arXiv:2603.14482) trains with a loss on the visible
tokens as well as the hidden ones and supervises several depths, with the
stated aim of cleaner per-token features. Both tests here read per-token
or per-slab features, so it is the natural next frozen encoder.

- The ViT-L encoder is the V-JEPA 2 one with three differences, all now
  in `src/model.rs` and chosen by the names in the checkpoint: an
  embedding added to every patch of a video, the last of four norms in
  place of the final norm, and a rotary table that repeats each frequency
  per pair and stretches rows and columns onto a 16 x 16 grid.
- Checked against Meta's own model code and checkpoint
  (`vjepa2_1_vitl_dist_vitG_384.pt`, `ema_encoder`) on the synthetic clip:
  relative error 4e-6 at 16 x 256 x 256 and 3e-6 at 8 x 384 x 384 over all
  values, smallest cosine between matching tokens 0.999999999. The Rust
  port reads a safetensors conversion of the same weights from Hugging
  Face, so the conversion is checked with it.
- Things to keep in mind when reading the numbers that follow. This ViT-L
  is distilled from ViT-G, not trained on its own. It was trained at 384
  pixels; here it runs at 256, as V-JEPA 2 does, so that tokens cover the
  same tissue and the cost is the same. Its predictor predicts the
  teacher's 1,664-wide tokens, so `adapt` as built for V-JEPA 2 (the
  model's own target encoder) does not carry over unchanged.

Set before the runs: frozen, the same 80 held-out patients, the same
alignment check and probe, once with the soft-tissue window copied to
three channels and once with the three HU windows as colours. The
comparison is frozen V-JEPA 2: 33 mm, clips 0.85, tokens 0.96 with one
window; 30 mm, clips 0.87, tokens 0.96 with three.

## 2026-12-22 · `train --context-weight`: the loss on visible tokens, built

No result yet; this records what was built and what the run is set to.

V-JEPA 2.1 adds a loss on the tokens the predictor was given: its own
estimate of the target at those positions, mean absolute error, each
token weighted by one over the square root of its distance to the nearest
hidden token. `train --context-weight L` adds that to MiniJepa3D, read
from Meta's training code (`app/vjepa_2_1`): a second linear head on the
predictor, the same normalised targets, the weight ramped in over the
warm-up steps. The other half of V-JEPA 2.1, supervising several depths
of the encoder, is not built. With the weight at 0 nothing changes: the
first steps of run B are reproduced to the printed digits.

With one 6 x 6 x 6 block hidden in 8 x 8 x 8 tokens, every visible token
is within 3.5 tokens of the block, so the weights only range from 1 to
0.53: here the weighting matters much less than in the original.

Set before the run (F): run E again (SADL 0.01, three HU windows, one
mean and standard deviation per channel, 3,000 steps, seed 1, 336
training patients) with `--context-weight 0.5`, the value in Meta's
configuration, not tuned. The head changes the random initialisation, so
F and E differ in more than the loss; one seed each. The comparison is E:
36 mm, clips 0.82, tokens 0.91, tokens above position +0.04.

## 2026-12-23 · V-JEPA 2 with adapters: no measurable change

Both runs as set above, 80 held-out patients, three HU windows.

| | alignment | within 30 mm | rank corr. | clips | lung clips | tokens |
|---|---|---|---|---|---|---|
| frozen | 30 mm | 50.2 % | +0.88 | 0.865 [0.83, 0.89] | 0.785 | 0.961 [0.94, 0.98] |
| adapters, SADL 0.01 | 30 mm | 51.5 % | +0.88 | 0.868 [0.84, 0.90] | 0.787 | 0.964 [0.95, 0.98] |
| adapters, no SADL | 30 mm | 50.1 % | +0.87 | 0.867 [0.84, 0.89] | 0.786 | 0.964 [0.95, 0.98] |

- Nothing moved. Every difference from the frozen encoder is a few
  thousandths, far inside the intervals; no paired difference was
  computed, and none of these is evidence of a gain.
- The task itself did get easier for the model: the loss on training
  clips fell from 0.555 to 0.496 without SADL (cosine between predictions
  and targets 0.62 to 0.73) and to 0.535 with it (0.67). Predicting CT
  better did not make the frozen features more useful to these two tests.
- SADL did what it is built for and no more: the effective rank of one
  clip's context tokens went from 27.6 to 34.7 with it and stayed at 27.8
  without. V-JEPA 2 was not collapsed to begin with.
- What this does and does not say: 2,400 clips with rank-8 adapters on
  the last eight blocks is a light adaptation, about 7 % of one pass. It
  does not show that adapting V-JEPA 2 to CT cannot help; it shows that
  this much does not.

## 2026-12-23 · Frozen V-JEPA 2.1: a little ahead on tokens, not on slabs

Both runs as set above: frozen, 80 held-out patients, 16 x 256 x 256
clips. V-JEPA 2 columns are the earlier runs, repeated for comparison.

| 80 held-out patients | V-JEPA 2, one window | V-JEPA 2, three | V-JEPA 2.1, one window | V-JEPA 2.1, three |
|---|---|---|---|---|
| Alignment: median error below lung top | 33 mm | 30 mm | 30 mm | 30 mm |
| Alignment: within 30 mm | 47.1 % | 50.2 % | 52.1 % | 50.2 % |
| Alignment: rank correlation | +0.83 | +0.88 | +0.85 | +0.82 |
| Clips, all: AUROC | 0.852 [0.82, 0.88] | 0.865 [0.83, 0.89] | 0.844 [0.81, 0.88] | 0.851 [0.82, 0.88] |
| Clips, minus height | +0.02 [-0.00, +0.05] | +0.04 [+0.01, +0.06] | +0.02 [-0.01, +0.04] | +0.02 [-0.00, +0.05] |
| Clips over the lungs | 0.772 [0.72, 0.81] | 0.785 [0.74, 0.83] | 0.766 [0.72, 0.81] | 0.769 [0.72, 0.81] |
| Clips over the lungs, minus height | +0.05 [+0.00, +0.09] | +0.06 [+0.02, +0.11] | +0.04 [+0.00, +0.08] | +0.05 [+0.00, +0.09] |
| Tokens | 0.963 [0.95, 0.97] | 0.961 [0.94, 0.98] | 0.974 [0.96, 0.98] | 0.975 [0.96, 0.99] |
| Tokens, same slab only | 0.964 [0.94, 0.98] | 0.962 [0.93, 0.98] | 0.978 [0.96, 0.99] | 0.978 [0.96, 0.99] |
| Tokens, minus position | +0.09 [+0.07, +0.11] | +0.09 [+0.06, +0.11] | +0.10 [+0.08, +0.12] | +0.10 [+0.08, +0.12] |
| Clips from the best 8 token scores | 0.80 [0.76, 0.85] | 0.80 [0.76, 0.84] | 0.82 [0.78, 0.87] | 0.82 [0.78, 0.86] |

- On single tokens V-JEPA 2.1 is about one point ahead with either
  input (0.974 and 0.975 against 0.963 and 0.961), and two points ahead
  when a slab is scored from its best tokens. That is the direction its
  training was meant to push. The intervals overlap and no paired
  difference between the two encoders was computed, so this is a
  consistent small lead, not an established one.
- On whole slabs it is level or slightly behind: the clip probe is one
  to two points lower, and with one window it no longer clears height.
- Three windows as colours, which helped V-JEPA 2 on alignment and
  slabs, do not help V-JEPA 2.1: the rank correlation falls from +0.85
  to +0.82 and the probes do not move. The median alignment error is
  30 mm in three of the four columns because the errors come in
  multiples of the 3 mm slice spacing; the share within 30 mm and the rank
  correlation are the finer measures.
- Limits, as noted before the runs: this ViT-L is distilled from ViT-G
  and was trained at 384 pixels but run here at 256. Whether its lead on
  tokens grows at its own resolution was not tested.

## 2026-12-23 · Run F: the loss on visible tokens changes nothing for MiniJepa3D

Run F as set above: run E with `--context-weight 0.5`. 3,000 steps in
15 minutes, 80 held-out patients.

| 80 held-out patients | E: SADL, three windows | F: E with the context loss |
|---|---|---|
| Alignment: median error below lung top | 36 mm | 36 mm |
| Alignment: within 30 mm | 46.3 % | 45.8 % |
| Alignment: rank correlation | +0.82 | +0.76 |
| Clips, all: AUROC | 0.821 [0.78, 0.86] | 0.818 [0.78, 0.85] |
| Clips, minus height | -0.01 [-0.04, +0.02] | -0.01 [-0.04, +0.02] |
| Clips over the lungs | 0.720 [0.67, 0.77] | 0.719 [0.67, 0.77] |
| Tokens | 0.913 [0.89, 0.93] | 0.911 [0.88, 0.93] |
| Tokens, same slab only | 0.928 [0.89, 0.95] | 0.922 [0.88, 0.95] |
| Tokens, minus position | +0.04 [+0.01, +0.06] | +0.04 [+0.01, +0.06] |
| Clips from the best 8 token scores | 0.60 [0.55, 0.64] | 0.65 [0.59, 0.69] |
| Effective rank of the encoder at the last step | 24.3 | 35.3 |

- The probes do not move: every difference is a few thousandths.
- Alignment is the same at the median and worse in rank correlation
  (+0.82 to +0.76). Embeddings 24 mm apart are less alike than in E
  (cosine 0.58 against 0.69), so the encoder varies faster along the
  body; that fits a loss that asks each visible token to stand for its
  own place, and it does not help matching slabs between patients.
- Two things did change, neither of them a result on its own: the
  encoder's effective rank at the end of training is higher (35 against
  24), and slabs scored from their best 8 token scores go from 0.60 to
  0.65, with overlapping intervals and still below position alone
  (0.73).
- The training losses (0.445 for F, 0.422 for E) are not comparable: F's
  includes the context term.
- Limits as written before the run: one seed each, a different
  initialisation, weights that only range from 1 to 0.53 on this small
  grid, and no deep supervision. This says the context loss with Meta's
  weight does not help this model in this setup, not more.

## 2026-12-23 · CT-FM ported and checked; frozen runs set up

No result on held-out patients yet.

Every large encoder so far was trained on video. CT-FM (Pai et al.,
arXiv:2501.09001, Apache-2.0) is the missing column: the encoder of a
SegResNet, a 3-D residual CNN of 78 M parameters, pretrained with a
contrastive task on 148,000 CT scans from the Imaging Data Commons.

- `src/ctfm.rs` is a port of MONAI's `SegResEncoder`: five levels at
  strides 1 to 16 with 32 to 512 channels, batch norms folded into one
  scale and shift per channel. Checked against MONAI 1.6.2 with the
  published weights on a synthetic volume: all five levels agree, largest
  relative difference at the listed places 6e-5
  ([fixture](fixtures/ct-fm.reference.txt)).
- NSCLC-Radiomics is hosted on the Imaging Data Commons, so these 422
  patients may have been among CT-FM's pretraining scans. Its pretraining
  used no labels, but "held out" means less for this column than for the
  others, and nothing here can check it.

Set before the runs, and before any number of CT-FM on held-out patients
was seen, except a smoke test on three of them (LUNG1-420 to 422: 24 mm,
rank correlation +0.94 on 172 matches), after which nothing was changed:

- Input as its model card says: HU from -1024 to 2048 mapped to 0..1,
  one channel, the full 512 x 512 slices at their own spacing, slices
  ordered from the feet up. No resampling to another spacing.
- The same 16-slice clips as every other encoder, so CT-FM sees 48 mm at
  a time like the others, although it could take a whole scan.
- Matching clips between patients uses the mean of the deepest level
  (512 values), the embedding its authors describe.
- For the probes each brick (2 slices x 64 x 64 pixels, the MiniJepa3D
  token) gets the mean over the brick of the levels at strides 4, 8 and
  16, joined: 896 values. The deepest level has one layer per clip along
  the slices, so the eight layers of bricks share it. A clip is the mean
  of its bricks, as for the other encoders.
- The comparison is frozen V-JEPA 2 with three windows (30 mm, +0.88,
  clips 0.87, tokens 0.96) and frozen V-JEPA 2.1 (30 mm, +0.85, clips
  0.84, tokens 0.97).

## 2026-12-23 · A harder question for the probe: the tumour's volume from brick scores

No result yet; this records what was built and what the runs are set to.

The token probe's AUROC is 0.96 to 0.97 for the large encoders, and 99 %
of held-out tokens are negative, so AUROC has little room left to tell
encoders apart. `probe` now also reports, from the same token probe and
the same scores, how well the tumour's volume is recovered:

- Bricks are the tokens as before (2 slices x 64 x 64 pixels, about
  6 x 60 x 60 mm), in clips that overlap the lungs. A brick scored in two
  overlapping clips counts once, with the mean of its scores.
- A brick is called tumour above a threshold on its score. The threshold
  is the one that gives the best Dice on the training patients' sampled
  bricks (each standing for as many bricks as it was drawn from); nothing
  is chosen on held-out patients.
- Dice counts voxels: a called brick counts whole. It is computed per
  held-out patient and averaged, with intervals from resampling patients.
  Bricks the outline only grazes are part of it.
- Average precision per patient, over bricks that are at least 5 % full
  or untouched, as a measure that needs no threshold.
- The ceiling: the best Dice any choice of whole bricks can reach for
  each patient. Bricks this coarse cannot trace a tumour, so the ceiling
  is the number to read every Dice against.
- With `--out`, the values per patient are written, so that encoders
  from different runs can later be compared patient by patient.

This is still a linear probe on frozen features at brick resolution, not
a segmentation network. If the ceiling turns out low, the next step is a
finer grid (V-JEPA's own 16 x 16 tokens), not a better probe.

Set before the runs: the probe as it is, three runs on the same 80
held-out patients, each with run E as the MiniJepa3D column: frozen
V-JEPA 2 with three windows, frozen V-JEPA 2.1 with three windows, frozen
CT-FM. Survival and staging from the clinical table are not started.

## 2026-12-23 · Frozen CT-FM matches anatomy better than the video models

The alignment run as set above, 80 held-out patients. The probe runs
follow.

| 80 held-out patients | V-JEPA 2, three windows | V-JEPA 2.1, one window | CT-FM |
|---|---|---|---|
| Median error below lung top | 30 mm | 30 mm | 27 mm |
| Within 30 mm | 50.2 % | 52.1 % | 56.6 % |
| Relative height: median error | 8.0 % | 7.8 % | 6.6 % |
| Relative height: within 10 % | 59.8 % | 60.4 % | 66.0 % |
| Rank correlation | +0.88 | +0.85 | +0.90 |

- CT-FM is ahead on every line: the first encoder below 30 mm, six
  points more matches within 30 mm than V-JEPA 2. No interval and no
  paired difference was computed for the alignment check, so the size of
  the lead is not established.
- It does this with a quarter of the parameters of the ViT-L models and
  one HU range instead of chosen windows.
- The caveat written before the run stands: these patients may have been
  among CT-FM's unlabelled pretraining scans.

## 2026-12-23 · Fine bricks: the probe on the large encoders' own 16 x 16 grid

No result on held-out patients yet.

The first reading of the brick Dice (MiniJepa3D only, run E): the ceiling
is 0.29 [0.25, 0.32], position alone reaches 0.03 and MiniJepa3D 0.03.
Bricks of 6 x 60 x 60 mm cannot trace these tumours whatever scores them.
So, as written above, a finer grid:

- With a large encoder, `probe` now also builds a second table of fine
  bricks: 2 slices x 32 x 32 pixels, about 6 x 30 x 30 mm, a quarter of a
  token. V-JEPA 2 and 2.1 give one token per fine brick; until now four
  were averaged into one. CT-FM is pooled onto the same grid. MiniJepa3D
  has no finer tokens and is not in this table.
- The columns are position, position with mean and spread of HU, and the
  large encoder. Everything else is as for tokens: positive at 5 % full,
  bricks in the air left out, 150 bricks per class and training patient,
  the same probe, the same Dice, ceiling and average precision.
- The token rows of the large encoders are now the mean of their four
  fine bricks computed after the encoder instead of inside it: the same
  numbers up to rounding.
- Checked on 14 training patients (ten to fit, four to score, none of
  the 80 held out): it runs, and the ceiling rises from 0.37 to 0.58 on
  those four.

Set before the runs: the three runs named above, now with the fine
table: frozen V-JEPA 2 with three windows, frozen V-JEPA 2.1 with three
windows, frozen CT-FM, each beside run E. The runs with tokens only were
stopped for these; one had finished (V-JEPA 2) and its numbers were not
read before this was written. Nothing is chosen on held-out patients.

## 2026-12-23 · Brick Dice: V-JEPA 2.1 ahead of V-JEPA 2, both far from the ceiling

Frozen V-JEPA 2 and 2.1, three windows, beside run E; 336 patients to
fit, 80 held out. CT-FM has not finished. Mean over patients, intervals
from resampling patients.

Token grid (bricks of about 6 x 60 x 60 mm, ceiling 0.29 [0.25, 0.32]):

| | Dice | Average precision |
|---|---|---|
| Position | 0.03 [0.02, 0.05] | 0.12 [0.09, 0.16] |
| Position, mean and spread of HU | 0.04 [0.02, 0.06] | 0.16 [0.11, 0.20] |
| MiniJepa3D, random init | 0.02 [0.01, 0.03] | 0.09 [0.07, 0.11] |
| MiniJepa3D, trained (run E) | 0.03 [0.02, 0.04] | 0.18 [0.13, 0.23] |
| V-JEPA 2, frozen | 0.13 [0.10, 0.16] | 0.54 [0.46, 0.61] |
| V-JEPA 2.1, frozen | 0.15 [0.12, 0.19] | 0.64 [0.55, 0.71] |

Fine grid (about 6 x 30 x 30 mm, ceiling 0.52 [0.47, 0.56]):

| | AUROC per brick | Dice | Average precision |
|---|---|---|---|
| Position | 0.87 [0.85, 0.89] | 0.03 [0.01, 0.04] | 0.05 [0.04, 0.07] |
| Position, mean and spread of HU | 0.87 [0.85, 0.88] | 0.03 [0.02, 0.04] | 0.04 [0.03, 0.05] |
| V-JEPA 2, frozen | 0.96 [0.94, 0.98] | 0.20 [0.16, 0.24] | 0.39 [0.34, 0.45] |
| V-JEPA 2.1, frozen | 0.98 [0.96, 0.99] | 0.26 [0.22, 0.30] | 0.53 [0.46, 0.60] |

- The harder question separates the encoders where the AUROC per brick
  did not: on both grids V-JEPA 2.1 is ahead of V-JEPA 2 in Dice and in
  average precision. The two were scored in separate runs and no paired
  difference was computed; the intervals overlap at their ends.
- MiniJepa3D adds nothing to position in Dice. In average precision the
  trained encoder is +0.05 [0.01, 0.10] above position, the untrained one
  below it.
- The finer grid raises the ceiling from 0.29 to 0.52 and the Dice of
  both V-JEPA models, but they reach half of that ceiling at best. A
  linear probe on frozen tokens finds the tumour's place, not its outline.
- Average precision is lower on the fine grid: 1 % of the bricks are
  positive there, a different question from the token grid's.

## 2026-12-23 · Stage and survival from one row per patient: set up

No result on held-out patients yet.

The second question after the tumour's volume: does an encoder's view of
the patient say something about stage and survival? NSCLC-Radiomics
comes with a clinical table (age, sex, T, N, M and overall stage,
histology, survival time and whether the patient died); it is fetched
from the collection's page, not committed.

- `probe --out dir` now also writes `dir/patients.tsv`: per patient the
  volume of the segment GTV-1 in ml and, per encoder, two rows on the
  token grid: *thorax*, the mean token over the body in clips that
  overlap the lungs, and *tumour*, the mean token weighted by the voxels
  of tumour inside it. The second uses the given segmentation, as
  radiomics does.
- `clinical` reads those rows and the table, no images. Four yes-or-no
  questions, written before any run:
  dead within two years against alive at two years (the two patients who
  left follow-up alive before that are left out); overall stage III
  against I and II; T3 or T4 against T1 and T2; N1 to N3 against N0.
  Values outside the scale (T 5, N 4, missing) are left out of their
  question. M is not asked: 417 of 422 are M0.
- One logistic regression per question and feature set, the penalty by
  five-fold cross-validation inside the patients fitted on. Feature sets:
  age and sex; tumour volume (log); the three together, the reference;
  each encoder's thorax row and tumour row.
- Scored twice. Out of fold: each of the 336 training patients scored by
  a fit on the other four fifths. Held out: the 80 scored by a fit on all
  336. AUROC with intervals from resampling patients, and each set minus
  the reference on the same resamples. For the survival question also
  the concordance of the same scores with the time of death (Harrell).
- Why both: 80 patients give an AUROC to about +-0.12, too wide to tell
  encoders apart. The out-of-fold score has four times the patients.
  MiniJepa3D has seen the training patients' images without labels, so
  for it only the held-out column is clean; the frozen encoders have no
  such tie, CT-FM's possible pretraining on these scans aside.
- Not a survival model: no Cox regression, the two-year answer is fitted
  and its score compared with survival time.
- Checked on 14 training patients (ten to fit, four to score, none of
  the 80 held out): it runs; the volumes are plausible (4 to 359 ml).

Set before the runs: the three frozen encoders as above (V-JEPA 2 and
2.1 with three windows, CT-FM), each beside run E, their patient rows
read together by one `clinical` run with the default seed. The CT-FM run that was
under way was restarted for this; the two V-JEPA runs are repeated for
their patient rows, their probe numbers above stand. Nothing is chosen
on held-out patients, and no question or feature set is added after
seeing them without saying so.

## 2026-12-23 · Stage and survival, first reading: no encoder beats volume, age and sex

V-JEPA 2 (frozen, three windows) and run E; 335 patients to fit, 80 held
out. V-JEPA 2.1 and CT-FM have not finished. This reads one of the three
planned files early; the fits are per feature set, so these numbers do
not change when the others are added.

A flaw in the out-of-fold score, found on the first run and fixed before
this table: scores of the five folds' fits were pooled into one AUROC,
but two fits do not share a scale. It showed on tumour volume alone, one
number, which came out below chance out of fold (0.46 for T stage) and
at 0.75 held out. The score is now taken inside each fold and averaged.
The held-out column is unchanged by this, digit for digit.

AUROC, out of fold on training patients / on the 80 held out:

| | Dead within 2 years | Stage III | T3 or T4 | Nodes involved |
|---|---|---|---|---|
| Age and sex | 0.54 / 0.46 | 0.72 / 0.63 | 0.61 / 0.54 | 0.62 / 0.59 |
| Tumour volume (log) | 0.65 / 0.57 | 0.62 / 0.56 | 0.71 / 0.75 | 0.53 / 0.45 |
| Volume, age and sex (reference) | 0.64 / 0.55 | 0.74 / 0.65 | 0.72 / 0.70 | 0.63 / 0.59 |
| MiniJepa3D, random init: thorax | 0.49 / 0.51 | 0.67 / 0.55 | 0.56 / 0.56 | 0.60 / 0.54 |
| MiniJepa3D, random init: tumour | 0.55 / 0.57 | 0.67 / 0.60 | 0.71 / 0.64 | 0.57 / 0.54 |
| MiniJepa3D, trained: thorax | 0.51 / 0.53 | 0.71 / 0.68 | 0.60 / 0.59 | 0.63 / 0.61 |
| MiniJepa3D, trained: tumour | 0.51 / 0.48 | 0.64 / 0.53 | 0.74 / 0.65 | 0.51 / 0.50 |
| V-JEPA 2: thorax | 0.53 / 0.54 | 0.72 / 0.71 | 0.53 / 0.56 | 0.68 / 0.61 |
| V-JEPA 2: tumour | 0.61 / 0.56 | 0.71 / 0.71 | 0.73 / 0.70 | 0.58 / 0.54 |

Intervals are about +-0.06 out of fold and +-0.13 held out. Concordance
with the time of death: reference 0.59 / 0.55, V-JEPA 2 tumour row
0.56 / 0.57, MiniJepa3D trained 0.51 / 0.49.

- No encoder row is above the reference on any question with an interval
  that excludes zero, in either column. The largest gains are V-JEPA 2's
  thorax row on nodes, +0.05 [-0.02, +0.13] out of fold, and its rows on
  stage held out, +0.06 [-0.11, +0.25].
- Survival: the images add nothing here. Volume alone gives 0.65 out of
  fold; V-JEPA 2's tumour row 0.61, its thorax row and both MiniJepa3D
  rows are at chance and below the reference (-0.11 to -0.13, intervals
  excluding zero).
- T stage follows the tumour: the tumour rows of V-JEPA 2 and of trained
  MiniJepa3D match volume (0.73 and 0.74 against 0.71 out of fold), the
  thorax rows do not (0.53 and 0.60). The untrained MiniJepa3D's tumour
  row reaches 0.71 too, so much of this is the tumour's size showing
  through the pooling, not something learned.
- Nodes and overall stage follow the thorax rows instead, as expected
  when the mask covers the primary tumour only; age and sex alone carry
  most of the stage answer in this cohort (0.72).
- Limits: a mean of tokens and a linear fit on 335 patients with up to
  1024 columns; and survival in this cohort is hard for every published
  method (radiomics signatures report a concordance near 0.6 to 0.65).

## 2026-12-23 · Frozen CT-FM on the probe: level with V-JEPA 2, behind V-JEPA 2.1 on the tumour

Frozen CT-FM beside run E, as set up above; 336 patients to fit, 80 held
out; features took 4 h 48 min. V-JEPA with three windows for comparison,
each from its own run.

| | V-JEPA 2 | V-JEPA 2.1 | CT-FM |
|---|---|---|---|
| Clips, all: tumour touches the clip | 0.87 | 0.85 | 0.83 [0.79, 0.87] |
| Clips over the lungs | 0.79 | 0.77 | 0.76 [0.70, 0.80] |
| Tokens: tumour fills the token | 0.96 | 0.97 | 0.96 [0.93, 0.97] |
| Tokens, same slab only | 0.96 | 0.98 | 0.96 [0.93, 0.98] |
| Tokens minus position | +0.09 | +0.10 | +0.08 [0.06, 0.11] |
| Clips from the best 8 tokens | 0.80 | 0.82 | 0.75 [0.71, 0.79] |
| Token-grid Dice (ceiling 0.29) | 0.13 | 0.15 | 0.12 [0.08, 0.16] |
| Token-grid average precision | 0.54 | 0.64 | 0.47 [0.39, 0.56] |
| Fine bricks: AUROC | 0.96 | 0.98 | 0.96 [0.95, 0.98] |
| Fine-brick Dice (ceiling 0.52) | 0.20 | 0.26 | 0.18 [0.14, 0.22] |
| Fine-brick average precision | 0.39 | 0.53 | 0.37 [0.31, 0.44] |

- The question this run was for: a 3-D CNN pretrained on 148,000 CTs
  does not beat a frozen video model on this benchmark. On every tumour
  line CT-FM is level with V-JEPA 2 or a little below, and below
  V-JEPA 2.1. No paired differences across runs were computed; against
  V-JEPA 2.1 the fine-brick Dice intervals just touch (0.22 and 0.22).
- It is ahead only on matching anatomy (27 mm against 30 mm, above).
- CT-FM as a clip feature is no better than the clip's height: +0.00
  [-0.03, +0.03].
- How CT-FM was read may cost it: its levels at strides 4, 8 and 16 are
  averaged onto the bricks, and a linear probe sees 896 columns of
  rectified activations. Its native use is a decoder on all five levels.
  This is a comparison of frozen features under one linear probe, not of
  what each model can do fine-tuned.
- The pretraining caveat points the other way and did not help it here.

Stage and survival with CT-FM's rows (AUROC out of fold / held out; the
reference is tumour volume, age and sex):

| | Dead within 2 years | Stage III | T3 or T4 | Nodes involved |
|---|---|---|---|---|
| Reference | 0.64 / 0.55 | 0.74 / 0.65 | 0.72 / 0.70 | 0.63 / 0.59 |
| CT-FM: thorax | 0.59 / 0.58 | 0.76 / 0.62 | 0.53 / 0.63 | 0.68 / 0.53 |
| CT-FM: tumour | 0.62 / 0.48 | 0.71 / 0.60 | 0.73 / 0.67 | 0.56 / 0.46 |

The same picture as for V-JEPA 2: no row above the reference with an
interval excluding zero; the tumour row matches volume on T stage, the
thorax row is the better one for nodes (+0.05 [-0.02, +0.13] out of
fold, -0.06 held out). V-JEPA 2.1's patient rows are still being
computed.

## 2026-12-23 · Stage and survival, all three encoders: still nothing above volume, age and sex

The planned reading: the patient rows of frozen V-JEPA 2, V-JEPA 2.1 and
CT-FM read together; 335 patients to fit, 80 held out. The rows of the
earlier two readings come out the same.

AUROC, out of fold on training patients / on the 80 held out:

| | Dead within 2 years | Stage III | T3 or T4 | Nodes involved |
|---|---|---|---|---|
| Volume, age and sex (reference) | 0.64 / 0.55 | 0.74 / 0.65 | 0.72 / 0.70 | 0.63 / 0.59 |
| V-JEPA 2: thorax | 0.53 / 0.54 | 0.72 / 0.71 | 0.53 / 0.56 | 0.68 / 0.61 |
| V-JEPA 2: tumour | 0.61 / 0.56 | 0.71 / 0.71 | 0.73 / 0.70 | 0.58 / 0.54 |
| V-JEPA 2.1: thorax | 0.51 / 0.66 | 0.72 / 0.68 | 0.56 / 0.60 | 0.69 / 0.64 |
| V-JEPA 2.1: tumour | 0.61 / 0.55 | 0.74 / 0.72 | 0.77 / 0.74 | 0.61 / 0.52 |
| CT-FM: thorax | 0.59 / 0.58 | 0.76 / 0.62 | 0.53 / 0.63 | 0.68 / 0.53 |
| CT-FM: tumour | 0.62 / 0.48 | 0.71 / 0.60 | 0.73 / 0.67 | 0.56 / 0.46 |

- No row of any encoder is above the reference with an interval that
  excludes zero, on any question, in either column.
- The nearest: V-JEPA 2.1's tumour row on T stage, +0.05 [-0.01, +0.11]
  out of fold and +0.04 [-0.08, +0.17] held out; and the thorax rows of
  all three on nodes, +0.05 to +0.06 out of fold with intervals from
  about -0.02 to +0.13. Three encoders agreeing on nodes is a hint, not
  a result.
- V-JEPA 2.1's thorax row on survival reads 0.66 held out and 0.51 out
  of fold. The two columns disagree, the held-out interval is [0.54,
  0.77], and it is one of 24 encoder cells: taken as chance.
- Survival: no encoder row reaches the reference out of fold; the
  tumour rows are 0.61 to 0.62 against 0.64, the thorax rows lower.

So on this cohort, with one mean row per patient and a linear fit, the
frozen encoders carry about what the tumour's volume carries and no more.
What would test them harder is named, not done: a fit on the tokens
instead of their mean, a Cox model on survival time, more patients.

## 2026-12-23 · MiniJepa3D: a convolutional stem and tissue-biased masking, built; runs G and H set up

No result on held-out patients yet.

The aim is a MiniJepa3D that beats run E on the 80 held-out patients.
Run E to beat: 36.0 mm median error below the lung top, rank correlation
+0.82; clips 0.821; tokens 0.913, brick average precision 0.18, brick
Dice 0.03 (ceiling 0.29).

Two switches for `train`, both off by default:

- `--conv-stem`: the linear patch embedding is replaced by three 3-D
  convolutions over the whole tubelet (4 x 4 in plane to 24 channels;
  3 x 3 x 3 halving every axis to 64; 3 x 3 x 3 halving in plane to 192;
  group normalisation and GELU after the first two). The token grid is
  the same 8 x 8 x 8 of 192. A token now sees about one patch to each
  side of its own. 3.42 M parameters against 3.34 M.
- A choice that was not in the request and matters: overlapping
  convolutions would show the context encoder the voxels it is meant to
  predict. So for the context encoder the hidden patches are set to zero
  in the input and again after each of the first two stages (as ConvMAE
  does); the target encoder sees everything. A test changes the hidden
  patches and checks the context encoder's output does not move.
- `--tissue-mask`: the hidden 6 x 6 x 6 block is placed in proportion to
  0.1 + the share of its voxels above -950 HU, read from the lung window
  before normalisation, averaged over the batch (the block is the same
  for the whole batch, as before). With only 27 places for a block that
  covers three quarters of each axis, the weights differ little; this
  switch may do next to nothing.
- The checkpoint says whether it has a stem, and `align`, `probe` and
  `frames` build the matching encoder. The moving average covers the
  stem's parameters.

Checked before any training: 42 tests pass (shapes and gradients with
and without the stem, patches put back in place, no leak from hidden
patches, both kinds of checkpoint read back, the moving average follows
the stem, blocks over tissue drawn 11 times as often as blocks over air
on a half-and-half volume). Run E's checkpoint gives the same probe
output as before, and 20 default training steps give the same losses,
digit for digit. On 14 training patients, 20 steps with both switches:
loss 0.93 to 0.59, no NaN, 1.6 steps/s against 2.9, 2.6 GB peak against
2.4 GB.

Set before the runs. All: 336 training patients, 80 held out, SADL 0.01,
windows soft+lung+bone with one mean and standard deviation per channel,
batch 16, seed 1, learning rate and its schedule as in run E (warm-up
over a tenth of the steps, then cosine decay to a tenth of the peak).

- Run H: run E's 3,000 steps with `--conv-stem --tissue-mask`. The two
  switches are changed together, so H cannot say which one did what.
- Run G: run E exactly, with 12,000 steps instead of 3,000.
- If H beats run E in brick average precision (above 0.175) or in
  alignment (below 36.0 mm), run H-12k follows: H with 12,000 steps.
  This rule reads the held-out patients once to decide on one more run;
  it was fixed here beforehand.
- H runs first because it is shorter; the order changes nothing else.

After each: `align` and `probe` on the 80, the full tables here. One
seed each: a difference from run E smaller than the intervals is not a
result.

## 2026-12-24 · The three frozen encoders, patient by patient: V-JEPA 2.1 is ahead

Not a new run. The per-patient Dice and average precision that `probe`
wrote for frozen V-JEPA 2, V-JEPA 2.1 (both three windows) and CT-FM
are compared on the same 80 held-out patients by a new command,
`paired`: mean difference over patients, interval from 2,000 resamples
of patients. Until now each encoder had its own interval and "the
intervals just touch" was all that could be said. What is compared
(both grids, Dice and average precision, all three pairs) was fixed
before the first run of the command; there was one run.

| | Fine-brick Dice | Fine-brick AP | Token-grid Dice | Token-grid AP |
|---|---|---|---|---|
| V-JEPA 2.1 minus V-JEPA 2 | +0.059 [+0.027, +0.092] | +0.139 [+0.101, +0.175] | +0.024 [+0.005, +0.043] | +0.099 [+0.046, +0.149] |
| V-JEPA 2.1 minus CT-FM | +0.083 [+0.053, +0.114] | +0.160 [+0.104, +0.213] | +0.036 [+0.017, +0.055] | +0.162 [+0.098, +0.225] |
| V-JEPA 2 minus CT-FM | +0.024 [-0.009, +0.055] | +0.021 [-0.026, +0.067] | +0.012 [-0.010, +0.033] | +0.064 [+0.002, +0.130] |

- V-JEPA 2.1 is ahead of V-JEPA 2 and of CT-FM on all four measures,
  every interval clear of zero. In fine-brick average precision it is
  ahead in 65 and 61 of the 80 patients.
- V-JEPA 2 against CT-FM is not decided: three of four intervals hold
  zero, the fourth starts at +0.002. Twelve intervals were read; one
  that close to zero is not a finding.
- In Dice many patients tie at zero (no brick called, or none hit), so
  "ahead in 44 of 80" beside a clear mean difference is no
  contradiction. Token-grid average precision is over the 68 patients
  with a token at least 5 % full.
- The earlier caveats stand: frozen features under one linear probe, one
  way of reading CT-FM, and the same 80 patients as everything else.

CT-FM's size, counted from the checkpoint: 77.8 M parameters in 83
tensors (convolutions and batch-norm weights; running statistics not
counted).

## 2026-12-24 · Runs H and G: four times the steps helps the tumour bricks; the stem with tissue masking does not

Both runs as set up in the entry of 2026-12-23, one seed each, read once
on the 80 held-out patients. Run E is the earlier run they are measured
against.

| | Run E (3,000 steps) | Run H (3,000 steps, `--conv-stem --tissue-mask`) | Run G (12,000 steps) |
|---|---|---|---|
| Training loss, start to end | 0.92 to 0.42 | 0.93 to 0.36 | 0.92 to 0.37 |
| Effective rank at the end | 24.3 | 32.0 | 33.8 |
| Training time | 16 min (3.1 steps/s) | 31 min (1.6 steps/s) | 64 min (3.1 steps/s) |
| Alignment, median error below the lung top | 36.0 mm | 54.0 mm | 36.0 mm |
| Alignment, within 30 mm | 46.3 % | 32.9 % | 45.4 % |
| Alignment, rank correlation | +0.823 | +0.460 | +0.645 |
| Clips, all (height alone: 0.828) | 0.821 [0.78, 0.86] | 0.794 [0.75, 0.83] | 0.823 [0.78, 0.86] |
| Clips over the lungs (height alone: 0.723) | 0.720 [0.67, 0.77] | 0.703 [0.65, 0.75] | 0.716 [0.66, 0.77] |
| Tokens (position alone: 0.877) | 0.913 [0.89, 0.93] | 0.902 [0.88, 0.92] | 0.909 [0.88, 0.93] |
| Tokens, same slab only | 0.928 | 0.927 | 0.931 |
| Tokens, minus position | +0.036 [+0.01, +0.06] | +0.025 [+0.01, +0.05] | +0.032 [+0.01, +0.06] |
| Brick Dice (ceiling 0.287; position 0.032) | 0.028 [0.02, 0.04] | 0.040 [0.02, 0.06] | 0.043 [0.02, 0.06] |
| Brick average precision (position 0.123) | 0.175 [0.13, 0.23] | 0.162 [0.12, 0.20] | 0.240 [0.18, 0.30] |
| Lung clips from the best 8 tokens | 0.596 | 0.553 | 0.637 |

Patient by patient (`paired`, 2,000 resamples; average precision over the
68 patients with a token at least 5 % full):

| | Brick Dice | Brick average precision |
|---|---|---|
| Run G minus run E | +0.015 [-0.002, +0.032] | +0.064 [+0.030, +0.096], E ahead in 22 of 68 |
| Run H minus run E | +0.012 [-0.006, +0.030] | -0.013 [-0.049, +0.022] |
| Run G minus run H | +0.003 [-0.013, +0.020] | +0.077 [+0.039, +0.118] |

- Run G: brick average precision rises from 0.175 to 0.240, and the
  paired interval is clear of zero. That is the one difference here that
  is larger than its interval. Clips, tokens and the median alignment
  error are unchanged. Brick Dice is not decided.
- Run G's rank correlation in alignment falls from +0.82 to +0.65 while
  the median error and the share within 30 mm stay put: the typical
  match is as good, the bad matches are further off. There is no
  interval for alignment (`align` writes nothing per patient), so this
  is noted, not claimed.
- Run H is behind run E in alignment (54 mm against 36 mm) and not ahead
  in anything with an interval clear of zero. Its training loss and
  effective rank were better than run E's; neither carried over to the
  held-out measures. The loss is not comparable across the two anyway,
  because the stem changes what the target is.
- The rule fixed beforehand: H-12k only if H beats run E in brick average
  precision (above 0.175) or in alignment (below 36.0 mm). H has 0.162
  and 54.0 mm. H-12k is not run.
- What H does not say: which of the two switches hurt, whether the stem
  only needs more steps (it has more to learn and halved the speed), or
  whether zeroing the hidden patches leaves the stem too little to see
  with three quarters of each axis hidden. A stem-only run would
  separate the first; it has not been done.
- Run G is still far below the frozen encoders on the same bricks
  (V-JEPA 2.1: 0.636 average precision) and at the level of height and
  position on clips and tokens.
- One seed each. The same 80 patients have now been read for runs A to H.

The switches stay in the code, off by default. 43 tests pass.

## 2026-12-24 · Augmentation of training clips, built; run I set up

No result on held-out patients yet.

Run G to beat (12,000 steps, no augmentation): 36.0 mm median error
below the lung top, rank correlation +0.645; clips 0.823; tokens 0.909;
brick average precision 0.240 [0.18, 0.30]; brick Dice 0.043 (ceiling
0.287).

One switch for `train`, off by default: `--augment`. Per clip, on HU
before the windows, the same for all 16 slices of a clip:

- a square crop of 85 to 100 % of the side at a random place, resized
  back to the full slice (bilinear);
- a rotation within 10 degrees either way about the centre, air
  (-1024 HU) where it brings in the outside. Crop and rotation are one
  bilinear reading, not two;
- a shift of all HU within 20 either way, and noise of 10 HU standard
  deviation per voxel (different in every slice).

No flips of any axis. `align` and `probe` do not augment.

What differs from the unaugmented path besides the augmentation, and was
not in the request: the clip is read from HU kept as whole numbers at
the working size (2 bytes per voxel beside the windowed copy), so an
augmented clip with nothing changed can differ from the plain one by
half a HU of rounding. The input means and standard deviations are still
those of the unaugmented training patients. The draws (start, then
scale, two offsets, angle, shift, noise seed, per clip) come from the
training loop's generator, so a seed gives the same clips again; the
block's place is drawn after them, so run I's sequence of clips and
blocks is not run G's.

Checked before any training: 48 tests pass (an augmentation that changes
nothing gives the plain windowing bit for bit; draws stay in range and
use it; the same seed gives the same clips, the next step and another
seed give others; no NaN, values within shift and noise of the input's
range, every slice with the same geometry, corners brought in by the
rotation are air; an 85 % crop enlarges the body by 1/0.85^2; noise and
shift have the stated size). Without the switch, 20 training steps give
the same losses as before, digit for digit. With it, on 14 training
patients, 20 steps twice: the same losses both times, 0.91 to 0.66
(0.92 to 0.66 without), no NaN, 2.7 steps/s both ways, 2.5 GB peak
against 2.4 GB. Twenty steps say nothing about rank.

Set before the run:

- Run I: run G exactly (336 training patients, 80 held out, linear patch
  embedding, SADL 0.01, windows soft+lung+bone with one mean and
  standard deviation per channel, batch 16, seed 1, 12,000 steps,
  warm-up over a tenth of the steps then cosine decay to a tenth of the
  peak) plus `--augment`.
- After it: `align`, `probe --out`, and `paired` against run G's
  per-patient file for brick Dice and average precision.
- Run I-24k (run I with 24,000 steps) follows only if run I's brick
  average precision is above 0.240, or its alignment rank correlation is
  above +0.75 with brick average precision not below 0.240. This reads
  the held-out patients once to decide on one more run. The rule uses
  the point values, not the paired interval; whether a difference is a
  result is read from the interval.
- One seed. Runs G and I differ in the augmentation and, through the
  generator, in which clips and blocks they see.

## 2026-12-24 · Run I: augmentation does not help, and alignment gets worse

Run I as set up in the entry before this one: run G plus `--augment`,
one seed, read once on the 80 held-out patients.

| | Run G (12,000 steps) | Run I (12,000 steps, `--augment`) |
|---|---|---|
| Training loss, start to end | 0.92 to 0.37 | 0.91 to 0.36 |
| Effective rank at the end | 33.8 | 38.8 |
| Training time | 64 min (3.1 steps/s) | 66 min (3.0 steps/s) |
| Alignment, median error below the lung top | 36.0 mm | 57.0 mm |
| Alignment, within 30 mm | 45.4 % | 31.8 % |
| Alignment, rank correlation | +0.645 | +0.498 |
| Clips, all (height alone: 0.828) | 0.823 [0.78, 0.86] | 0.810 [0.77, 0.84] |
| Clips over the lungs (height alone: 0.723) | 0.716 [0.66, 0.77] | 0.697 [0.64, 0.75] |
| Tokens (position alone: 0.877) | 0.909 [0.88, 0.93] | 0.912 [0.88, 0.93] |
| Tokens, same slab only | 0.931 | 0.931 |
| Tokens, minus position | +0.032 [+0.01, +0.06] | +0.035 [+0.01, +0.06] |
| Brick Dice (ceiling 0.287; position 0.032) | 0.043 [0.02, 0.06] | 0.034 [0.02, 0.05] |
| Brick average precision (position 0.123) | 0.240 [0.18, 0.30] | 0.229 [0.18, 0.29] |
| Lung clips from the best 8 tokens | 0.637 | 0.615 |

Patient by patient (`paired`): run I minus run G, brick Dice -0.010
[-0.027, +0.007], brick average precision -0.010 [-0.047, +0.026]; run G
ahead in 39 of the 68 patients with a token at least 5 % full.

- On the tumour (tokens, bricks) run I and run G cannot be told apart:
  both paired intervals hold zero.
- Alignment is worse: 57 mm against 36 mm, 32 % within 30 mm against
  45 %. There is no interval for alignment, but the step is as large as
  the one between run E and run H, and in the same direction as there.
- A reading, not tested: matching slabs by height across patients may
  lean on what the crop and rotation deliberately vary, namely how large
  the body is in the picture and where it lies. An encoder taught to
  ignore that has less to match with. The HU shift and the noise were
  changed in the same run, so run I cannot say which part did it.
- Training loss and effective rank were again better than the baseline's
  and again said nothing about the held-out measures (as in run H).
- The rule fixed beforehand: I-24k only with brick average precision
  above 0.240, or rank correlation above +0.75 without losing brick
  average precision. Run I has 0.229 and +0.498. I-24k is not run.
- Run G stays the best MiniJepa3D. One seed each; the same 80 patients
  have now been read for runs A to I.

`--augment` stays in the code, off by default. 48 tests pass.

## 2026-12-24 · Distillation from frozen V-JEPA 2.1, built; run J set up

No result on held-out patients yet.

Three changes to the from-scratch training have been tried on run E:
more steps helped the tumour bricks (run G), a convolutional stem with
tissue masking and augmentation did not (runs H, I). This entry changes
the objective instead: MiniJepa3D is trained to give, token by token,
what frozen V-JEPA 2.1 gives for the same clip.

On the 80 held-out patients, token grid (brick Dice ceiling 0.287):

| | Alignment | Clips | Tokens | Brick Dice | Brick average precision |
|---|---|---|---|---|---|
| Run G (best MiniJepa3D so far) | 36.0 mm, +0.645 | 0.823 | 0.909 | 0.043 | 0.240 [0.18, 0.30] |
| Frozen V-JEPA 2.1, three windows (the teacher) | 30 mm, +0.82 | 0.851 | 0.975 | 0.153 | 0.636 |

Two commands:

- `cache-teacher`: frozen V-JEPA 2.1 once over the training patients
  only (the held-out patients are split off first, as everywhere, and
  `distill` refuses a cache that names one of them). Clips of 16 slices
  every 8, the three windows soft+lung+bone as colour channels at
  256 x 256, exactly the input of the V-JEPA 2.1 probe. Its 8 x 16 x 16
  tokens of 1,024 are averaged 2 x 2 in plane onto the 8 x 8 x 8 grid by
  the function `probe` uses, and written as 16-bit floats, one file per
  patient, with a manifest of patient and first slice per clip.
- `distill`: a MiniJepa3D encoder (linear patch embedding, the same
  three windows at 128 x 128 with one mean and standard deviation per
  channel) and one linear layer from 192 to 1,024 on top. The layer is
  not saved: the file is an ordinary MiniJepa3D encoder for `align`,
  `probe` and `frames`. There is no moving-average copy; the trained
  encoder itself is saved.
- The loss, fixed here: the target is the teacher's token with its own
  mean taken off and divided by its own standard deviation over its
  1,024 dimensions; the loss is the mean over all 512 tokens of
  `1 - cosine(predicted, target)` plus the mean of
  `|predicted - target|`. No mask, no predictor, no SADL.

Checked before any training: 53 tests pass (16-bit floats round to the
nearest and every one reads back; the pooling is `probe`'s and is the
mean of 2 x 2; a cache returns the clip that was asked for, out of
order, within 16-bit precision; a small student's loss falls, the
gradient reaches the layer and the encoder, and its saved encoder reads
back without the layer and gives the same tokens). The default `train`
gives the same 20 losses as before, digit for digit. On 14 patients
(10 to train on, 125 cached clips): 20 steps twice give the same
numbers; loss 1.80 to 0.83, cosine to the teacher -0.02 to +0.65,
2.5 steps/s, 2.9 GB peak; `align` and `probe` read the result.

Seen in those 20 steps and not acted on: the student's effective rank
fell from 4.5 to 1.3 while the cosine rose. The teacher's tokens share a
large common part, and matching that part alone already gives a high
cosine. Whether the rank recovers over 12,000 steps is one of the things
run J will show; the loss is left as written.

Set before the run:

- Cache: the 336 training patients, clips every 8 slices (about 4,500
  clips, about 4.7 GB under `tmp/vjepa21-cache/`, not committed).
- Run J: `distill`, 12,000 steps, batch 16, seed 1, peak learning rate
  5e-4 with warm-up over a tenth of the steps and cosine decay to a
  tenth of the peak, AdamW with weight decay 0.05 (all as run G), clips
  drawn uniformly from the cache, no augmentation.
- After it: `align`, `probe --out`, and `paired` on brick Dice and
  average precision against run G and against frozen V-JEPA 2.1 (three
  windows, token grid).
- No follow-up run is set. Differences are read from the paired
  intervals.

What this comparison is and is not:

- Run J sees about 4,500 distinct clips, run G about ten times as many
  start positions; both see 192,000 clips in all. Run J has no predictor
  and saves the trained encoder, run G the moving-average one.
- The teacher never saw the held-out patients' scans through the cache,
  but V-JEPA 2.1's own weights come from video; nothing here was fitted
  to the 80.
- One seed.

## 2026-12-24 · Run J: distilled from V-JEPA 2.1, MiniJepa3D is far ahead of run G and most of the way to its teacher

Cache and run as set up in the entry before this one; one seed, read
once on the 80 held-out patients.

Cache: 4,533 clips of the 336 training patients, 4.75 GB as 16-bit
floats, 45 minutes (2,681 s) of frozen V-JEPA 2.1, 6.0 GB peak.
Training: 12,000 steps in 65 minutes (3.1 steps/s); loss 1.80 to 0.21,
cosine to the teacher -0.02 to +0.968, effective rank of the student's
tokens 5.9 to 18.7 (it reached 17.5 by step 4,800 and stayed there). The
early fall in rank seen in the 20-step test did not last. Peak memory of
the process was 13.6 GB, far above the 2.9 GB of the 20-step test; the
training patients' volumes alone are about 8 GB, the rest is not
explained yet.

| | Run G (from scratch) | Run J (distilled) | Frozen V-JEPA 2.1, three windows (teacher) |
|---|---|---|---|
| Parameters at inference | 3.0 M | 3.0 M | about 300 M |
| Input per clip | 16 x 128 x 128 | 16 x 128 x 128 | 16 x 256 x 256 |
| Alignment, median error below the lung top | 36.0 mm | 24.0 mm | 30.0 mm |
| Alignment, within 30 mm | 45.4 % | 60.8 % | 50.2 % |
| Alignment, rank correlation | +0.645 | +0.920 | +0.815 |
| Clips, all (height alone: 0.828) | 0.823 [0.78, 0.86] | 0.843 [0.81, 0.87] | 0.851 [0.82, 0.88] |
| Clips over the lungs (height alone: 0.723) | 0.716 [0.66, 0.77] | 0.757 [0.71, 0.80] | 0.769 [0.72, 0.81] |
| Tokens (position alone: 0.877) | 0.909 [0.88, 0.93] | 0.955 [0.94, 0.97] | 0.975 [0.96, 0.99] |
| Tokens, same slab only | 0.931 | 0.959 | 0.978 |
| Tokens, minus position | +0.032 [+0.01, +0.06] | +0.079 [+0.06, +0.11] | |
| Brick Dice (ceiling 0.287; position 0.032) | 0.043 [0.02, 0.06] | 0.126 [0.09, 0.16] | 0.153 [0.12, 0.19] |
| Brick average precision (position 0.123) | 0.240 [0.18, 0.30] | 0.473 [0.39, 0.56] | 0.636 [0.55, 0.71] |
| Lung clips from the best 8 tokens | 0.637 | 0.774 | 0.824 |

Patient by patient (`paired`; average precision over the 68 patients
with a token at least 5 % full):

| | Brick Dice | Brick average precision |
|---|---|---|
| Run J minus run G | +0.082 [+0.050, +0.116], G ahead in 6 of 80 | +0.233 [+0.163, +0.307], G ahead in 13 of 68 |
| Run J minus frozen V-JEPA 2.1 | -0.027 [-0.046, -0.008] | -0.163 [-0.226, -0.103] |
| Run G minus frozen V-JEPA 2.1 | -0.110 [-0.140, -0.080] | -0.397 [-0.467, -0.327] |

- Run J is ahead of run G on every measure, and on the tumour bricks
  the paired intervals are far from zero. Brick average precision goes
  from 0.24 to 0.47, Dice from 0.04 to 0.13.
- It is the first MiniJepa3D that is above height on clips (+0.014
  [-0.01, +0.04]; the interval still holds zero) and clearly above
  position on tokens (+0.079).
- It is still behind its teacher on the tumour: both paired intervals
  against frozen V-JEPA 2.1 are clear of zero. It closes about three
  quarters of run G's gap in Dice and about three fifths in average
  precision.
- In alignment run J is ahead of its teacher: 24 mm against 30 mm, 61 %
  within 30 mm against 50 %. There is no interval for alignment, so this
  is one reading on one seed. A possible reason, not tested: alignment
  matches clips by the mean of their tokens, and a student with 192
  dimensions that reproduces the teacher's main directions drops what
  the teacher carries besides. The student is not a better encoder than
  its teacher on anything with an interval.
- What the student costs at inference: 3.0 M parameters on 128 x 128
  slices against about 300 M on 256 x 256. Speed was not measured here.
- What this is not: a model that learned from CT alone. Everything run J
  has beyond run G comes from an encoder trained on video; the CT scans
  only say where to look. Run G remains the best MiniJepa3D trained from
  scratch.
- Not separated: run J differs from run G in the objective, in having no
  mask and no predictor, in saving the trained encoder and not a moving
  average, and in seeing 4,533 distinct clips. One seed. The same 80
  patients have now been read for runs A to J.

53 tests pass.

## 2026-12-25 · Run J again with a second seed, set up

No result on held-out patients yet.

Run J is one seed, and the runs that follow will be judged against it.
Before they are, the same run is repeated with another seed, so there is
a first reading of how much of a difference between two distilled
encoders is the seed alone.

Set before the run:

- Run J2: run J exactly (the same cache of 4,533 clips, `distill`,
  12,000 steps, batch 16, peak learning rate 5e-4, the same binary),
  with `--seed 2` instead of 1. The seed sets the initial weights and
  the order of the clips.
- After it: `align`, `probe --out`, and `paired` on brick Dice and
  average precision against run J and against frozen V-JEPA 2.1.
- Read as: the paired interval of J2 minus J is what two seeds differ
  by. Nothing is picked from the two; run J stays the run in the README
  table, and both are reported.

## 2026-12-25 · Distillation onto the fine grid, built; runs K and L set up

No result on held-out patients yet.

Run J's tokens are 2 slices x 16 x 16 pixels of the 128-pixel image, and
the best Dice any choice of such bricks can reach on the 80 held-out
patients is 0.287. Frozen V-JEPA 2.1's own tokens are a quarter of that
in plane, where the ceiling is 0.52. This entry gives MiniJepa3D the
same grid: patches of 8 pixels instead of 16, so 8 x 16 x 16 = 2,048
tokens of 192 per clip, each trained to give the teacher's token over
the same pixels.

On the 80 held-out patients, fine bricks (2 slices x 1/16 x 1/16 of the
image), from the entry of the three frozen encoders:

| | Tumour fills the brick, AUROC | Brick Dice (ceiling 0.52) | Brick average precision |
|---|---|---|---|
| Position | 0.871 | 0.025 | 0.052 |
| Frozen V-JEPA 2.1, three windows (the teacher) | 0.975 | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |

No MiniJepa3D has been in this table.

What changed in the code:

- `cache-teacher --fine` keeps the teacher's 8 x 16 x 16 tokens as they
  are, four times the values per clip. Without `--fine` the cache is
  written as before.
- `distill --patch 8` builds the student with patches of 8 pixels. The
  encoder is otherwise the same (6 blocks of 192, 3 heads); with the
  smaller patch embedding it has 2,743,488 parameters against 2,964,672.
  The loss is run J's, over all 2,048 tokens. `distill --width W` sets
  the token width, with one attention head per 64 values.
- `probe` reads an encoder with 16 x 16 tokens per slice pair: the
  clips, tokens and bricks tables use its tokens averaged 2 x 2 in
  plane, by the function used for V-JEPA, so they stay comparable with
  every earlier MiniJepa3D; the fine-brick tables, which so far only a
  large encoder had, get its own tokens. The fine bricks sampled from
  the training patients are drawn as before, so position gives the same
  numbers as in the earlier fine tables. `align` needed no change.
- The saved file is still a MiniJepa3D encoder, with `patch 8` in its
  metadata.

Checked before any training: 54 tests pass (new: with patches of 8 a
pixel lands in the token the teacher's grid gives it, that token
averages onto the right MiniJepa3D token, and such an encoder saves and
reads back). On 14 patients: default `train` and the coarse `distill`
give the same 20 lines as before, and `probe` of the earlier smoke
encoder the same output; a fine cache averaged 2 x 2 equals the coarse
cache within 16-bit precision (4,096 values, largest difference 0.008);
20 fine steps twice give the same numbers, loss 1.81 to 1.00, cosine to
the teacher -0.01 to +0.57; `distill --patch 8` refuses the coarse
cache; `align` and `probe`, with and without V-JEPA beside it, read the
result. The 20 fine steps took 3.7 s each with two other jobs on the
same GPU, and 19.7 GB at the peak.

Set before the runs:

- Fine cache: the same 336 training patients and the same clips as run
  J's cache (every 8 slices, 4,533 clips), about 19 GB under
  `tmp/vjepa21-cache-fine/`, not committed.
- Run K: `distill --patch 8` on the fine cache, batch 16, seed 1, peak
  learning rate 5e-4 with warm-up over a tenth of the steps and cosine
  decay to a tenth of the peak, AdamW with weight decay 0.05, all as
  run J.
- Steps of run K, by a rule fixed here because a fine step costs about
  eight times a coarse one: the speed is measured over 20 steps on the
  14 smoke patients once the GPU is free. 12,000 steps (as run J) if
  they would end before 08:30 on 25 December; otherwise 6,000 steps,
  with the same schedule over those steps.
- After it: `align`; `probe --out`; `paired` on the coarse bricks
  against run J and the teacher, and on the fine bricks against the
  teacher (`fine-brick-dice.tsv` of the earlier V-JEPA 2.1 probe).
- Read as: the fine bricks against position and against the teacher say
  what a small encoder on this grid gives; the coarse bricks against
  run J say whether the finer student lost anything when averaged back.
  With 6,000 steps run K has seen half the clips of run J, and a
  shortfall on the coarse grid could be that alone.
- Run L, after run K, whatever run K shows: the wider student on the
  coarse grid, `distill --width 384` (6 heads; 11,237,760
  parameters) on run J's cache, 12,000 steps, batch 16, seed 1, the
  rest as run J. Evaluated as run J was, with `paired` against run J
  and the teacher. With run J2 in hand, a difference to run J is read
  against what two seeds differ by.
- Nothing is chosen from results on the 80 held-out patients.

## 2026-12-25 · Run J2: a second seed gives run J again

Run as set up; read once on the 80 held-out patients.

Training: 12,000 steps, loss 1.77 to 0.20, cosine to the teacher +0.970,
effective rank 18.0 (run J: 0.21, +0.968, 18.7). It took 91 minutes
instead of 65 because the fine teacher cache was being built on the same
GPU. The fine cache: 4,533 clips, 19.0 GB, 56 minutes beside that
training, 6.0 GB peak.

| 80 held-out patients | Run J (seed 1) | Run J2 (seed 2) |
|---|---|---|
| Alignment, median error; within 30 mm; rank correlation | 24.0 mm; 60.8 %; +0.920 | 24.0 mm; 61.0 %; +0.924 |
| Clips, all (height 0.828) | 0.843 [0.81, 0.87] | 0.842 [0.80, 0.87] |
| Clips over the lungs | 0.757 | 0.759 |
| Tokens (position 0.877) | 0.955 [0.94, 0.97] | 0.956 [0.93, 0.97] |
| Brick Dice (ceiling 0.287) | 0.126 [0.09, 0.16] | 0.117 [0.08, 0.15] |
| Brick average precision | 0.473 [0.39, 0.56] | 0.460 [0.38, 0.54] |

Patient by patient:

| | Brick Dice | Brick average precision |
|---|---|---|
| Run J minus run J2 | +0.008 [-0.004, +0.023] | +0.013 [-0.018, +0.039] |
| Run J2 minus the teacher | -0.036 [-0.058, -0.015] | -0.176 [-0.243, -0.111] |

- The two seeds agree: alignment to within 0.2 points, the AUROCs to
  0.002, and both paired intervals include zero. Two seeds differ by
  about 0.01 in brick Dice and in average precision.
- The alignment ahead of the teacher (24 mm against 30 mm) is there in
  both seeds, so it is not an accident of one seed. There is still no
  interval for it.
- A later run is called different from run J only if its paired
  interval excludes zero and the difference is well beyond 0.01.
- Two seeds are two, not a distribution. Run J stays the run in the
  README table.

## 2026-12-25 · Run L again with a second seed, set up

Written after runs K and L were read (their entry follows this one) and
before run L2 starts. Run L's brick average precision is 0.036 above
run J's; two seeds of run J differ by 0.013. One more seed of run L says
whether that gain holds.

- Run L2: run L exactly (`distill --width 384`, run J's cache, 12,000
  steps, batch 16, the same binary), with `--seed 2`.
- After it: `align`, `probe --out`, `paired` against run L, and against
  run J2 (the same seed at width 192) and the teacher.
- Read as: the wider student is called better in brick average
  precision only if run L2 minus run J2 is also above zero with an
  interval that excludes it. Nothing is picked between seeds.

## 2026-12-25 · Runs K and L: a fine-grid MiniJepa3D reaches three quarters of the teacher's brick Dice; the wider one gains a little in average precision

Runs as set up; one seed each, read once on the 80 held-out patients.

Run K's steps, by the rule: a fine step took 2.1 s on the free GPU, so
12,000 steps would have ended after 08:30 and run K took 6,000. They
took 3 h 2 min (1.8 s a step, 30.6 GB peak); loss 1.81 to 0.36, cosine
to the teacher +0.917, effective rank 25.5. Run L: 12,000 steps in
95 minutes (2.1 steps/s, 15.3 GB peak); loss 1.79 to 0.18, cosine
+0.976, effective rank 22.2.

Fine bricks (2 slices x 1/16 x 1/16 of the image; ceiling of Dice 0.518):

| | Parameters | Tumour fills the brick, AUROC | Brick Dice | Brick average precision |
|---|---|---|---|---|
| Position | | 0.871 | 0.025 | 0.052 |
| Run K at random initialisation | | 0.907 | 0.046 | 0.088 |
| Run K, MiniJepa3D with patches of 8, distilled | 2.7 M | 0.963 [0.94, 0.98] | 0.200 [0.16, 0.25] | 0.375 [0.31, 0.44] |
| Frozen V-JEPA 2.1 (the teacher) | about 300 M | 0.975 | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |
| Run K minus the teacher, patient by patient | | | -0.060 [-0.096, -0.025] | -0.155 [-0.199, -0.114] |

Position gives the same numbers as in the earlier fine tables, so the
same bricks were sampled.

Token grid (ceiling of Dice 0.287); run K's tokens averaged 2 x 2:

| | Alignment | Clips | Tokens | Brick Dice | Brick average precision |
|---|---|---|---|---|---|
| Run J (192 wide, 12,000 steps) | 24.0 mm; 60.8 %; +0.920 | 0.843 | 0.955 | 0.126 | 0.473 [0.39, 0.56] |
| Run J2 (seed 2) | 24.0 mm; 61.0 %; +0.924 | 0.842 | 0.956 | 0.117 | 0.460 [0.38, 0.54] |
| Run K (patches of 8, 6,000 steps) | 27.0 mm; 57.7 %; +0.921 | 0.849 [0.81, 0.88] | 0.956 [0.93, 0.97] | 0.109 [0.08, 0.15] | 0.447 [0.37, 0.52] |
| Run L (384 wide, 12,000 steps) | 24.0 mm; 61.8 %; +0.925 | 0.834 [0.79, 0.87] | 0.968 [0.96, 0.98] | 0.122 [0.09, 0.16] | 0.509 [0.42, 0.59] |
| The teacher | 30.0 mm; 50.2 %; +0.815 | 0.851 | 0.975 | 0.153 | 0.636 [0.55, 0.71] |

Patient by patient on the token grid:

| | Brick Dice | Brick average precision |
|---|---|---|
| Run J minus run K | +0.016 [+0.002, +0.032] | +0.026 [-0.005, +0.057] |
| Run K minus the teacher | -0.044 [-0.063, -0.025] | -0.189 [-0.246, -0.132] |
| Run L minus run J | -0.004 [-0.013, +0.004] | +0.036 [+0.009, +0.064] |
| Run L minus the teacher | -0.031 [-0.052, -0.010] | -0.128 [-0.185, -0.074] |

Run K:

- On the fine bricks a MiniJepa3D of 2.7 million parameters gives a
  brick Dice of 0.200, against 0.261 for its teacher and 0.025 for
  position: about three quarters of the teacher's Dice and seven tenths
  of its average precision. It is behind the teacher on both, with
  intervals clear of zero.
- 0.200 is above anything the token grid allows a 192-wide student so
  far (0.126 of a ceiling of 0.287), which is what the finer grid was
  for. The two Dice values are on different bricks and are not
  subtracted from one another.
- Averaged back onto the token grid, run K is slightly behind run J:
  Dice by 0.016 with an interval just clear of zero, average precision
  by 0.026 with an interval that includes it. Two seeds of run J differ
  by 0.008 and 0.013. Run K had half the steps, so this does not say
  the finer student is worse there. Alignment is 27 mm against 24 mm.
- Its loss was still falling slowly at the end (cosine +0.917 against
  run J's +0.968 on the easier, averaged targets). A run of 12,000
  steps, about six hours, is the open comparison.
- A fine step costs 5.6 times a coarse one in time and the run 2.2
  times the memory.

Run L:

- Twice the width (11.2 million parameters) gives the same brick Dice as
  run J and 0.036 more average precision, with an interval clear of
  zero; tokens 0.968 against 0.955. The gain is about three times what
  two seeds of run J differ by. Run L2, set up in the entry before this
  one, checks it with a second seed.
- It closes about a fifth of run J's remaining gap to the teacher in
  average precision and none of it in Dice.
- Clips are no better (0.834 against 0.843; the probe on 384 values fits
  the training patients more closely, 0.876 against 0.852).
- Alignment is as run J's: 24 mm.

## 2026-12-25 · Run L2: the wider student's gain in average precision holds with a second seed

Run as set up; read once on the 80 held-out patients. 12,000 steps in
95 minutes; loss 1.81 to 0.17, cosine to the teacher +0.977, effective
rank 22.5.

| Token grid | Alignment | Clips | Tokens | Brick Dice | Brick average precision |
|---|---|---|---|---|---|
| Run J, J2 (192 wide) | 24.0 mm, 24.0 mm | 0.843, 0.842 | 0.955, 0.956 | 0.126, 0.117 | 0.473, 0.460 |
| Run L, L2 (384 wide) | 24.0 mm, 24.0 mm | 0.834, 0.837 | 0.968, 0.968 | 0.122, 0.121 | 0.509, 0.522 |
| The teacher | 30.0 mm | 0.851 | 0.975 | 0.153 | 0.636 |

Patient by patient:

| | Brick Dice | Brick average precision |
|---|---|---|
| Run L minus run L2 (seed alone) | +0.000 [-0.010, +0.010] | -0.014 [-0.039, +0.014] |
| Run L minus run J (seed 1) | -0.004 [-0.013, +0.004] | +0.036 [+0.009, +0.064] |
| Run L2 minus run J2 (seed 2) | +0.004 [-0.012, +0.021] | +0.062 [+0.032, +0.097] |
| Run L2 minus the teacher | -0.032 [-0.052, -0.011] | -0.114 [-0.168, -0.062] |

- By the rule set before the run, the wider student is better in brick
  average precision: ahead of the 192-wide one with the same seed in
  both seeds, both intervals clear of zero, by 0.04 to 0.06. The two
  wide seeds differ by 0.014.
- Brick Dice does not move with width: 0.12 in all four runs, 0.03
  behind the teacher. The wider student ranks bricks better without the
  thresholded volume improving.
- Tokens 0.968 in both wide seeds against 0.955 and 0.956. Clips stay a
  little lower than at 192 (0.834 and 0.837 against 0.843 and 0.842);
  no paired interval was computed for clips.
- Alignment is 24 mm in all four distilled coarse runs.
- The comparison is seed against seed, twice; the four runs were not
  pooled.

## 2026-12-25 · Run K at 12,000 steps, with two seeds, set up

No result on held-out patients yet.

Run K had 6,000 steps, by a rule about the clock, and one seed. Averaged
back onto the token grid it was slightly behind run J, and its loss was
still falling. Before anything is built on the fine grid, the run is
done at run J's length, twice.

Set before the runs:

- Run K12: run K exactly (`distill --patch 8` on the fine cache of
  4,533 clips, batch 16, peak learning rate 5e-4 with warm-up over a
  tenth of the steps and cosine decay to a tenth of the peak, the same
  binary), with 12,000 steps, seed 1. About six hours.
- Run K12b: the same with `--seed 2`, after it.
- After each: `align`; `probe --out`; `paired` on the fine bricks
  against the teacher and against run K (and K12b against K12); on the
  coarse bricks against run J or J2 of the same seed and the teacher.
- Read as:
  - Steps: K12 minus K on the fine bricks, patient by patient. More
    steps are called better only if the interval excludes zero.
  - Seed: K12b minus K12 is what two fine seeds differ by.
  - Grid: on the coarse bricks K12 against J and K12b against J2. The
    finer student is called worse, or better, when averaged back only
    if both seeds agree in sign with intervals that exclude zero.
  - Against the teacher on the fine bricks: reported for both seeds.
- Nothing is picked between seeds, and no further run depends on these
  results.

## 2026-12-25 · Run K12: at 12,000 steps the fine student gains in average precision on both grids

Run as set up; seed 1, read once on the 80 held-out patients. Run K12b
(seed 2) is still training; the readings that need both seeds wait for
it.

Training: 12,000 steps in 6 h 25 min (1.9 s a step, 30.6 GB peak); loss
1.81 to 0.32, cosine to the teacher +0.933, effective rank 27.4 (run K
at 6,000 steps: 0.36, +0.917, 25.5).

Fine bricks (ceiling of Dice 0.518):

| | AUROC | Brick Dice | Brick average precision |
|---|---|---|---|
| Position | 0.871 | 0.025 | 0.052 |
| Run K (6,000 steps) | 0.963 | 0.200 [0.16, 0.25] | 0.375 [0.31, 0.44] |
| Run K12 (12,000 steps) | 0.971 [0.95, 0.98] | 0.212 [0.17, 0.26] | 0.415 [0.35, 0.48] |
| The teacher | 0.975 | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |
| Run K12 minus run K | | +0.011 [-0.011, +0.034] | +0.040 [+0.017, +0.064] |
| Run K12 minus the teacher | | -0.049 [-0.080, -0.018] | -0.115 [-0.155, -0.077] |

Token grid, run K12's tokens averaged 2 x 2 (ceiling of Dice 0.287):

| | Alignment | Clips | Tokens | Brick Dice | Brick average precision |
|---|---|---|---|---|---|
| Run J (patches of 16) | 24.0 mm; 60.8 %; +0.920 | 0.843 | 0.955 | 0.126 | 0.473 [0.39, 0.56] |
| Run K12 (patches of 8) | 27.0 mm; 58.5 %; +0.910 | 0.860 [0.82, 0.89] | 0.970 [0.96, 0.98] | 0.122 [0.09, 0.16] | 0.514 [0.43, 0.59] |
| The teacher | 30.0 mm; 50.2 %; +0.815 | 0.851 | 0.975 | 0.153 | 0.636 [0.55, 0.71] |
| Run K12 minus run J | | | | -0.004 [-0.016, +0.009] | +0.041 [+0.007, +0.077] |
| Run K12 minus the teacher | | | | -0.031 [-0.049, -0.012] | -0.123 [-0.171, -0.075] |

- Steps, by the rule: on the fine bricks 12,000 steps are better than
  6,000 in average precision (interval clear of zero) and not shown to
  be better in Dice (the interval includes zero).
- Against the teacher on the fine bricks: four fifths of its Dice and
  of its average precision, behind on both with intervals clear of
  zero.
- Averaged back onto the token grid, run K12 is no longer behind run J:
  the same Dice, 0.041 more average precision with an interval just
  clear of zero, tokens 0.970 against 0.955, clips 0.860 against 0.843.
  Run K's shortfall there was the shorter training. Whether the finer
  student is better when averaged back is said only when the second
  seed is in, as set.
- Alignment is 27 mm, as run K, against 24 mm for the four students
  with patches of 16. Seen in two fine runs of one seed.
- With 2.7 million parameters run K12 has about the coarse-grid numbers
  of the 384-wide runs L and L2 (Dice 0.12, average precision 0.51 and
  0.52), at about four times their training time.

## 2026-12-26 · Run K12b: the second fine seed gives the same fine bricks; the gain when averaged back is not confirmed

Run as set up; seed 2, read once on the 80 held-out patients.

Training: 12,000 steps in 6 h 8 min (30.6 GB peak); loss 1.80 to 0.31,
cosine to the teacher +0.936, effective rank 27.1 (run K12: 0.32,
+0.933, 27.4).

Fine bricks (ceiling of Dice 0.518):

| | AUROC | Brick Dice | Brick average precision |
|---|---|---|---|
| Position | 0.871 | 0.025 | 0.052 |
| Run K (6,000 steps, seed 1) | 0.963 | 0.200 [0.16, 0.25] | 0.375 [0.31, 0.44] |
| Run K12 (seed 1) | 0.971 [0.95, 0.98] | 0.212 [0.17, 0.26] | 0.415 [0.35, 0.48] |
| Run K12b (seed 2) | 0.969 [0.95, 0.98] | 0.221 [0.18, 0.27] | 0.411 [0.35, 0.48] |
| The teacher | 0.975 | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |
| Run K12b minus run K12 | | +0.010 [-0.009, +0.031] | -0.004 [-0.021, +0.013] |
| Run K12b minus run K | | +0.021 [-0.002, +0.046] | +0.036 [+0.012, +0.063] |
| Run K12 minus the teacher | | -0.049 [-0.080, -0.018] | -0.115 [-0.155, -0.077] |
| Run K12b minus the teacher | | -0.039 [-0.069, -0.011] | -0.119 [-0.159, -0.080] |

Token grid, the fine students' tokens averaged 2 x 2 (ceiling of Dice
0.287):

| | Alignment | Clips | Tokens | Brick Dice | Brick average precision |
|---|---|---|---|---|---|
| Run J (patches of 16, seed 1) | 24.0 mm; 60.8 %; +0.920 | 0.843 | 0.955 | 0.126 | 0.473 [0.39, 0.56] |
| Run J2 (patches of 16, seed 2) | 24.0 mm; 61.0 %; +0.924 | 0.842 | 0.956 | 0.117 | 0.460 [0.38, 0.54] |
| Run K12 (patches of 8, seed 1) | 27.0 mm; 58.5 %; +0.910 | 0.860 | 0.970 | 0.122 [0.09, 0.16] | 0.514 [0.43, 0.59] |
| Run K12b (patches of 8, seed 2) | 24.0 mm; 59.0 %; +0.919 | 0.856 [0.82, 0.89] | 0.968 [0.95, 0.98] | 0.118 [0.09, 0.15] | 0.490 [0.41, 0.57] |
| The teacher | 30.0 mm; 50.2 %; +0.815 | 0.851 | 0.975 | 0.153 | 0.636 [0.55, 0.71] |
| Run K12 minus run J | | | | -0.004 [-0.016, +0.009] | +0.041 [+0.007, +0.077] |
| Run K12b minus run J2 | | | | +0.000 [-0.012, +0.013] | +0.030 [-0.009, +0.069] |
| Run K12b minus run K12 | | | | -0.004 [-0.015, +0.007] | -0.024 [-0.044, -0.006] |
| Run K12b minus the teacher | | | | -0.035 [-0.052, -0.018] | -0.147 [-0.197, -0.100] |

By the readings set before the runs:

- Seed: on the fine bricks the two seeds differ by 0.010 in Dice and
  0.004 in average precision, both intervals including zero. On the
  token grid they differ by 0.024 in average precision with an interval
  clear of zero. That is the size of what is being compared there.
- Grid: averaged back onto the token grid the finer student is not
  called better. Both seeds have the same sign in average precision
  (+0.041 and +0.030), but the second seed's interval includes zero.
  Dice is the same as with patches of 16 in both seeds. The finer
  student is not worse either.
- Against the teacher on the fine bricks, both seeds: about four fifths
  of its Dice (0.21 and 0.22 against 0.26) and of its average precision
  (0.42 and 0.41 against 0.53), behind on both with intervals clear of
  zero.
- Steps, with seed 2 against run K (seed 1, so the seed is mixed in):
  the same picture as run K12, average precision better with an
  interval clear of zero, Dice not.

Corrected from the entry before: alignment at 27 mm is not a cost of the
fine grid. Run K12b aligns at 24.0 mm, as the students with patches of
16. The steps of this measure are the 3 mm between slices, and the
share within 30 mm is 58.5 % and 59.0 % against 60.8 % to 62.3 %.

What stands for the fine grid, in two seeds: a MiniJepa3D of 2.7 million
parameters on the teacher's own grid, fine-brick Dice 0.21 to 0.22 and
average precision 0.41 to 0.42 at eight to nine times position alone,
and nothing lost when its tokens are averaged back. Each such run costs
about six hours against one and a half.

## 2026-12-26 · Runs M and M12 (a 384-wide student on the fine grid), and two readings without training, set up

No result on held-out patients yet.

Width helped average precision on the token grid (runs L, L2) and the
fine grid gives the teacher's own bricks (runs K12, K12b). The two are
combined. Measured on the training patients of the smoke set: 20 steps
of `distill --patch 8 --width 384` take 4.2 s a step (10,795,392
parameters, 38 GB peak there), so 12,000 steps take about 14 hours.

Set before the runs:

- Run M: `distill --patch 8 --width 384` on the fine cache of 4,533
  clips, batch 16, peak learning rate 5e-4 with warm-up over a tenth of
  the steps and cosine decay to a tenth of the peak, seed 1, the binary
  of runs K to K12b, with 6,000 steps. About 7 hours. Its comparison is
  run K: the same seed, the same 6,000 steps, width 192.
- Run M12: the same with 12,000 steps, after it. Its comparison is run
  K12.
- After each: `align`; `probe --out`; `paired` on the fine bricks
  against its comparison and against the teacher; on the coarse bricks
  against run L (384 wide, patches of 16, seed 1) and the teacher.
- Read as: the wider fine student is called better than its comparison
  in a measure only if the interval of the difference, patient by
  patient, excludes zero. It is one seed; a second is not set up, and
  "better" here is said with that.

Two readings of files that exist, no training:

- Fine bricks, runs K12 and K12b against frozen V-JEPA 2 and frozen
  CT-FM, patient by patient (`paired` on the fine-brick files of
  2026-12-23). The student is called ahead of, or behind, one of them
  in a measure only if both seeds agree in sign with intervals that
  exclude zero.
- `clinical` with the patient rows of runs K12 and K12b beside those of
  V-JEPA 2, V-JEPA 2.1 and CT-FM, and a Cox model (to be built: ridge
  penalty chosen by cross-validation inside the training patients,
  held-out concordance) beside the logistic one. A set of features is
  said to add to tumour volume, age and sex only if its held-out
  difference to them has an interval that excludes zero; for the
  student, in both seeds.

## 2026-12-26 · The fine student is level with frozen V-JEPA 2 and ahead of CT-FM in fine-brick Dice; no encoder adds to volume, age and sex for survival

Both readings as set up; no training. Run M was training meanwhile.

Fine bricks, patient by patient, 80 held-out patients (`paired`):

| | Brick Dice | Brick average precision |
|---|---|---|
| Run K12 (2.7 M parameters) | 0.212 [0.17, 0.26] | 0.415 [0.35, 0.48] |
| Run K12b | 0.221 [0.18, 0.27] | 0.411 [0.35, 0.48] |
| V-JEPA 2 ViT-L, frozen | 0.201 [0.16, 0.24] | 0.391 [0.34, 0.45] |
| CT-FM, frozen | 0.178 [0.14, 0.22] | 0.370 [0.31, 0.44] |
| Run K12 minus V-JEPA 2 | +0.010 [-0.019, +0.040] | +0.024 [-0.006, +0.053] |
| Run K12b minus V-JEPA 2 | +0.020 [-0.008, +0.049] | +0.019 [-0.011, +0.049] |
| Run K12 minus CT-FM | +0.034 [+0.006, +0.065] | +0.044 [-0.006, +0.094] |
| Run K12b minus CT-FM | +0.044 [+0.014, +0.076] | +0.040 [-0.011, +0.091] |

- Against V-JEPA 2: not ahead and not behind. All four differences are
  positive and all four intervals include zero.
- Against CT-FM: ahead in Dice in both seeds with intervals clear of
  zero; not shown in average precision. CT-FM's features are on its own
  coarser grid and are spread onto these bricks (entry of 2026-12-23),
  so this is CT-FM as probed here, not CT-FM at its best.

`clinical` now also fits a Cox model: proportional hazards with a ridge
penalty on standardised features, all follow-up used (335 training
patients, 295 died; 80 held out, 73 died), the penalty chosen by
five-fold concordance inside the patients fitted on. Held-out
concordance with the time of death:

| Features | Cox, held out | Minus volume, age and sex |
|---|---|---|
| Age and sex | 0.515 [0.44, 0.59] | -0.024 [-0.07, +0.03] |
| Tumour volume (log) | 0.554 [0.47, 0.62] | +0.015 [-0.04, +0.07] |
| Tumour volume, age and sex | 0.539 [0.46, 0.61] | |
| Run K12: thorax | 0.543 [0.46, 0.62] | +0.004 [-0.09, +0.09] |
| Run K12: tumour | 0.562 [0.48, 0.64] | +0.023 [-0.08, +0.13] |
| Run K12b: thorax | 0.557 [0.48, 0.63] | +0.018 [-0.06, +0.10] |
| Run K12b: tumour | 0.526 [0.45, 0.60] | -0.013 [-0.08, +0.06] |
| V-JEPA 2: thorax | 0.569 [0.48, 0.65] | +0.030 [-0.05, +0.12] |
| V-JEPA 2: tumour | 0.551 [0.46, 0.63] | +0.012 [-0.07, +0.10] |
| V-JEPA 2.1: thorax | 0.585 [0.50, 0.66] | +0.046 [-0.04, +0.13] |
| V-JEPA 2.1: tumour | 0.523 [0.43, 0.60] | -0.016 [-0.09, +0.06] |
| CT-FM: thorax | 0.622 [0.55, 0.69] | +0.083 [+0.00, +0.16] |
| CT-FM: tumour | 0.535 [0.45, 0.61] | -0.004 [-0.10, +0.10] |

- By the rule, no set of features adds to tumour volume, age and sex:
  not the student in either seed, and not the encoders it was compared
  with. The Cox model changes nothing against the logistic fit of
  2026-12-23.
- CT-FM's thorax row is the one at the edge: +0.083 with an interval
  that starts at zero to two places. Out of fold on the training
  patients the same row is +0.001 [-0.05, +0.04], and it is one of ten
  encoder rows. It is not claimed.
- The reference itself is weak here: volume, age and sex reach 0.54
  held out and 0.58 out of fold. With 80 held-out patients an interval
  is about 0.08 either way; a gain of the size seen in published
  radiomics on this collection would not show.
- Logistic fits with the students' rows (death within two years,
  overall stage III, T3 or T4, nodes involved): no held-out difference
  to volume, age and sex has an interval clear of zero in either seed.
  The nearest is overall stage from the tumour row, +0.080
  [-0.06, +0.23] and +0.073 [-0.08, +0.22].

Survival and staging are closed for this collection and this split: the
question needs more patients, not another model.

## 2026-12-26 · Run M: twice the width on the fine grid is better than run K on fine bricks, in Dice and in average precision

Run M as set up above: `distill --patch 8 --width 384`, 6,000 steps,
seed 1, 10,795,392 parameters. 5 h 1 min (3.0 s a step, faster than the
4.2 s measured on the smoke set), 48.8 GB peak. Loss 1.82 to 0.32,
cosine to the teacher +0.933 (run K: +0.917 at the same step count).

Fine bricks, 80 held-out patients, patient by patient:

| | Brick Dice | Average precision |
|---|---|---|
| Run K (192 wide, 2.7 M, 6,000 steps) | 0.200 [0.16, 0.25] | 0.375 [0.31, 0.44] |
| Run M (384 wide, 10.8 M, 6,000 steps) | 0.226 [0.18, 0.28] | 0.456 [0.39, 0.52] |
| V-JEPA 2.1, frozen | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |
| M minus K | +0.026 [+0.002, +0.051] | +0.081 [+0.053, +0.110] |
| M minus V-JEPA 2.1 | -0.035 [-0.069, -0.003] | -0.074 [-0.112, -0.037] |
| K minus V-JEPA 2.1 | -0.060 [-0.096, -0.025] | -0.155 [-0.199, -0.114] |

Fine-brick AUROC 0.976 [0.96, 0.99]; position 0.871.

Averaged back onto the token grid (bricks of 16 pixels), against run L
(384 wide with patches of 16, 6,000 steps) and the teacher:

| | Brick Dice | Average precision |
|---|---|---|
| Run L | 0.122 [0.09, 0.16] | 0.509 [0.42, 0.59] |
| Run M | 0.129 [0.09, 0.16] | 0.570 [0.49, 0.65] |
| V-JEPA 2.1, frozen | 0.153 [0.12, 0.19] | 0.636 [0.55, 0.71] |
| M minus L | +0.007 [-0.003, +0.019] | +0.061 [+0.016, +0.108] |
| M minus V-JEPA 2.1 | -0.024 [-0.042, -0.006] | -0.066 [-0.111, -0.025] |

Matching anatomy: 24.0 mm median, 59.5 % within 30 mm, rank correlation
+0.908 (run L: 24.0 mm, 61.8 %, +0.925). Clips with tumour 0.779
[0.73, 0.82] (run L: 0.834). Tokens 0.976 (run L: 0.968).

Reading, by the rule set before the run:

- Run M is better than run K on fine bricks: both intervals exclude
  zero, Dice by a little (+0.026, lower end +0.002) and average
  precision clearly (+0.081). Width and the fine grid add up.
- It is still behind the teacher in both measures on both grids. On
  fine bricks it reaches 0.87 of the teacher's Dice and 0.86 of its
  average precision; run K reached 0.77 and 0.71. About half the
  distance in average precision is closed, at four times the
  parameters of run K and 1/28 of the teacher's.
- Averaged back onto the token grid it is better than run L in average
  precision (+0.061) and not shown to differ in Dice.
- The clip-level probe is lower than run L's (0.779 against 0.834);
  that comparison was not set before the run and is only noted.
- Not a paired comparison set beforehand: run M at 6,000 steps reads
  0.226 and 0.456 where run K12 (192 wide, 12,000 steps) reads 0.212
  and 0.415. Run M12 against K12 is the comparison that was set.
- One seed.

Run M12 (12,000 steps) started at 06:28 and takes about ten hours at
this speed.

## 2026-12-26 · `score`: one scan through a saved encoder and a saved probe

No new result on held-out patients; the probe tables do not change.

- `probe --out dir` now also writes `dir/probe.txt`: the logistic fit on
  "MiniJepa3D, trained" on the encoder's own grid (mean, scale, weights,
  bias), the threshold that gave the best Dice on the training patients'
  sampled bricks, and a fingerprint (FNV-1a) of the encoder file.
- `score <folder of one CT> --mini encoder --probe dir/probe.txt
  [--out scores.tsv]` reads one stack, finds the lungs as `probe` does,
  encodes clips of 16 slices every 8, scores the bricks in the body in
  clips that overlap the lungs, and gives each brick the mean of its
  scores over the clips that hold it. Nothing is fitted, no contour is
  read, and a probe fitted on another encoder file is refused.

Checked with run K12 (2.7 M parameters, patches of 8):

- The probe log of the binary with the change is the log of
  2026-12-25 line for line, apart from loading time and the new line.
- LUNG1-368 (held out): the 5,402 bricks `score` writes are the 5,402
  places of `fine-token-scores.tsv`, and the largest difference to the
  mean of the probe's scores per place is 0.0001, the rounding of the
  table. A folder holding only the CT series gives the same lines as
  the patient folder with its segmentation beside it.
- 1.4 s in all (model 0.1 s, reading 131 slices 0.4 s, encoder and
  probe 0.9 s) and 2.1 GB at peak on an M2 Max with Metal, while run
  M12 trains on the same machine. The `probe` run over 415 patients
  peaks at 11.3 GB; training the 384-wide student on patches of 8 at
  48.8 GB.

What it is not: the probe's fine-brick Dice is 0.21 on average, 0 in 22
of the 80 held-out patients, and a brick is 31 x 31 x 6 mm. It says
where the probe leans towards tumour in scans like those of this
collection (radiotherapy planning CT of lung cancer, 3 mm slices, 512 x
512), not how large a tumour is, and not whether there is one: every
patient here has one. Research output on public data; not a medical
device, not for diagnosis.

## 2026-12-26 · Run M12: at 12,000 steps the wide fine student is level with V-JEPA 2.1 in fine-brick Dice, and still behind in average precision

Run M12 as set up on 2026-12-26: `distill --patch 8 --width 384`, 12,000
steps, seed 1, 10,795,392 parameters. 9 h 58 min, 48.8 GB peak. Loss
1.82 to 0.27, cosine to the teacher +0.948 (run M at 6,000 steps:
+0.933).

Fine bricks, 80 held-out patients, patient by patient:

| | Brick Dice | Average precision |
|---|---|---|
| Run K12 (192 wide, 2.7 M, 12,000 steps) | 0.212 [0.17, 0.26] | 0.415 [0.35, 0.48] |
| Run M12 (384 wide, 10.8 M, 12,000 steps) | 0.255 [0.21, 0.30] | 0.479 [0.41, 0.55] |
| V-JEPA 2.1, frozen | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |
| M12 minus K12 | +0.043 [+0.022, +0.065] | +0.064 [+0.037, +0.091] |
| M12 minus V-JEPA 2.1 | -0.006 [-0.029, +0.017] | -0.051 [-0.091, -0.012] |

Fine-brick AUROC 0.977 [0.96, 0.99].

Averaged back onto the token grid, against run L and the teacher:

| | Brick Dice | Average precision |
|---|---|---|
| Run L | 0.122 [0.09, 0.16] | 0.509 [0.42, 0.59] |
| Run M12 | 0.126 [0.09, 0.16] | 0.565 [0.48, 0.64] |
| V-JEPA 2.1, frozen | 0.153 [0.12, 0.19] | 0.636 [0.55, 0.71] |
| M12 minus L | +0.005 [-0.010, +0.020] | +0.056 [+0.015, +0.099] |
| M12 minus V-JEPA 2.1 | -0.027 [-0.046, -0.008] | -0.071 [-0.108, -0.036] |

Matching anatomy: 24.0 mm median, 59.9 % within 30 mm, rank correlation
+0.918. Clips with tumour 0.846 [0.81, 0.88]; tokens 0.974.

Reading, by the rule set before the run:

- Run M12 is better than run K12 on fine bricks in both measures; both
  intervals exclude zero.
- Against the teacher on fine bricks, Dice is not shown to differ
  (-0.006, interval from -0.029 to +0.017): the student is level there
  within about 0.03, which is not the same as equal. Average precision
  is still behind (-0.051, interval clear of zero): the teacher ranks
  the bricks better than the threshold alone shows.
- Averaged back onto the token grid it is behind the teacher in both
  measures, and ahead of run L in average precision only.
- Against run M (6,000 steps, not a comparison set beforehand): 0.226
  to 0.255 and 0.456 to 0.479.
- One seed. With 10.8 M parameters against about 300 M, on this
  collection and this probe; nothing here says the student would follow
  the teacher on another task.

## 2026-12-26 · `score` with run M12 against run K12: time and memory

No new result on held-out patients. `probe --out` was run again on run
M12 with the binary that writes `probe.txt`; its log is the log of the
run above line for line apart from timing (threshold 3.68).

`score` on four held-out scans (LUNG1-368, -353 and -403 with 131 to 134
slices, 15 clips each; LUNG1-350 with 104 slices, 12 clips), three runs
each, the same binary and settings, Metal on an M2 Max with nothing else
running. `/usr/bin/time -l`; the three runs agree to 0.1 s and 0.03 GB.

| | Run K12 | Run M12 |
|---|---|---|
| Parameters | 2.7 M (192 wide) | 10.8 M (384 wide) |
| Wall time, 131 to 134 slices | 1.0 s | 1.45 to 1.5 s |
| Wall time, 104 slices | 0.9 s | 1.25 s |
| of which: model / reading the scan / encoder and probe | 0.1 / 0.3 / 0.6 s | 0.2 / 0.3 / 0.9 s |
| Encoder and probe per clip | about 40 ms | about 60 ms |
| Maximum resident set size | 0.43 GB | 0.49 GB |
| Peak memory footprint (with the GPU's share) | 2.2 GB | 3.9 GB |
| Fine-brick Dice, 80 held-out patients | 0.212 | 0.255 |
| Fine-brick average precision | 0.415 | 0.479 |
| Held-out patients with Dice 0 | 22 | 16 |

- Run M12 goes through `score` without a change: for LUNG1-368 its
  5,402 bricks are the places of the probe's table and the largest
  difference in score is 0.0001, the rounding of the table.
- The times are printed to 0.1 s, so the per-clip figures are rough.
  The 1.4 s given for run K12 on 2026-12-26 was measured while run M12
  trained; alone it is 1.0 s.
- Four times the parameters cost half as much time again and 1.7 GB
  more at peak. Reading the scan is a third of the time for either.

## 2026-12-26 · Run M12b (a second seed of the 384-wide student on the fine grid), set up

No result on held-out patients yet.

Run M12 is one seed. Its gains over the 192-wide fine student and its
fine-brick Dice level with the teacher are tested with a second
initialisation.

Set before the run:

- Run M12b: run M12 with seed 2 and nothing else changed.
  `distill --patch 8 --width 384` (10,795,392 parameters; the layer from
  384 to 1024 is used in training only and not saved), the fine cache
  of V-JEPA 2.1 tokens for the 336 training patients (windows
  soft+lung+bone, no augmentation), batch 16, peak learning rate 5e-4
  with warm-up over a tenth of the steps and cosine decay to a tenth of
  the peak, 12,000 steps, the training binary of runs K to M12. About
  ten hours and 48.8 GB at peak.
- After it: `align` and `probe --out` on the 80 held-out patients, with
  the binary that also writes `probe.txt` (its tables were checked to
  be those of the training binary on runs K12 and M12). `paired` on
  fine bricks, Dice and average precision, patient by patient with
  intervals from resampling patients: M12b against K12b (seed 2, 192
  wide), against frozen V-JEPA 2.1, and against M12.
- Averaged back onto the token grid, as an observation and not a test:
  matching anatomy (median error, rank correlation), clips, tokens,
  brick Dice and average precision, with `paired` against the teacher
  and M12.

The reading, set now:

- The 384-wide fine student is called reliably better than the
  192-wide one only if M12b minus K12b excludes zero in both fine-brick
  Dice and fine-brick average precision, as M12 minus K12 did.
- "Level with V-JEPA 2.1 in fine-brick Dice in two seeds" is written
  only if the interval of M12b minus V-JEPA 2.1 in fine-brick Dice
  includes zero and the interval of M12b minus M12 in fine-brick Dice
  does not lie wholly below zero. Level means within the interval,
  about 0.03, not equal.
- Nothing is tuned on the held-out patients, and the numbers are
  written down as they come.

## 2026-12-27 · Run M12b: the second seed confirms the width gain and the fine-brick Dice level with V-JEPA 2.1; average precision stays behind

Run M12b as set up on 2026-12-26: run M12 with seed 2. 10 h 2 min,
48.8 GB peak. Loss 1.83 to 0.26, cosine to the teacher +0.951 (M12:
+0.948).

Fine bricks, 80 held-out patients, patient by patient:

| | Brick Dice | Average precision |
|---|---|---|
| Run K12b (192 wide, seed 2) | 0.221 [0.18, 0.27] | 0.411 [0.35, 0.48] |
| Run M12 (384 wide, seed 1) | 0.255 [0.21, 0.30] | 0.479 [0.41, 0.55] |
| Run M12b (384 wide, seed 2) | 0.248 [0.20, 0.30] | 0.495 [0.43, 0.57] |
| V-JEPA 2.1, frozen | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |
| M12b minus K12b | +0.027 [+0.006, +0.050] | +0.084 [+0.055, +0.112] |
| M12b minus V-JEPA 2.1 | -0.012 [-0.039, +0.017] | -0.035 [-0.067, -0.002] |
| M12b minus M12 | -0.006 [-0.025, +0.013] | +0.016 [-0.004, +0.037] |

Fine-brick AUROC 0.977 [0.96, 0.99].

Reading, by the rules set before the run:

- Width gain confirmed: M12b minus K12b excludes zero in both
  measures, as M12 minus K12 did. The 384-wide fine student is
  reliably better than the 192-wide one on fine bricks, in two seeds.
- Level with V-JEPA 2.1 in fine-brick Dice in two seeds: the interval
  of M12b minus V-JEPA 2.1 includes zero (-0.039 to +0.017), and M12b
  minus M12 does not lie below zero. Level means that a difference
  larger than about 0.03 to 0.04 is not there; it does not mean equal,
  and both seeds read below the teacher (-0.006, -0.012).
- In fine-brick average precision the teacher stays ahead in both
  seeds (-0.051 [-0.091, -0.012], -0.035 [-0.067, -0.002]): the gap is
  about a third of what the 192-wide student left (-0.115, -0.119), and
  in the second seed its interval ends just short of zero.
- The two seeds do not differ in either measure.

Averaged back onto the token grid, an observation and not a test:

| | M12 | M12b | V-JEPA 2.1 |
|---|---|---|---|
| Matching anatomy, median | 24.0 mm | 24.0 mm | |
| within 30 mm / rank correlation | 59.9 % / +0.918 | 60.5 % / +0.927 | |
| Clips with tumour | 0.846 | 0.845 [0.81, 0.87] | |
| Tokens | 0.974 | 0.977 [0.96, 0.99] | |
| Brick Dice | 0.126 | 0.141 [0.11, 0.18] | 0.153 |
| Brick average precision | 0.565 | 0.604 [0.52, 0.69] | 0.636 |

M12b minus M12 there: Dice +0.015 [+0.003, +0.028], average precision
+0.039 [+0.012, +0.065]. M12b minus V-JEPA 2.1: -0.012 [-0.027,
+0.003] and -0.032 [-0.075, +0.010]; M12 was behind in both (-0.027,
-0.071). So on the token grid the seeds differ, and whether the wide
fine student is behind the teacher there is not settled by two seeds.

What stands: a student of 10.8 M parameters, trained for ten hours on
336 patients to give V-JEPA 2.1's tokens, marks the tumour on the
teacher's grid with a Dice not shown to differ from the teacher's
(about 300 M parameters), in two seeds, and ranks the bricks a little
worse. On this collection, this split and this linear probe.

## 2026-12-27 · V-JEPA 2.1 at its own 384 pixels, and run M24 (24,000 steps), set up

No result on held-out patients yet. Two parts, one after the other,
never at the same time.

### Part A: frozen V-JEPA 2.1 at 384 pixels

Since 2026-12-22 the teacher's numbers carry the limit that this
ViT-L was trained at 384 pixels and is run here at 256.

What is new in the code, behind a flag that is off by default:

- `--vjepa-size 384` (`align`, `probe`): each slice is resampled from
  512 to 384 pixels with the bilinear resampling that makes the 256
  input, and a clip of 16 slices gives 8 x 24 x 24 = 4,608 tokens. The
  rotary positions stretch to the larger grid as in Meta's code; the
  port was checked against it at 8 x 384 x 384 on 2026-12-22.
- Pooling, fixed here before any held-out number: per layer the 24 x 24
  tokens are averaged by area onto the 16 x 16 fine bricks. A brick is
  1.5 tokens wide, so it takes one token whole and half of its
  neighbour in each direction, with weights 2/3 and 1/3. The token grid
  (8 x 8) is the 2 x 2 mean of those bricks as for every other encoder,
  which is the plain mean of the 3 x 3 tokens under each. The clip
  embedding for `align` is the mean of the bricks, which is the mean of
  all tokens. The probes, the bricks, the labels and the thresholds
  are those of the 256 run.
- Bricks on the encoder's own 24 x 24 grid are not scored: 512 pixels
  do not divide by 24, and the labels would need a new grid.
- `cache-teacher` refuses the flag; the cache and every student stay
  at 256.

Smoke check on Metal, before the run: a synthetic clip takes 2.1 s
(2.4 GB peak in the test); `align` on two real held-out patients, 60
clips, runs in 119 s with 5.0 GB at peak. From that, `align` on 80
patients is about 1.5 hours and `probe` on 415 about 4, under the
limits set for this part (12 hours, 70 GB).

Set before the run:

- `align` and `probe --out` with `--vjepa
  tmp/weights/vjepa2.1-vitl-384.safetensors --vjepa-windows
  soft+lung+bone --vjepa-size 384`, 336 training patients for the
  probe and 80 held out, beside the MiniJepa3D of the 256 run of
  2026-12-23 (its columns are not read).
- `paired` on fine bricks and on token-grid bricks, Dice and average
  precision: 384 against 256, and against runs M12 and M12b.
- 384 pixels is called better than 256 only if the interval of 384
  minus 256 excludes zero in fine-brick Dice or in fine-brick average
  precision. Two measures are looked at, so one of them clearing zero
  by a little is weaker than it reads.
- Not changed for 384: the students were trained on the teacher's
  tokens at 256. If 384 is better, the students are compared with a
  teacher they did not learn from, and that is said.

### Part B: run M24

- Run M12 with 24,000 steps and nothing else changed: `distill --patch
  8 --width 384` (10,795,392 parameters), the fine cache of V-JEPA 2.1
  tokens at 256 pixels for the 336 training patients, no augmentation,
  batch 16, peak learning rate 5e-4, warm-up over a tenth of the steps
  and cosine decay to a tenth of the peak over all 24,000, seed 1, the
  training binary of runs K to M12b. About 20 hours, 48.8 GB at peak.
- After it: `align`, `probe --out` on the 80 held-out patients;
  `paired` on fine bricks against M12 (seed 1, 12,000 steps), M12b,
  V-JEPA 2.1 at 256 and, if part A finished, at 384; on the token grid
  against M12 and the teacher as an observation; and the number of
  held-out patients with fine-brick Dice 0 (K12: 22, M12: 16).
- Longer training is called a help only if M24 minus M12 excludes zero
  in fine-brick average precision or fine-brick Dice.
- M24 is called level with V-JEPA 2.1 (256) in fine-brick average
  precision only if M24 minus V-JEPA 2.1 includes zero in both
  fine-brick Dice and fine-brick average precision. Level means within
  the interval.
- One seed. Nothing is tuned on the held-out patients, and the numbers
  are written down as they come.

## 2026-12-27 · V-JEPA 2.1 at 384 pixels: not shown to be better than at 256 on fine bricks

Part A as set up above, run once, nothing changed after the set-up.

Cost on Metal (M2 Max, nothing else running):

| | 256 pixels | 384 pixels |
|---|---|---|
| Tokens per clip | 8 x 16 x 16 = 2,048 | 8 x 24 x 24 = 4,608 |
| `probe`, features of 415 patients (5,661 clips) | 3,487 s, 0.62 s per clip | 11,899 s, 2.10 s per clip |
| `probe`, whole run | | 3 h 25 min, 16.6 GB peak |
| `align`, 80 patients | | 1 h 21 min, 11.7 GB peak |

Both far under the limits set for this part (12 hours, 70 GB).

Fine bricks, 80 held-out patients, patient by patient:

| | Brick Dice | Average precision |
|---|---|---|
| V-JEPA 2.1, 256 px | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] |
| V-JEPA 2.1, 384 px | 0.278 [0.23, 0.32] | 0.544 [0.47, 0.61] |
| 384 minus 256 | +0.018 [-0.001, +0.035] | +0.014 [-0.012, +0.037] |
| Run M12 minus 384 | -0.024 [-0.050, +0.001] | -0.065 [-0.104, -0.026] |
| Run M12b minus 384 | -0.030 [-0.060, +0.001] | -0.049 [-0.082, -0.014] |

Fine-brick AUROC 0.982 [0.97, 0.99] at 384. 256 is ahead in Dice in
25 of 80 patients and in average precision in 35 of 80; the rest are
384 ahead or equal.

Bricks on the token grid (8 x 8), an observation:

| | Brick Dice | Average precision (68 patients) |
|---|---|---|
| V-JEPA 2.1, 256 px | 0.153 [0.12, 0.19] | 0.636 [0.55, 0.71] |
| V-JEPA 2.1, 384 px | 0.156 [0.12, 0.19] | 0.663 [0.58, 0.74] |
| 384 minus 256 | +0.003 [-0.006, +0.013] | +0.027 [-0.002, +0.056] |
| Run M12 minus 384 | -0.030 [-0.051, -0.010] | -0.098 [-0.140, -0.057] |
| Run M12b minus 384 | -0.015 [-0.033, +0.002] | -0.059 [-0.106, -0.013] |

Matching anatomy (`align`, 80 held-out patients): median 30.0 mm at
both sizes, 50.2 % within 30 mm at both, rank correlation +0.831 at
384 against +0.815 at 256; in relative height 7.8 % against 8.1 %.
Clips with tumour 0.850 [0.82, 0.88]; tokens 0.980 [0.97, 0.99].

Reading, by the rule set before the run:

- 384 pixels is not called better than 256. Neither interval of 384
  minus 256 excludes zero on fine bricks: Dice +0.018 [-0.001,
  +0.035], average precision +0.014 [-0.012, +0.037].
- Every difference reads the same way, towards 384, and the Dice
  interval ends at -0.001. So "no difference" is not shown either: a
  gain of up to about 0.035 in Dice is within the interval, a loss is
  not. With 80 patients this stays open.
- For 3.4 times the time per clip. The teacher's numbers at 256 stay
  the reference for the students, which learned from the 256 tokens;
  the limit "trained at 384, run at 256" is now measured: at most a
  few hundredths on these measures.
- Against the 384 run the two wide students read as against the 256
  one: in fine-brick Dice the intervals include zero, but only just
  (ending at +0.001, both seeds 0.02 to 0.03 lower); in average
  precision they are behind.
- The 24 x 24 tokens were averaged onto 16 x 16 bricks. What 384 gives
  on its own finer grid is not measured here.

## 2026-12-28 · Run M24: twice the steps raise fine-brick average precision over the same seed at 12,000, but not over the other seed

Part B as set up on 2026-12-27, run once: run M12 with 24,000 steps,
seed 1. 19 h 28 min, 48.8 GB peak. Loss 1.82 to 0.24, cosine to the
teacher +0.958 (M12: +0.948, M12b: +0.951).

Fine bricks, 80 held-out patients, patient by patient:

| | Brick Dice | Average precision | Patients with Dice 0 |
|---|---|---|---|
| Run M12 (12,000 steps, seed 1) | 0.255 [0.21, 0.30] | 0.479 [0.41, 0.55] | 16 |
| Run M12b (12,000 steps, seed 2) | 0.248 [0.20, 0.30] | 0.495 [0.43, 0.57] | 22 |
| Run M24 (24,000 steps, seed 1) | 0.255 [0.21, 0.30] | 0.502 [0.43, 0.57] | 19 |
| V-JEPA 2.1, 256 px | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] | |
| V-JEPA 2.1, 384 px | 0.278 [0.23, 0.32] | 0.544 [0.47, 0.61] | |
| M24 minus M12 | +0.000 [-0.016, +0.015] | +0.024 [+0.004, +0.044] | |
| M24 minus M12b | +0.006 [-0.014, +0.024] | +0.007 [-0.014, +0.028] | |
| M24 minus V-JEPA 2.1, 256 px | -0.006 [-0.025, +0.014] | -0.028 [-0.058, +0.004] | |
| M24 minus V-JEPA 2.1, 384 px | -0.023 [-0.049, -0.000] | -0.042 [-0.071, -0.010] | |

Fine-brick AUROC 0.976 [0.96, 0.99]. Run K12 has 22 patients with
Dice 0.

Reading, by the rules set before the run:

- Longer training is called a help: M24 minus M12 excludes zero in
  fine-brick average precision (+0.024 [+0.004, +0.044]). Dice does
  not move (+0.000).
- M24 is called level with V-JEPA 2.1 at 256 pixels in fine-brick
  average precision: both intervals of M24 minus V-JEPA 2.1 include
  zero (Dice -0.025 to +0.014, average precision -0.058 to +0.004). It
  is the first student for which the average-precision interval does.
  Level means within the interval: M24 reads 0.03 lower, and a gap of
  up to 0.06 is not excluded.

What the rules do not say, and what weighs against reading much into
them:

- M24 does not differ from M12b, the other seed at half the steps
  (+0.006, +0.007, both intervals around zero). The gain of 24,000
  steps over seed 1 is as large as the difference between the two
  seeds at 12,000 (+0.016 in average precision). One seed of M24
  cannot tell the two apart; a second seed at 24,000 steps would.
- The number of patients with fine-brick Dice 0 is 16, 22 and 19 for
  M12, M12b and M24. It moves with the seed as much as with anything
  else, and the 16 of M12 against the 22 of K12, quoted on 2026-12-26,
  was not a gain of the wider student.
- Against the teacher at 384 pixels M24 is behind in both measures,
  with the Dice interval ending at zero. Part A did not show 384 to be
  better than 256, so this is the same teacher read a little higher,
  not a second finding.

Averaged back onto the token grid, an observation and not a test:

| | M12 | M24 | V-JEPA 2.1, 256 px |
|---|---|---|---|
| Matching anatomy, median | 24.0 mm | 24.0 mm | 30.0 mm |
| within 30 mm / rank correlation | 59.9 % / +0.918 | 60.3 % / +0.918 | 50.2 % / +0.815 |
| Clips with tumour | 0.846 | 0.848 [0.81, 0.88] | |
| Tokens | 0.974 | 0.974 [0.96, 0.99] | |
| Brick Dice | 0.126 | 0.141 [0.11, 0.18] | 0.153 |
| Brick average precision | 0.565 | 0.597 [0.51, 0.68] | 0.636 |

M24 minus M12 there: Dice +0.014 [+0.002, +0.028], average precision
+0.032 [+0.010, +0.056]. M24 minus V-JEPA 2.1: -0.012 [-0.023,
+0.001] and -0.039 [-0.079, +0.000]. M12b gave 0.141 and 0.604 there,
so here too M24 is where the second seed already was.

What stands: with 24,000 steps the 10.8 M student is not shown to
differ from its teacher (about 300 M parameters, at 256 pixels) in
fine-brick Dice or in average precision, and it reads a little lower
in both. Whether the extra ten hours bought that, or the seed did, is
open.

## 2026-12-28 · Run M24b (a second seed at 24,000 steps), set up

No result on held-out patients yet. Run M24 left open whether its
gain over M12 comes from the steps or from the seed.

- Run M24 with seed 2 and nothing else changed: `distill --patch 8
  --width 384`, 24,000 steps, the fine cache of V-JEPA 2.1 tokens at
  256 pixels, batch 16, peak learning rate 5e-4, warm-up over a tenth
  and cosine decay to a tenth of the peak, the training binary of runs
  K to M24. About 20 hours, 48.8 GB at peak.
- After it: `align`, `probe --out`; `paired` on fine bricks against
  M12b (the same seed at 12,000 steps), M24, M12 and V-JEPA 2.1 at 256
  and at 384 pixels; on the token grid against M12b and the teacher as
  an observation; the number of held-out patients with fine-brick
  Dice 0.
- The gain of longer training is called confirmed only if M24b minus
  M12b excludes zero in fine-brick average precision or fine-brick
  Dice, as M24 minus M12 did. If it does not, 24,000 steps are not
  shown to help and 12,000 stays the setting.
- The level with V-JEPA 2.1 (256) is called confirmed only if M24b
  minus V-JEPA 2.1 includes zero in both fine-brick measures.
- Nothing is tuned on the held-out patients; the numbers are written
  down as they come.

## 2026-12-29 · Run M24b: the second seed does not confirm that 24,000 steps help; 12,000 stays the setting

Run M24b as set up on 2026-12-28: run M24 with seed 2. 19 h 27 min,
48.7 GB peak. Loss 1.83 to 0.24, cosine to the teacher +0.959 (M24:
+0.958).

Fine bricks, 80 held-out patients, patient by patient:

| | Brick Dice | Average precision | Patients with Dice 0 |
|---|---|---|---|
| Run M12 (12,000 steps, seed 1) | 0.255 [0.21, 0.30] | 0.479 [0.41, 0.55] | 16 |
| Run M12b (12,000 steps, seed 2) | 0.248 [0.20, 0.30] | 0.495 [0.43, 0.57] | 22 |
| Run M24 (24,000 steps, seed 1) | 0.255 [0.21, 0.30] | 0.502 [0.43, 0.57] | 19 |
| Run M24b (24,000 steps, seed 2) | 0.246 [0.20, 0.29] | 0.483 [0.42, 0.55] | 21 |
| V-JEPA 2.1, 256 px | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] | |
| M24b minus M12b | -0.003 [-0.022, +0.015] | -0.012 [-0.029, +0.005] | |
| M24b minus M24 | -0.009 [-0.025, +0.008] | -0.019 [-0.038, -0.001] | |
| M24b minus M12 | -0.009 [-0.024, +0.006] | +0.005 [-0.015, +0.024] | |
| M24b minus V-JEPA 2.1, 256 px | -0.015 [-0.039, +0.009] | -0.047 [-0.078, -0.014] | |
| M24b minus V-JEPA 2.1, 384 px | -0.033 [-0.059, -0.006] | -0.061 [-0.091, -0.030] | |

Fine-brick AUROC 0.975 [0.96, 0.99].

Reading, by the rules set before the run:

- The gain of longer training is not confirmed: M24b minus M12b
  includes zero in both measures and reads below it (-0.003, -0.012).
  With seed 1 the doubled steps gave +0.024 in average precision, with
  seed 2 -0.012. 24,000 steps are not shown to help, and 12,000 stays
  the setting. The loss on the training clips went down the same in
  both seeds (0.26 to 0.24, cosine +0.95 to +0.96); on the held-out
  tumour bricks that bought nothing that two seeds agree on.
- The level with V-JEPA 2.1 in average precision is not confirmed:
  M24b is behind the teacher there (-0.047 [-0.078, -0.014]). In Dice
  the interval includes zero, as for every wide fine student.
- The two seeds at 24,000 steps differ in average precision (-0.019
  [-0.038, -0.001]). The spread between seeds, about 0.02, is the size
  of every difference among the four wide runs.

Over the four runs of the 384-wide fine student (two seeds, two
lengths), read together and not as a test: fine-brick Dice 0.246 to
0.255, average precision 0.479 to 0.502, 16 to 22 patients with Dice
0. Against V-JEPA 2.1 at 256 pixels: Dice -0.006 to -0.015 with every
interval including zero; average precision -0.028 to -0.051 with three
intervals of four excluding zero. So the student is level with its
teacher in Dice within about 0.04 and behind by about 0.04 in average
precision, and neither more steps nor another seed moves that.

Averaged back onto the token grid, an observation:

| | M12b | M24b | V-JEPA 2.1, 256 px |
|---|---|---|---|
| Matching anatomy, median | 24.0 mm | 24.0 mm | 30.0 mm |
| within 30 mm / rank correlation | 60.5 % / +0.927 | 60.7 % / +0.930 | 50.2 % / +0.815 |
| Clips with tumour | 0.845 | 0.844 [0.81, 0.87] | |
| Tokens | 0.977 | 0.973 [0.95, 0.99] | |
| Brick Dice | 0.141 | 0.129 [0.09, 0.17] | 0.153 |
| Brick average precision | 0.604 | 0.613 [0.53, 0.70] | 0.636 |

M24b minus M12b there: Dice -0.012 [-0.020, -0.003], average precision
+0.009 [-0.017, +0.041]. M24b minus V-JEPA 2.1: -0.024 [-0.040,
-0.007] and -0.024 [-0.068, +0.019].

The entry of 2026-12-28 called M24 level with the teacher in average
precision by its rule; with the second seed that reads as the better
of two seeds, not as the setting's result.

## 2026-12-29 · Run N12 (a deeper student: 9 blocks of 384), set up

No result on held-out patients yet. More steps did not help the
384-wide fine student (runs M24, M24b), so the next change is to the
student and not to the training: depth.

New in the code, off by default: `distill --blocks N` (6 if not
given). The number of blocks is written into the checkpoint as before
and read from it, so `align`, `probe`, `paired` and `score` take a
deeper encoder unchanged; checked with a 9-block encoder of 30 steps
in `align`.

Sized before the run, on the training clips only (30 to 40 steps, no
held-out number looked at):

| Blocks | Parameters | Time per step | Peak memory |
|---|---|---|---|
| 6 (runs M12 to M24b) | 10,795,392 | 2.9 s | 48.8 GB |
| 9 | 16,118,784 | 4.8 s | 66.5 GB |
| 12 | 21,442,176 | 6.3 s | 83.3 GB |

12 blocks do not leave room on a machine of 96 GB at batch 16, and a
smaller batch would change two things at once. So 9 blocks.

Set before the run:

- Run M12 with 9 blocks and nothing else changed: `distill --patch 8
  --width 384 --blocks 9`, 12,000 steps, the fine cache of V-JEPA 2.1
  tokens at 256 pixels, batch 16, peak learning rate 5e-4, warm-up over
  a tenth and cosine decay to a tenth of the peak, seed 1. About 16
  hours. The binary is new; `distill` differs from that of runs K to
  M24b only by the flag.
- After it: `align`, `probe --out`; `paired` on fine bricks against
  M12, M12b, V-JEPA 2.1 at 256 and at 384 pixels; on the token grid
  against M12, M12b and the teacher as an observation; the number of
  held-out patients with fine-brick Dice 0.
- From runs M12 to M24b: two seeds of one setting differ by about 0.02
  in fine-brick average precision, and a gain over one seed alone was
  not confirmed by the other. So the deeper student is called better
  only if N12 minus M12 and N12 minus M12b both exclude zero, in
  fine-brick average precision or both in fine-brick Dice. One
  measure of two is enough, which is the weaker part of the rule.
- If that holds, a second seed of N12 follows before it is quoted as
  the model's result. If it does not, depth at this width is not shown
  to help and the 6-block student stays.
- Nothing is tuned on the held-out patients; the numbers are written
  down as they come.

## 2026-12-29 · Run N12: 9 blocks are not shown to be better than 6

Run N12 as set up this morning: run M12 with 9 blocks (16,118,784
parameters), seed 1. 14 h 18 min, 66.5 GB peak. Loss 1.83 to 0.26,
cosine to the teacher +0.953 (M12: +0.948).

Fine bricks, 80 held-out patients, patient by patient:

| | Brick Dice | Average precision | Patients with Dice 0 |
|---|---|---|---|
| Run M12 (6 blocks, seed 1) | 0.255 [0.21, 0.30] | 0.479 [0.41, 0.55] | 16 |
| Run M12b (6 blocks, seed 2) | 0.248 [0.20, 0.30] | 0.495 [0.43, 0.57] | 22 |
| Run N12 (9 blocks, seed 1) | 0.256 [0.21, 0.30] | 0.504 [0.43, 0.58] | 20 |
| V-JEPA 2.1, 256 px | 0.261 [0.22, 0.30] | 0.530 [0.46, 0.60] | |
| N12 minus M12 | +0.001 [-0.015, +0.019] | +0.026 [+0.003, +0.050] | |
| N12 minus M12b | +0.008 [-0.011, +0.026] | +0.010 [-0.007, +0.027] | |
| N12 minus V-JEPA 2.1, 256 px | -0.005 [-0.028, +0.021] | -0.026 [-0.054, +0.005] | |
| N12 minus V-JEPA 2.1, 384 px | -0.022 [-0.050, +0.004] | -0.040 [-0.072, -0.005] | |

Fine-brick AUROC 0.976 [0.96, 0.99].

Reading, by the rule set before the run:

- The deeper student is not called better. It clears zero against M12
  in average precision (+0.026) and not against M12b (+0.010 [-0.007,
  +0.027]); the rule asked for both. The 6-block student stays.
- This is the picture of run M24: ahead of seed 1 at 12,000 steps by
  about 0.025 in average precision, level with seed 2. Without the
  second seed of M12, both would have been written down as gains.
- Against V-JEPA 2.1 at 256 pixels both intervals include zero, as for
  M24. Given what M24b did to that reading, it is not quoted as level.

On the token grid, an observation: Dice 0.135 [0.10, 0.17], average
precision 0.601 [0.52, 0.68]; N12 minus M12 +0.008 [+0.000, +0.018]
and +0.035 [+0.008, +0.062]; N12 minus M12b -0.006 [-0.019, +0.007]
and -0.004 [-0.022, +0.015]; N12 minus V-JEPA 2.1 -0.018 [-0.036,
-0.000] and -0.036 [-0.079, +0.004]. Matching anatomy 24.0 mm, 60.3 %
within 30 mm, rank correlation +0.920. Clips with tumour 0.841;
tokens 0.976.

Where this leaves the fine student. Five runs at 384 wide (two seeds
at 12,000 steps, two at 24,000, one with 9 blocks) lie between 0.246
and 0.256 in fine-brick Dice and between 0.479 and 0.504 in average
precision, and no change is ahead of both seeds of the plain setting.
With 80 held-out patients and a seed spread of about 0.02, differences
of this size cannot be told apart, and each further run compared on
the same 80 patients makes the next "gain" more likely to be chance.
The setting of run M12 is the result: 10.8 M parameters, 12,000
steps.

## 2026-12-30 · A second collection as a test: NSCLC Radiogenomics, set up

No result on the new patients yet. Everything so far was judged on 80
held-out patients of one collection (NSCLC-Radiomics, one hospital,
one protocol), and five student runs were compared on them. The
checkpoints of runs M12, M12b and K12 and the way their probes are
fitted are now frozen and judged on patients no run has seen.

### The collection, and why this one

Looked at in the IDC index (release 26.0.0), lung CT with tumour
outlines by people:

| Collection | Patients with CT and tumour outline | Licence | Taken? |
|---|---|---|---|
| NSCLC Radiogenomics (Stanford, Palo Alto VA) | 144 | CC BY 3.0 | yes |
| NSCLC-Radiomics-Interobserver1 | 21 | CC BY-NC 3.0 | no: same hospital as the training collection, few patients |
| RIDER Lung CT | 32 | CC BY 3.0 / 4.0 | no: few patients; a possible third set |
| LIDC-IDRI | about 1,000 | CC BY 3.0 | no: small nodules, another task |
| Lung-PET-CT-Dx, QIN Lung CT | | CC BY 4.0 | no: outlines by a model, partly corrected |

NSCLC Radiogenomics: Bakr et al., Scientific Data 2018, DOI
10.7937/K9/TCIA.2017.7hs46erv. 211 patients; 144 have a segmentation
of the tumour (96 "3D Slicer segmentation result", 48 "ePAD Generated
DSO"), drawn on one named CT series each. Those 144 segmentations and
the 144 CT series they name were fetched (20.4 GB, none failed); the
AI segmentations that IDC also holds for these patients (DOI
10.5281/zenodo.8345959) were not. Nothing of it is committed.

How it differs from the training collection, from the files alone:

- Slice step 0.625 to 2.5 mm (92 of 144 at 1.25 mm), against 3 mm.
- Pixels 0.59 to 0.98 mm, median 0.78, against about 0.98: the field
  of view is smaller and the body fills more of the image.
- Many reconstructions with sharp lung or bone kernels; scans made for
  diagnosis and surgery, not for planning radiotherapy.
- Outlines semi-automatic and edited by radiologists, of the primary
  tumour only, against GTV-1 drawn by radiation oncologists.
- Smaller tumours: in four pilot patients the best Dice any choice of
  whole fine bricks can reach is 0.26, against 0.52 on the held-out
  patients of the training collection (0.08 against 0.29 on the token
  grid). So Dice here is not on the scale of the numbers above.
- The segment labels are placeholders ("Heart", "Segmentation", coded
  "Physical Object / Heart", "upper arm"). The collection documents
  these files as the tumour, each has one segment, and that one
  segment is taken.

### What is new in the code

- `fetch --description`, `--doi`, `--referenced-by folder`: series by
  what they are, and the CT series that segmentations name.
- The segmentation reader takes a file whose frames do not name their
  segment when the file has one segment, and reads the coded meaning
  of a segment for the message when none is taken.
- `probe --test folder`: the probes are fitted on the training
  patients of the corpus exactly as before and judged on the patients
  of `folder`; the corpus's held-out patients are not read. For the
  test patients only: slices thinner than the corpus's 3 mm are
  averaged to 3 mm slabs (a slice partly inside a slab counts by the
  part; what is left at the end is dropped), tumour voxels are counted
  per slab and divided by the slices per slab, and a segmentation with
  one segment is the tumour. Nothing is resampled in plane: a scan is
  given as it would be given to `score`, 512 x 512 pixels to 128 x
  128. Without `--test` nothing changes; `cargo test` 61 passed.

The mechanics were checked on four pilot patients (R01-001 to
R01-004) with probes fitted on two training patients. Those four are
left out of the test, which leaves 140 folders.

### Set before the run

- Three runs of `probe --hold-out 80 --test`, probes fitted on the 336
  training patients, thresholds from them, nothing fitted or chosen
  on the new patients: run M12 together with frozen V-JEPA 2.1 (256
  pixels, three windows); run M12b; run K12. Then `paired` across the
  files.
- Read on fine bricks, Dice and average precision, intervals from
  resampling patients:
  1. Does the tumour signal carry over? Said only if M12 minus
     "position, mean and spread of HU" and M12b minus the same both
     exclude zero in average precision.
  2. Student against teacher on new patients. "Level" in a measure
     only if M12 minus V-JEPA 2.1 and M12b minus V-JEPA 2.1 both
     include zero; "behind" only if both exclude it; otherwise open.
  3. Does the wider student's gain carry over? Said only if M12 minus
     K12 and M12b minus K12 both exclude zero in the same measure.
- Known beforehand: the threshold is a score of probes fitted on
  another collection. If scores shift, Dice can fall to nothing while
  the ranking holds; average precision does not use the threshold and
  is the first measure here. Dice is reported as it comes and the
  threshold is not moved.
- The levels are given beside the ceiling and are not compared with
  the 80 held-out patients as if they were the same test.
- Patients that cannot be read are listed with the reason, not
  repaired after seeing results.
- One look. Whatever comes is written down; the new patients are then
  no longer unseen, and nothing is tuned on them afterwards.

## 2026-12-30 · On a second collection the student's tumour signal carries over, far below its teacher's, and the two seeds part

The test as set up this morning, run once. 139 of 140 patients of NSCLC
Radiogenomics read (R01-119: no stack with enough slices on a regular
grid). Probes and thresholds from the 336 training patients of
NSCLC-Radiomics; the thresholds printed are those of the earlier runs
(M12 3.68, M12b 4.17, K12 3.79), so these are the same probes. Run with
the teacher: 80 min, 36.8 GB peak; M12b 19 min; K12 13 min.

One number of the set-up was wrong: the ceiling. Over all 139 patients
the best Dice any choice of whole fine bricks can reach is 0.484
[0.46, 0.51], not the 0.26 of the four pilot patients (that is the
ceiling on the token grid: 0.260). On the held-out patients of the
training collection it is 0.518. So the fine-brick numbers of the two
collections are closer to one scale than was written.

Fine bricks, 139 patients of the second collection:

| | Parameters | AUROC | Brick Dice | Average precision | Patients with Dice 0 |
|---|---|---|---|---|---|
| Position, mean and spread of HU | | 0.737 | 0.005 | 0.008 | |
| Run K12 (192 wide) | 2.7 M | 0.925 | 0.069 [0.05, 0.10] | 0.130 [0.10, 0.16] | 111 |
| Run M12 (384 wide, seed 1) | 10.8 M | 0.941 | 0.126 [0.09, 0.16] | 0.188 [0.15, 0.23] | 89 |
| Run M12b (384 wide, seed 2) | 10.8 M | 0.920 | 0.047 [0.03, 0.07] | 0.116 [0.08, 0.15] | 114 |
| V-JEPA 2.1, frozen, 256 px | about 300 M | 0.967 | 0.208 [0.17, 0.24] | 0.348 [0.30, 0.40] | 57 |

The same encoders on the 80 held-out patients of the training
collection, from the entries above: K12 0.21 and 0.42, M12 0.255 and
0.479, M12b 0.248 and 0.495, V-JEPA 2.1 0.261 and 0.530.

Patient by patient:

| | Brick Dice | Average precision |
|---|---|---|
| M12 minus position and HU | +0.122 [+0.090, +0.155] | +0.180 [+0.143, +0.219] |
| M12b minus position and HU | +0.043 [+0.025, +0.065] | +0.108 [+0.079, +0.140] |
| V-JEPA 2.1 minus position and HU | +0.203 [+0.169, +0.239] | +0.340 [+0.294, +0.387] |
| M12 minus V-JEPA 2.1 | -0.082 [-0.110, -0.052] | -0.160 [-0.198, -0.122] |
| M12b minus V-JEPA 2.1 | -0.161 [-0.196, -0.127] | -0.232 [-0.273, -0.190] |
| M12 minus K12 | +0.057 [+0.035, +0.079] | +0.058 [+0.038, +0.077] |
| M12b minus K12 | -0.022 [-0.044, -0.000] | -0.014 [-0.038, +0.008] |
| M12 minus M12b | +0.079 [+0.053, +0.109] | +0.072 [+0.049, +0.098] |

Reading, by the three questions set before the run:

1. The tumour signal carries over. Both seeds are ahead of position
   and HU in average precision with intervals far from zero, and ahead
   in 136 and 131 of 139 patients. An encoder of 10.8 M parameters
   that saw 336 patients of one hospital ranks tumour bricks on
   another hospital's scans, with thinner slices, another field of
   view and other outlines, well above what place and density give.
2. The student is behind its teacher on the new patients, in both
   measures and both seeds: -0.16 and -0.23 in average precision. On
   the held-out patients of the training collection it was level in
   Dice and behind by about 0.04. The teacher keeps about two thirds
   of its average precision on the new collection (0.530 to 0.348);
   the student keeps about two fifths (0.479 to 0.188) and a quarter
   (0.495 to 0.116). "Level with V-JEPA 2.1 in Dice" holds for
   patients like the training patients and not beyond them.
3. The wider student's gain does not carry over: M12 is ahead of K12,
   M12b is not, and reads below it.

What was not asked beforehand and is the larger finding:

- The two seeds, which could not be told apart on the 80 held-out
  patients (-0.006 in Dice, +0.016 in average precision), differ here
  by 0.08 and 0.07 with intervals far from zero. Seed 2 is at the
  level of the student a quarter of its size. What a student does
  outside its training collection was not visible in any number
  measured inside it; five runs were compared there within a spread
  of 0.02 while this was open.
- Dice with the threshold carried over is 0 in 89 and 114 of 139
  patients for the students and in 57 for the teacher. As said before
  the run, the threshold is in the units of another collection; it
  was not moved.
- AUROC over bricks stays high (0.94, 0.92, against 0.97), because
  almost all bricks are not tumour here: 0 % positive, rounded. It
  does not show the gap; average precision does.

On the token grid (ceiling 0.260), an observation: M12 0.067 and
0.217, M12b 0.049 and 0.195, K12 0.053 and 0.180, V-JEPA 2.1 0.114 and
0.372; both seeds behind the teacher in both measures (-0.048, -0.156;
-0.066, -0.177). Clips with tumour: M12 0.705 [0.67, 0.74], V-JEPA 2.1
0.726 [0.69, 0.76].

Limits. The new collection differs in several ways at once (slice
thickness averaged to 3 mm, field of view, reconstruction kernels,
smaller tumours, other outlines), and this test does not say which of
them costs the student more than the teacher. The teacher's own probe
was fitted on the same 336 patients, so the gap is in the encoders
and not in the labels. The outlines' labels are placeholders and were
taken as the tumour on the collection's word; positive bricks have
the density of tissue (mean -248 HU against -511 over training and
test patients), which fits. These 139 patients are now seen: a change
made after this entry cannot be judged on them as on new patients.

## 2026-12-30 · Runs P12 and P12b (the student distilled on two collections, judged on a third), set up

No result yet. The last entry found that the student falls far behind
its teacher on another hospital's scans and that two seeds part there.
The student had seen the teacher's tokens for 336 patients of one
hospital only. This asks one thing: does the same student, taught on
the scans of two collections, do better on a third?

### What is new in the code

- `cache-teacher --also folder` and `distill --also folder`: the
  patients of a second folder train along with the corpus's training
  patients. None of them is held out. Their slices are averaged to the
  corpus's slice step (3 mm) exactly as `probe --test` does for a test
  patient; a patient whose grid is not the corpus's, or that cannot be
  brought to 3 mm, is named and left out. Without `--also` nothing
  changes. Tried on two training patients plus four of the second
  collection: cache of 78 clips, four steps of `distill`, loss falling.

### The third collection: RIDER Lung CT

- 32 patients with lung cancer, each scanned twice within minutes
  (Zhao et al. 2009; CT: CC BY 4.0, DOI 10.7937/k9/tcia.2015.u1x8a5nr).
  Tumour outlines by people for test and retest scan (Wee, Aerts et
  al. 2020, "RIDER-LungCT-Seg"; CC BY 3.0, DOI
  10.7937/tcia.2020.jit9grk8) exist for 30 patients' first scan.
- Fetched: those 30 segmentations of the first scan and the 30 CT
  series they name (7,245 files, 3.8 GB, none failed). The second
  scans are not used: they are the same patients. The segmentations by
  algorithms of the QIN challenge that IDC also holds are not used.
  Nothing of it is committed.
- From the files: all 30 at 512 x 512 and 1.25 mm slice step; pixels
  0.51 to 0.91 mm, median 0.67 (training collection about 0.98,
  second collection median 0.78). So the body fills still more of the
  image than in the second collection.
- Reading was checked on all 30 with a probe fitted on two training
  patients and a four-step checkpoint, with only the lines about
  loading shown: 30 of 30 read, 29 with tumour in a clip that overlaps
  the lungs. No score of that check was looked at, and none could mean
  anything.

### Set before the runs

- Teacher cache: the 336 files of `tmp/vjepa21-cache-fine` as they
  are, plus frozen V-JEPA 2.1 (256 pixels, three windows) on every
  patient of NSCLC Radiogenomics that can be read (144 folders; the
  139 judged in the last entry and the four pilots are all training
  patients now), `--fine`, clips every 8 slabs.
- Run P12: `distill --hold-out 80 --also` that folder, `--patch 8
  --width 384 --steps 12000 --batch 16 --seed 1 --windows
  soft+lung+bone`. Everything as run M12 but the training patients.
  Clips are drawn as before, each cached clip alike, so the second
  collection is about a quarter of what the student sees. The number
  of steps stays 12,000: more patients, the same amount of training.
- Run P12b: the same with `--seed 2`, straight after. The last entry
  showed that one seed says little on new patients.
- Judged on the 30 RIDER patients with `probe --hold-out 80 --test`:
  probes fitted on the 336 training patients of NSCLC-Radiomics only,
  thresholds from them, as in the last entry; nothing fitted or chosen
  on RIDER. Runs: P12 with frozen V-JEPA 2.1; P12b; M12; M12b. Then
  `paired`.
- Read on fine bricks, average precision first (the threshold is
  from another collection, as said before), Dice as it comes:
  1. Does teaching on two collections help on a third? Said only if
     each of P12 and P12b is above each of M12 and M12b with the
     interval excluding zero. If some of the four differences exclude
     zero and some do not: open, and said so.
  2. The gap to the teacher on RIDER, for all four students, as
     differences with intervals. "Closed" is not said unless both P12
     and P12b minus V-JEPA 2.1 include zero.
  3. At home: P12 and P12b on the 80 held-out patients of
     NSCLC-Radiomics against M12 and M12b. A cost is said only if
     each new run is below each old one with zero excluded.
- Known beforehand: 30 patients give wide intervals. If nothing
  excludes zero, that is "not shown on 30 patients", not "no effect".
- A gain could come from more patients or from a second kind of scan;
  this run does not tell them apart. It also does not say whether the
  gain, if any, reaches a fourth collection.
- NSCLC Radiogenomics is training data from here on and cannot test
  P12. RIDER is looked at once, with these four students; after that
  its 30 patients are seen.
- Patients that cannot be read are listed with the reason, not
  repaired after seeing results.

Added 2026-12-31, 12:40, while the RIDER test runs and before any of
its numbers were read: one more reading, asked for from outside.

  4. Seed spread on RIDER: P12 minus P12b beside M12 minus M12b, on
     fine bricks, in average precision, as paired differences with
     intervals. "The seeds of the two-collection student lie closer"
     is said only if M12 minus M12b excludes zero and P12 minus P12b
     includes it. Two seeds each is a thin basis for a statement
     about spread: this is a description, not a test.

## 2026-12-31 · Runs P12 and P12b: taught on two collections, the student is far better on a third, in both seeds; still behind the teacher there

The runs and the test as set up yesterday, RIDER looked at once.

Cache: 6,239 clips of 479 patients (336 as before, 143 of NSCLC
Radiogenomics; R01-119 cannot be read), 26.2 GB, the 143 encoded in
20 min. P12 (seed 1): 12,000 steps in 9 h 44 min, 54.3 GB peak, loss
0.286, cosine to the teacher +0.944. P12b (seed 2): 9 h 44 min, loss
0.292, +0.942. (M12 ended at a lower loss on its 336 patients; the
second collection is harder to copy.) RIDER with the teacher: 70 min,
15.3 GB. The thresholds printed for M12 and M12b on RIDER are 3.68
and 4.17 as in every earlier run: the same probes.

RIDER: 30 folders read, 29 patients with tumour in a clip that
overlaps the lungs, and those 29 are the patients below. The best
Dice any choice of whole fine bricks can reach is 0.759 [0.67, 0.85]:
larger tumours than in the other two collections (0.518 and 0.484),
so levels are not to be set beside theirs.

### Fine bricks, 29 patients of RIDER, nothing fitted on them

| | AUROC | Dice | Average precision | Patients with Dice 0 |
|---|---|---|---|---|
| Position, mean and spread of HU | 0.763 | 0.015 | 0.019 | |
| M12 (one collection, seed 1) | 0.924 | 0.160 | 0.186 | 17 |
| M12b (one collection, seed 2) | 0.868 | 0.020 | 0.103 | 26 |
| P12 (two collections, seed 1) | 0.962 | 0.237 | 0.373 | 13 |
| P12b (two collections, seed 2) | 0.959 | 0.236 | 0.346 | 13 |
| V-JEPA 2.1, frozen | 0.972 | 0.290 | 0.419 | 11 |

Paired, first minus second:

| | Dice | Average precision |
|---|---|---|
| P12 − M12 | +0.077 [+0.010, +0.144] | +0.186 [+0.104, +0.279] |
| P12 − M12b | +0.217 [+0.120, +0.323] | +0.270 [+0.175, +0.373] |
| P12b − M12 | +0.076 [+0.014, +0.144] | +0.160 [+0.081, +0.253] |
| P12b − M12b | +0.216 [+0.120, +0.325] | +0.243 [+0.153, +0.344] |
| P12 − V-JEPA 2.1 | −0.053 [−0.118, +0.002] | −0.046 [−0.087, −0.010] |
| P12b − V-JEPA 2.1 | −0.054 [−0.119, +0.010] | −0.073 [−0.124, −0.027] |
| M12 − V-JEPA 2.1 | −0.130 [−0.209, −0.053] | −0.233 [−0.329, −0.139] |
| M12b − V-JEPA 2.1 | −0.270 [−0.390, −0.161] | −0.316 [−0.424, −0.216] |
| P12 − P12b | +0.001 [−0.030, +0.035] | +0.027 [+0.002, +0.055] |
| M12 − M12b | +0.140 [+0.069, +0.225] | +0.083 [+0.044, +0.131] |

Token grid (coarse bricks), Dice and average precision: M12 0.124 and
0.222, M12b 0.061 and 0.182, P12 0.167 and 0.385, P12b 0.155 and
0.344, V-JEPA 2.1 0.239 and 0.470. The four differences new minus old
exclude zero in average precision (+0.12 to +0.20); in Dice two of
four do. Both new runs are behind the teacher in both measures.

### By the readings set beforehand

1. Does teaching on two collections help on a third? Yes: each of P12
   and P12b is above each of M12 and M12b in average precision with
   zero excluded, and in Dice as well. The gain is +0.16 to +0.27 in
   average precision, about a doubling or more.
2. The gap to the teacher is not closed. In average precision both
   new runs are behind with zero excluded (−0.05 and −0.07); in Dice
   both intervals include zero. The gap is a seventh to a third of what
   it was for M12 and M12b (−0.23 and −0.32).
3. At home, the 80 held-out patients of NSCLC-Radiomics, fine bricks:
   P12 0.252 and 0.505, P12b 0.250 and 0.519, against M12 0.255 and
   0.479, M12b 0.248 and 0.495. No cost. In average precision three
   of the four differences are above zero with zero excluded (P12b −
   M12 +0.040 [+0.015, +0.067], P12b − M12b +0.024 [+0.001, +0.047],
   P12 − M12 +0.027 [+0.005, +0.049]; P12 − M12b +0.010 [−0.008,
   +0.028]); Dice does not move. Token grid: 0.140 and 0.619, 0.133
   and 0.632. Slab matching: 24.0 mm both, rank correlation +0.918
   and +0.923.
4. Seed spread: M12 − M12b excludes zero (+0.083); P12 − P12b does
   too, narrowly (+0.027 [+0.002, +0.055]). So by the rule written
   down "the seeds lie closer" is not said. As a description: the
   spread is a third of what it was in average precision, and nothing
   in Dice (0.001 against 0.140).

### What this does and does not say

- It says that the weakness found on the second collection was for a
  good part a matter of what the student had been shown, and that 143
  more patients of another kind repair much of it on a third kind.
- It does not say whether more patients or another kind of scan did
  it: 479 against 336 patients, and two hospitals' protocols against
  one, changed together.
- RIDER is like the second collection in what set that one apart from
  the first: thin slices, small field of view, scans for diagnosis.
  A collection unlike both might show less.
- 29 patients, one look. Those patients are now seen.
- The probe is still fitted on the first collection only, for student
  and teacher alike. Whether a probe fitted on two collections moves
  the numbers further is not tried.
- The teacher itself goes from 0.53 at home to 0.35 and 0.42 on the
  other two collections, on tasks that are not on one scale. The
  student's target stays the teacher.

The setting from here on is P12's: the same student, taught on both
collections.

## 2026-12-31 · The probe fitted on two collections, judged on a fourth (NLSTSeg), set up

No result yet. Runs P12 and P12b showed that the student taught on two
collections is far better on a third. The linear probe that turns
tokens into a tumour score was fitted on the first collection only in
every test so far, for student and teacher alike. This asks: is that
probe part of what breaks on other hospitals' scans?

### The fourth collection: NLSTSeg

Looked for with `fetch --survey` (new: every IDC collection with chest
CT and segmentations or structure sets for the same patients; 65
lines in release 26.0.0). Outlines of lung tumours by people, not yet
used here:

| Collection | Patients | Outlines | Licence | Taken? |
|---|---|---|---|---|
| NLST with NLSTSeg | 601 (596 with the CT in the index) | DICOM SEG, lesions outlined by experts | CC BY 4.0 | yes |
| 4D-Lung | 20 | RTSTRUCT, GTV by one physician | CC BY 3.0 | no: 20 patients, needs a structure-set reader; a possible fifth |
| LIDC-IDRI | 875 | SEG, nodules by up to four readers | CC BY 3.0 | no: nodules, mostly not cancer |
| Lung-PET-CT-Dx, QIN Lung CT, ACRIN, TCGA, CPTAC lung | | by models | CC BY 4.0 | no |

NLSTSeg: Chen et al., Scientific Data 12, 1475 (2025); in DICOM by
Krishnaswamy, Clunie, Fedorov, DOI 10.5281/zenodo.17362624; scans
from the National Lung Screening Trial, DOI 10.7937/tcia.hmq8-j677.

How it differs from all three collections so far, from the index and
the segmentation files alone:

- Low-dose screening scans of people without symptoms, from many
  sites and four makers (GE 324, Siemens 187, Toshiba 43, Philips 42
  of 596). RIDER, like the second collection, is full-dose diagnostic
  CT; the first is planning CT.
- Slice thickness 2.5 mm (295), 2 mm (223), 1 to 1.3 mm (50), 3.2 mm
  (26). RIDER: all 1.25 mm.
- Lesions found by screening: small. Segment labels are "Lesion N -
  Tumor - lobe" and, in some files, "Lesion N - Nodule - lobe".

### Set before the runs

- Fetched: the 601 segmentations (250 MB, done, to read their labels)
  and the 596 CT series they name (56 GB). Not committed.
- New in the code: `probe --also folder`: the probe is fitted on the
  corpus's training patients and the patients of that folder, their
  slices averaged to 3 mm as elsewhere; cross-validation over whole
  patients of both; threshold from both. A segment whose label holds
  "tumor" is tumour (checked: no label of the first collection holds
  it, so nothing changes there; the thresholds printed must stay 3.68
  and 4.17 for M12 and M12b).
- Segments labelled "Nodule" are not tumour and are not positives; a
  file whose only segment is a nodule gives no tumour and the patient
  is listed as skipped.
- Probe A: fitted on the 336 training patients of NSCLC-Radiomics, as
  always. Probe B: on those and the 143 of NSCLC Radiogenomics. Both
  for P12, for P12b and for frozen V-JEPA 2.1 (256 pixels, three
  windows): the teacher's probe is refitted exactly as the students'.
- Judged on every NLSTSeg patient that can be read, with `probe
  --test`, nothing fitted or chosen there. Fine bricks, average
  precision first, Dice as it comes, intervals from resampling
  patients, differences paired.
  1. Does the two-collection probe help on a fourth collection? Per
     encoder, B minus A. For the student said only if it excludes
     zero in both seeds; for the teacher on its own difference.
  2. Student against teacher under probe A and under probe B, both
     seeds. "Level" only if both include zero, "behind" only if both
     exclude it, otherwise open.
  3. At home: B minus A on the 80 held-out patients, per encoder. A
     cost is said only if zero is excluded below.
  4. Again the question of the last entry, on a collection unlike the
     second: P12 and P12b against M12 and M12b under probe A. Said
     to hold only if each new run is above each old one with zero
     excluded.
  5. As a description: P12 minus P12b under each probe.
- RIDER under probe B is reported beside its numbers under probe A
  and marked as seen: a description, not a test.
- Known beforehand:
  - A fine brick is about 22 x 22 x 6 mm and counts as tumour when 5 %
    full, about 140 cubic mm. A lesion under about 12 mm that falls
    across several bricks may fill none. Such patients have no
    average precision and drop out; how many is reported, and the
    rule is not changed after the look.
  - Scans of 3.2 mm are within the 10 % the loader allows and are
    taken as 3 mm; thinner ones are averaged.
  - Reading is checked beforehand on all patients with a throw-away
    probe and only the lines about loading shown, as for RIDER.
  - Probe B has seen thin-slice scans averaged to 3 mm; probe A has
    not. If B helps, that may be why; it is not separated here.
- One look. The NLSTSeg patients are then seen.

## 2027-01-01 · The probe fitted on two collections nearly doubles average precision on a fourth (NLSTSeg), for student and teacher alike; the student stays behind the teacher

Fourteen `probe` runs, one at a time, 16 hours (each run with the
teacher about 3 h 10 min on NLSTSeg, each student run about 52 min).
One look, after the queue had ended. Nothing was changed after the
reading check.

### Who was judged

- 601 folders with a segmentation. 575 read; 574 have tumour in a
  clip that overlaps the lungs and are judged.
- Skipped, 26: 16 with no stack with enough slices on a regular grid,
  5 with no CT series in the index, 5 whose only segments are
  "Nodule".
- Of the 574, 34 have no fine brick filled to 5 % and so no average
  precision: 540 patients in that measure. On the token grid (coarse
  bricks) 224 drop out, 350 remain. They stay in Dice, where they
  count as they come.
- The lesions are small: the best Dice any choice of whole fine bricks
  can reach is 0.337 [0.32, 0.35], against 0.518 at home and 0.759 on
  RIDER. Dice is low for that reason in every row below.
- The thresholds of M12 and M12b are 3.68 and 4.17 as before: the new
  label rule changed nothing on the first collection.

### NLSTSeg, fine bricks

Probe A is fitted on the 336 training patients of NSCLC-Radiomics,
probe B on those and the 143 of NSCLC Radiogenomics.

| Encoder | Taught on | Probe | AUROC | Dice | Average precision |
|---|---|---|---|---|---|
| M12 | one collection | A | 0.921 | 0.027 | 0.092 |
| M12b | one collection | A | 0.890 | 0.016 | 0.069 |
| P12 | two | A | 0.958 | 0.048 | 0.245 |
| P12b | two | A | 0.966 | 0.061 | 0.266 |
| V-JEPA 2.1 | (frozen) | A | 0.972 | 0.089 | 0.318 |
| P12 | two | B | 0.973 | 0.110 | 0.449 |
| P12b | two | B | 0.977 | 0.110 | 0.491 |
| V-JEPA 2.1 | (frozen) | B | 0.981 | 0.124 | 0.525 |

Position alone and position with density: average precision 0.005.

### By the readings set beforehand

1. Does the two-collection probe help on a fourth collection? Yes,
   for every encoder and by the same amount. B minus A in average
   precision: P12 +0.204 [+0.182, +0.226], P12b +0.225 [+0.201,
   +0.250], V-JEPA 2.1 +0.207 [+0.185, +0.230]; B is ahead in 471, 477
   and 472 of 540 patients. In Dice +0.062, +0.049 and +0.036, zero
   excluded in all three. Token grid: +0.207, +0.195, +0.191 in
   average precision.
2. Student against teacher: behind under both probes, in both seeds.
   Average precision under A: −0.073 [−0.095, −0.050] and −0.052
   [−0.074, −0.030]; under B: −0.077 [−0.101, −0.052] and −0.034
   [−0.059, −0.010]. Dice under A −0.041 and −0.028, under B −0.014
   [−0.025, −0.003] and −0.015 [−0.025, −0.004]. The better probe does
   not close the gap and does not widen it.
3. At home, the 80 held-out patients, B minus A: no cost. Average
   precision P12 +0.016 [+0.000, +0.033], P12b +0.008 [−0.002,
   +0.018], V-JEPA 2.1 +0.024 [+0.010, +0.040]; Dice +0.004, +0.002,
   −0.001, all including zero. Under probe B at home: P12 0.256 and
   0.521, P12b 0.252 and 0.527, V-JEPA 2.1 0.259 and 0.554; student
   minus teacher in average precision −0.034 [−0.061, −0.005] and
   −0.028 [−0.054, +0.000], in Dice −0.003 and −0.007 with zero
   included.
4. Two collections against one for the student, now on a collection
   unlike the second: holds. Under probe A each of P12 and P12b is
   above each of M12 and M12b in average precision with zero excluded:
   +0.153 [+0.132, +0.175], +0.176 [+0.154, +0.200], +0.174 [+0.154,
   +0.196], +0.197 [+0.175, +0.220]; in Dice +0.020 to +0.045, zero
   excluded. About three times the average precision of the
   one-collection student.
5. As a description, P12 minus P12b: under A −0.021 [−0.034, −0.007]
   in average precision and −0.013 in Dice; under B −0.042 [−0.059,
   −0.026] and 0.000. With 540 patients a difference of 0.02 between
   seeds is told apart from zero; it is a quarter to a half of the gap
   to the teacher.

### RIDER under probe B (seen before: a description, not a test)

Fine bricks, Dice and average precision, 29 patients: P12 0.290 and
0.431 (probe A: 0.237 and 0.373), P12b 0.250 and 0.389 (0.236 and
0.346), V-JEPA 2.1 0.320 and 0.481 (0.290 and 0.419). B minus A in
average precision: +0.058 [+0.012, +0.114], +0.043 [−0.011, +0.100],
+0.062 [+0.020, +0.113]. The same direction, a quarter of the size
seen on NLSTSeg.

### What this does and does not say

- The probe was a large part of what broke on other hospitals' scans,
  as large as what the student had been shown: on NLSTSeg the step
  from one to two collections in teaching is +0.15 to +0.20, the step
  from one to two collections in the probe another +0.20 to +0.22.
  And it broke for the teacher just as much, so earlier entries that
  read a fall on a foreign collection as the encoder's weakness
  overstated it.
- It does not say why probe B is better. It has seen 143 more
  patients, a second hospital, thin slices averaged to 3 mm and
  smaller tumours, all at once.
- The student's distance to the teacher is not a matter of the probe.
  It is −0.03 to −0.08 in average precision on every collection
  looked at so far, at home included, under either probe.
- Numbers are low in absolute terms. Average precision 0.45 to 0.49
  for a brick-wise score on screening lesions, Dice 0.11 of a ceiling
  of 0.34: a measure of what the tokens hold, not a detector.
- One look at 574 patients. They are now seen.

The setting from here on: the student taught on both collections
(P12), the probe fitted on both (`probe --also`).

## 2027-01-01 · Runs Q12 and Q12b (the student taught on 600 more scans without outlines), set up

No result yet. The aim from here: a student that is level with its
teacher or ahead of it, at a thirtieth of the size. It is behind by
0.03 to 0.08 in average precision on every collection so far.

Why this step and not another. Teaching needs scans, not outlines.
The one change that has moved the student against the teacher was a
second collection of scans in teaching (P12: the gap on RIDER from
−0.23 and −0.32 to −0.05 and −0.07, and +0.01 to +0.04 at home).
Twice the steps (M24), a deeper student (N12) and augmentation (Run I)
did not. So: more scans, of another kind again.

### Set before the runs

- Scans: 600 CT series of the National Lung Screening Trial (CC BY
  4.0, DOI 10.7937/tcia.hmq8-j677), one per patient, the first 600
  patients by identifier that are not among the 601 of NLSTSeg
  (`fetch nlst --count 600 --not-in samples/idc/nlst`, new), each
  patient's series with the most slices. 50 GB, not committed. From
  the index: GE 292, Siemens 206, Philips 58, Toshiba 44; 2.5 mm 292,
  2 mm 250, 3.2 mm 58; sharp and soft kernels mixed. No outline of
  them exists here and none is used.
- New in the code: `--also` takes several folders, separated by
  commas. Nothing else.
- Q12 (seed 1) and Q12b (seed 2): P12's setting to the letter
  (`distill --patch 8 --width 384 --steps 12000 --batch 16 --windows
  soft+lung+bone`, 10,795,392 parameters, teacher V-JEPA 2.1 at 256
  pixels), with `--also` naming both NSCLC Radiogenomics and the new
  folder: about 1,080 training patients in place of 479. The teacher's
  tokens for the 479 are the cached ones; those of the new scans are
  added. Scans that cannot be read are listed and left out; nothing is
  repaired.
- Judged with the probe fitted on two collections (`probe --also`),
  as set in the last entry, against the numbers of that entry:
  - at home, the 80 held-out patients of NSCLC-Radiomics;
  - RIDER, 29 patients (seen);
  - NLSTSeg, 574 patients (seen; none of them is taught on, but their
    kind of scan now is, so this is no longer a foreign collection
    for Q12 and is read as such).
- Fine bricks, average precision first, Dice as it comes, differences
  paired, intervals from resampling patients.
  1. Do the scans help? Per set: each of Q12 and Q12b above each of
     P12 and P12b with zero excluded. Otherwise not said.
  2. Against the teacher, per set: "level" if both seeds include
     zero, "behind" or "ahead" only if both exclude it on the same
     side, otherwise open.
  3. A cost at home is said only if zero is excluded below.
- Known beforehand: 12,000 steps of 16 clips pass over 479 patients
  about 31 times and over 1,080 about 14 times. A higher training
  loss is expected and says nothing. Whether more steps then help is
  a later question and is asked only if reading 1 holds somewhere.
- If reading 1 holds nowhere: the next change is the student's input
  at 256 pixels in place of 128 (the teacher sees 256), on P12's
  data.
- Also measured, as a description: seconds per clip and memory of
  student and teacher on this machine, since "smaller" has a number
  and "faster" does not yet.

## 2027-01-02 · Runs Q12 and Q12b: 579 more scans without outlines are not shown to help

Two runs of 12,000 steps, 10 h 11 min and 9 h 57 min, 67 GB peak. Of
the 600 new scans 579 could be read (21: no stack with enough slices
on a regular grid); 1,058 training patients, 13,287 clips. Final loss
0.311 in both seeds (P12: 0.286 and 0.292; expected, each scan is
seen less than half as often), cosine to the teacher +0.936 and
+0.937. Slab matching at home: 24.0 mm both, rank correlation +0.907
and +0.913. One look, after the queue had ended.

Fine bricks, the probe fitted on two collections, Dice and average
precision:

| | Home (80) | RIDER (29, seen) | NLSTSeg (574, seen) |
|---|---|---|---|
| P12 | 0.256, 0.521 | 0.290, 0.431 | 0.110, 0.449 |
| P12b | 0.252, 0.527 | 0.250, 0.389 | 0.110, 0.491 |
| Q12 | 0.258, 0.533 | 0.308, 0.410 | 0.108, 0.489 |
| Q12b | 0.242, 0.504 | 0.304, 0.426 | 0.103, 0.492 |
| V-JEPA 2.1 | 0.259, 0.554 | 0.320, 0.481 | 0.124, 0.525 |

### By the readings set beforehand

1. Do the scans help? Not said, on any set. In average precision:
   - Home: the four differences are +0.012, +0.007, −0.017, −0.023,
     all including zero.
   - RIDER: −0.021, +0.021, −0.005, +0.037, all including zero. (In
     Dice both new runs are above P12b, +0.058 and +0.054 with zero
     excluded, and not above P12.)
   - NLSTSeg: both new runs are above P12 (+0.040 [+0.022, +0.059],
     +0.043 [+0.023, +0.063]) and level with P12b (−0.002, +0.001).
     The two new seeds lie together (0.489 and 0.492) where the old
     ones lay apart (0.449 and 0.491): the scans of this kind brought
     the weaker seed up to the better one and the better one no
     further.
2. Against the teacher:
   - Home: open in average precision (Q12 −0.021 [−0.053, +0.014],
     Q12b −0.050 [−0.085, −0.015]); level in Dice (−0.001, −0.017,
     both including zero).
   - RIDER: open in average precision (−0.071 [−0.127, −0.024],
     −0.055 [−0.118, +0.005]); level in Dice (−0.012, −0.016).
   - NLSTSeg: behind, both seeds, both measures (average precision
     −0.036 [−0.059, −0.014] and −0.033 [−0.057, −0.009]; Dice −0.016
     and −0.022).
3. A cost at home: not on fine bricks. On the token grid Q12b is
   below both old runs in average precision with zero just excluded
   (−0.023 [−0.050, −0.000], −0.032 [−0.068, −0.004]); Q12 is not.

### What this does and does not say

- More scans of a third kind, at the same number of steps, do not
  move the student towards the teacher. The step from one collection
  to two did; the step from two to three does not. What was missing
  after P12 is not variety of scans.
- It does not say what more steps on the 1,058 patients would do.
  That question was tied to reading 1 holding somewhere, and it does
  not, so it is not asked.
- The distance to the teacher stays where it was: about −0.03 to
  −0.07 in average precision, Dice level except on the small lesions
  of NLSTSeg.

The setting stays P12's (two collections). As written beforehand, the
next change is the student's input at 256 pixels in place of 128, on
P12's data.

## 2027-01-02 · Runs R12 and R12b (the student sees 256 pixels, as the teacher does), set up

No result yet. The change named beforehand in the entry on Q12. The
student has always seen slices of 128 pixels and been asked to give
the tokens of a teacher that saw 256. What the teacher takes from
detail the student cannot see, the student cannot copy.

### Set before the runs

- New in the code: `distill --image 256`. With `--patch 16` the token
  grid is the same 8 x 16 x 16, so the teacher's cached tokens, the
  probes and every command stay as they are; only the first layer
  grows (1,536 values per patch in place of 384): 11,237,760
  parameters against 10,795,392. The size is kept in the checkpoint,
  as it always was; `align`, `probe` and `score` read it from there
  (checked on a four-step checkpoint). At more than 128 pixels the
  training slices are held as 16-bit floats, or they would not fit
  beside the model; at 128 nothing changes.
- R12 (seed 1) and R12b (seed 2): P12's setting to the letter, on
  P12's data (two collections, 479 patients, the cache of P12), with
  `--image 256 --patch 16` in place of `--patch 8`.
- Judged as Q12 was: the probe fitted on two collections, fine
  bricks, average precision first, on the 80 held-out patients at
  home, on RIDER (29) and on NLSTSeg (574), against P12, P12b and the
  teacher, differences paired. NLSTSeg is a foreign collection for
  these runs, as it was for P12.
  1. Does the sharper input help? Per set: each of R12 and R12b above
     each of P12 and P12b with zero excluded. Otherwise not said.
  2. Against the teacher, per set: "level" if both seeds include
     zero, "behind" or "ahead" only if both exclude it on the same
     side, otherwise open.
  3. A cost at home is said only if zero is excluded below.
- Known beforehand:
  - Two things change together and are not separated: the pixels the
    student sees, and a first layer four times as large.
  - RIDER and NLSTSeg have been looked at before, now for a third
    setting. Nothing is chosen on them; they are no longer a first
    look.
  - If small lesions are where detail counts, NLSTSeg is where a gain
    should show first.
- The description of seconds per clip and memory, announced with Q12,
  is put off: quality comes first, and it is measured once the
  setting is settled.
