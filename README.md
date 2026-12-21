# dicom-jepa

DICOM volumes into JEPA encoders, in Rust. No Python anywhere: DICOM is read
with [dicom-rs](https://github.com/Enet4/dicom-rs), tensors run on
[Burn](https://burn.dev) (Metal, Vulkan/DX12/WebGPU, or CPU).

Status: a smoke test. It proves the path from a DICOM study to an embedding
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

## Run it

```sh
scripts/fetch-weights.sh          # 1.3 GB into tmp/weights/, not committed
cargo run --release -- volume path/to/study
cargo run --release -- embed  path/to/study --map tmp/zsim.png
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

## Licence

MIT or Apache-2.0, at your option.
