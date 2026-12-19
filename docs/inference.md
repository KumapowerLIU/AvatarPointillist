# Generate and drive a head

For a single JPEG or PNG, start with [the portrait demo](demo.md). It supplies the same soft foreground to all stages. The commands below describe the lower-level `inference.py` interface with explicit source and motion inputs.

Start with [the environment and model layout](setup.md). Run from the project root. Use trusted local model and data files. Some historical formats require Python object deserialization. Use a fresh output directory for a new experiment and keep the input paths immutable.

## Source and motion

- By default, `--identity pixel3dmm` [fits FLAME from the portrait](pixel3dmm.md) before AR, even if the source folder contains an older fit. The fitter runs in a separate process on the same GPU. Find `portrait.png`, `canonical_flame_param.npz`, `fit.mp4` and `identity.json` under `<output>/identity/<case>/`.
- To reuse a tracked identity or a previous Pixel3DMM fit, pass `--identity provided` with the portrait next to its `canonical_flame_param.npz`. The archive must contain a finite floating-point `shape` array of shape `(300,)` for the same person.
- For decoding, use an RGB PNG and an aligned 8-bit grayscale PNG of the same size with white foreground. Alternatively use an RGBA PNG and omit `--mask`. Inspect hair, ears and chin coverage. An estimated mask can change appearance. AR alone reads the source image without an external mask.
- The motion directory contains `transforms.json` and per-time FLAME archives. Repeat exactly 16 distinct cameras in the same order per pose. Each frame includes `flame_param_path`, `camera_index`, `h`, `w`, `fl_x`, `fl_y`, `cx`, `cy` and a 4×4 `transform_matrix`. Each pose has a leading singleton dimension and widths 100 for `expr`, 6 for `eyes_pose` and 3 each for `rotation`, `neck_pose`, `jaw_pose` and `translation`.
- The default case ID is the source folder name. Set `--case` explicitly if several heads share one source folder. Keep the same case ID for all stages.

## Run in stages

The [quick start](../README.md#run-one-head) runs both stages. For separate processes, keep the original `--image`, `--case` and `--output` unchanged. Decoding reuses the portrait and identity from AR and needs no Pixel3DMM installation. This example uses the demo's tracked identity on one allocated GPU.

```bash
run=outputs/demo
image=toy_data/infer_img/076_FREE/00026_10.png
mask=data/masks/076_FREE.png
motion=toy_data/motion_demo/076_FREE

python inference.py --identity provided --image "$image" --mask "$mask" --motion "$motion" --output "$run" --check
python inference.py --stage ar --identity provided --image "$image" --output "$run"
python inference.py --stage decode --image "$image" --mask "$mask" --motion "$motion" --output "$run"
python inference.py --stage verify --case 076_FREE --output "$run"
```

`--check` inspects requested inputs and paths on CPU without fitting a face. Model loading is checked during execution. For trained weights, supply `--ar-weights path/to/checkpoint_1.pth` to generation and `--decoder-weights path/to/step-00000001` to decoding. The latter directory contains `model.safetensors`. Stage-specific examples assume the reference checkpoints.

### Geometry

AR conditions on the DINOv2 image and ShapeVAE geometry. The fixed prompt is four BOS tokens followed by 996 entries from `sequence_mean_floor.npy`. Every four subsequent tokens describe XYZ and the bound face. The prefix remains in the output. Sampling uses seed 0, greedy FP32, a 9,600-token window and up to 120,000 new tokens. A valid early stop can yield fewer points.

Height rollback is **enabled by default**. It reconsiders a large vertical jump in the early part of generation and keeps predictors and cached history aligned with the accepted tokens. For a controlled comparison, pass `--no-height-rollback` during AR in a fresh run. The lower-level `--legacy_gt_prefix` option requires ground truth and is outside this recipe.

Add `--fast` to generation on the [tested H100 stack](ar_speed.md). Incompatible kernels and cache discrepancies are errors. The portable entry point uses the standard implementation unless explicitly accelerated.

Inspect `ar/<case>/generation.json` and `<case>-ar.json`. The latter locks the exported tensors and the conditioning image and shape by digest. A full-length run generates 30,249 points and 120,999 FP32 predictor rows. The decoder skips three leading feature rows and consumes four per point. For other lengths the same rule gives `4N+3` rows.

### Decode and inspect

The reference configuration keeps AR predictors, face binding, normalized joint attention, offset limit 0.2, stable interpolation and Gaussian rotation. It applies the validated camera, crop and display transforms and leaves optional shoulder removal disabled. Check `decoder/<case>/diagnostics/` for the strict checkpoint audit, resolved configuration and intermediate Gaussians.

By default, `inference.py` applies [training-free teeth refinement](verification.md#check-teeth-refinement) to multiview renders. It estimates the placement of procedural teeth from the FLAME shape and Gaussians bound to the teeth. If the fit lacks sufficient support, it keeps the original mouth. Check `decoder/<case>/decoder-complete.json` for the outcome and any reason for skipping. The AR outputs and `diagnostics/canonical_gaussian_000.npz` stay unchanged. Pass `--no-teeth` to the full run or the `--stage decode` command to disable refinement.

Use `--stage verify` for the two-pose reference demo. It checks all 16 views and the grid and writes `review/<case>/contact.png`, `orbit.mp4` and a media receipt. The orbit repeats cameras at the first pose. Inspect the portrait, both timesteps and side views for plausible color and geometry. A completed encoding alone cannot establish likeness or motion quality.

Keep successful stages. To retry a failed decoder, preserve its partial directory elsewhere and rerun only `--stage decode`. If verification or copying fails, reuse the original videos. Leave the AR source paths and receipts in place.

## Replay

Use the CPU reference driver with a C++ compiler and the same decoder checkpoint available at the recorded path.

```bash
python scripts/drive_flame.py --run outputs/demo --case 076_FREE
```

Replay starts from the original canonical Gaussians and enables automatic teeth refinement independently of the multiview run. Add `--no-teeth` to `scripts/drive_flame.py` to replay the original mouth.

By default the driver fits the supplied ARKit clip in `toy_data/flame/flame_assets/` using `pred_expression.json` and `flame_arkit_bs.npy`. It writes `fit.npz` and a 30 fps, 640×640 video under `motion/076_FREE/`. To reuse controls with another identity, pass `--controls path/to/fit.npz`. For a short preview use `--frames 30 --out outputs/short-preview`. Output directories must be new.

A custom controls archive contains one row per frame with the same six FLAME fields and widths listed above. This driver preserves the original pre-offset interpolation and canonical Gaussian rotations. It is a separate rendering path from the corrected multiview decoder. It does not track raw video.
