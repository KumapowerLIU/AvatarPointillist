# Example portraits

The [local viewer](../docs/demo.md) opens these four saved results in the same order as the README animation. The first three portraits come from `toy_data/infer_img/`. Studio_04 is a synthetic portrait from the long-hair test.

| Case | Source | Motion | Camera sweep |
| --- | --- | --- | --- |
| [076_FREE](076_FREE/portrait.png) | `076_FREE/00026_10.png` | [Play](076_FREE/animation.mp4) | [Play](076_FREE/rotation.mp4) |
| [097_EMO-3](097_EMO-3/portrait.png) | `097_EMO-3/00000_10.png` | [Play](097_EMO-3/animation.mp4) | [Play](097_EMO-3/rotation.mp4) |
| [148_EMO-1](148_EMO-1/portrait.png) | `148_EMO-1/00004_08.png` | [Play](148_EMO-1/animation.mp4) | [Play](148_EMO-1/rotation.mp4) |
| [Studio_04](Studio_04/portrait.png) | Synthetic portrait | [Play](Studio_04/animation.mp4) | [Play](Studio_04/rotation.mp4) |

The three project presets used their supplied `canonical_flame_param.npz` files. Studio_04 used a FLAME identity fitted from 64 facial landmarks. The masks were estimated from the light background in the original validation runs. All four heads share the same 30 fps reference expression sequence fitted to FLAME. Each turntable sweeps between −60° and +60° around the canonical Gaussians.

Each folder contains the input, mask, frontal preview, two videos, ordered XYZ points, Gaussian PLY and a SHA256 manifest. FLAME parameters, fitted OBJ files, model weights and intermediate tensors are separate. Review the [asset notices](../THIRD_PARTY.md) and the permissions for the portraits before sharing.

Clicking a preset loads the saved result. Running `demo.py --image` or clicking **Generate avatar** fits a new identity with Pixel3DMM and may produce different geometry. The [tracked example](../README.md#more-inference-options) shows how to supply a known identity.

## Dental refinement

For these four presets, we fitted a pair of parametric dental arches to each head after decoding. We adjusted their placement, width and shading by hand. The upper teeth move with the head and the lower teeth follow the jaw. The teeth approximate a plausible smile and may differ from the subject’s actual teeth.

The motion clip, turntable, still and Gaussian PLY use the same refined avatar. The original point cloud retains its 30,249 AR points in generation order. In `demo.json`, `points` counts the AR points and `gaussians` counts the final splats, including the added teeth. All four presets record `dental_refinement` as `manual_fit`.

New uploads use [automatic teeth refinement](../docs/demo.md#teeth-refinement) by default. Regenerating a preset estimates a fresh fit and may differ from the saved result. Use `--no-teeth` or uncheck **Refine teeth** to disable the automatic fit.

## Rebuild the README animation

Install Pillow, NumPy and imageio-ffmpeg in the [inference environment](../docs/setup.md). From the repository root, run the following command.

```bash
python scripts/build_teaser.py examples/076_FREE examples/097_EMO-3 examples/148_EMO-1 examples/Studio_04 \
  --start 793 --gif assets/demo.gif --mp4 outputs/teaser.mp4
```

The builder verifies the input checksums. It shows the ordered points in accelerated playback with depth coloring, a full camera sweep and reference motion frames 793–972.
