# Portrait demo

## Explore the four included heads

From the repository root, use Python 3.10–3.12 in a fresh virtual environment.

```bash
python -m pip install -r requirements-gradio.txt
python app.py --preview-only
```

Visit [127.0.0.1:7860](http://127.0.0.1:7860). A portrait selection loads a saved result. Drag the point cloud to rotate, scroll to zoom and double-click to reset. The 3DGS tab requires WebGL 2. It displays a copy with a viewer-specific coordinate system and scale. Downloads preserve the original values. See [example provenance](../examples/README.md) for the source filenames and the matching FLAME identities.

The **Preset · Fitted teeth** label identifies the four saved heads with [manually fitted teeth](../examples/README.md#dental-refinement). Their motion, turntable, still and Gaussian downloads include the fitted teeth. New avatars use [automatic refinement](#teeth-refinement).

The server listens on loopback and disables public sharing. Use `--port 7861` to select another port. Use `--examples path/to/parent` to browse your own trusted demo folders, one subdirectory per avatar. The viewer copies finished media into a temporary cache. Logs, checkpoints, source metadata and intermediate tensors stay outside that cache.

## Generate a new head

Generation uses the Linux [inference stack and assets](setup.md), [Pixel3DMM](pixel3dmm.md), a C++17 compiler, FFmpeg and exactly one visible CUDA device. Set `PIXEL3DMM_ROOT` and `PIXEL3DMM_PYTHON` as described in the fitting guide. The default motion and FLAME assets must be present even when you supply a new photo. Use the main Python 3.10 environment for the commands below.

```bash
python -m pip install -r requirements-demo.txt
python scripts/check_assets.py
python demo.py --image examples/076_FREE/portrait.png --output outputs/first
```

The command above treats the first preset as a new image. To view the original result with its supplied identity, select the preset in the gallery. For your own image, run `python demo.py --image photo.jpg`. The default destination is `outputs/photo/` and the internal case name is `portrait`. Use `--output` to choose a new folder and `--case` to change the internal name. Existing outputs are protected. Use `--fast` only on the [tested H100 stack](setup.md#h100-fast-path). Both modes keep the fixed 1,000-token prompt and automatic height rollback.

To submit the same job from your browser, install the GUI dependencies **in the inference environment** and start the app.

```bash
python -m pip install -c requirements.txt -r requirements-gradio.txt
python app.py
```

Upload a photo and click **Generate avatar**. Jobs run one at a time under `outputs/gradio/job-*/avatar/`. The app switches to preview mode if it cannot see exactly one GPU. Opening an example only loads its media. Selecting **Generate avatar** starts a new run, including when the input came from the gallery. The GUI accepts `--fast`, `--frames` and `--output-root`.

## Teeth refinement

Both `demo.py --image` and `demo.py --from-run` enable teeth refinement by default. The fit uses the FLAME shape and Gaussians bound to the teeth to position two procedural dental arches. This requires no retraining. The arches approximate a smile and cannot recover the person's actual teeth.

Pass `--no-teeth` to either command to keep the original mouth. In Gradio, uncheck **Refine teeth** before generating or launch `python app.py --no-teeth` to start with it unchecked. This setting leaves saved presets unchanged.

Check `dental_refinement` in `demo.json` for the outcome. `auto` means the exported Gaussian PLY, still and videos include the fitted teeth. `skipped` means there was too little evidence for a reliable fit, with the reason in `dental_reason`. `off` means you disabled refinement. The `points` count covers the original AR points and `gaussians` counts the final splats.

## Choose a foreground

Use a single, roughly frontal adult head with visible facial features, some margin around the hair and a simple background. Use a JPEG or PNG up to 32 megapixels and 8,192 pixels on either side. The GUI limits uploads to 32 MB. The demo applies EXIF orientation before checking mask dimensions.

- **Opaque RGB or RGBA.** MODNet estimates a soft matte on CPU. Inspect `mask.png` around hair, ears, glasses, chin and shoulders.
- **PNG with transparency.** The existing alpha channel supplies the matte. The exported RGB preview composites it over white.
- **Custom mask.** Supply `--mask my-mask.png` with an opaque source. Use an aligned, single-channel 8-bit PNG with white foreground and black background. Gray values preserve soft edges.

All three routes supply an RGBA image to Pixel3DMM, AR and the Gaussian decoder. The lower-level [inference CLI](inference.md) preserves the earlier RGB workflow in which an external mask applies only to the decoder. A different matte can change the fit and generation. MODNet is an optional replacement for the unavailable original matting checkpoint.

### First use and offline operation

On the first automatic cutout, the demo downloads the pinned [MODNet ONNX file](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx) to `~/.cache/avatarpointillist/modnet.onnx`. Portrait processing stays local. Every load verifies SHA256 `07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9`.

For a disconnected machine, pre-position this file and set `AP_MODNET_PATH` to its absolute path. Set `HF_HUB_OFFLINE=1` to prevent the fallback download. Missing or invalid weights stop the job. A supplied mask or PNG alpha skips MODNet entirely. The other model assets and the fitting environment require [separate setup](setup.md).

## Inspect, export and replay

The terminal reports progress and `inference.log` captures the fitting, generation and decoding logs. Study the profile, mouth and clothing boundaries in motion before accepting a result. The model infers unseen surfaces. Fine hair, teeth and shoulders can be soft or incomplete.

| Output | Meaning |
| --- | --- |
| `portrait.png`, `mask.png`, `cutout.png` | Oriented RGB portrait, matte and actual RGBA input. The local cutout is excluded from the ZIP. |
| `flame_mesh.obj` | Subdivided canonical FLAME conditioning surface, without texture |
| `point_cloud.ply` | XYZ positions in generation order, including the fixed prefix |
| `gaussian_avatar.ply` | Static degree-zero 3DGS head with log scales, opacity logits and scalar-first rotations |
| `preview.png`, `rotation.mp4` | Frontal view and 180 frames sweeping between −60° and +60° |
| `animation.mp4` | Expression, jaw, eye and head motion using the original FLAME replay path |
| `demo.json`, `avatar.zip` | Checksums and a bundle of eight public files plus the checksum record |

The ZIP includes your portrait, mask and fitted geometry. Review these before sharing. Keep the original `run/` directory, its source paths and weights to animate the head again. A static PLY omits the bindings and deformation data.

The default motion fits 973 frames of reference ARKit controls to FLAME. Both videos are 640×640 at 30 fps. The underlying decoder's two tracked poses and 16 cameras serve a separate [multiview check](inference.md#decode-and-inspect). Use `--frames 60` for a two-second expression preview. This limit leaves geometry generation and the orbit unchanged. Use `--controls path/to/fit.npz` for [other trusted FLAME parameters](inference.md#replay).

To retry just the export or change the replay length after both stages have finished, use a new destination and the same case ID. This checks the original inputs and receipts, then runs the CPU renderer.

```bash
python demo.py --from-run outputs/first/run --case portrait --frames 60 --output outputs/short
```

Only re-export trusted local runs. Legacy point dictionaries and FLAME assets use Python object deserialization. For an interrupted decoder, see [staged inference](inference.md#run-in-stages).
