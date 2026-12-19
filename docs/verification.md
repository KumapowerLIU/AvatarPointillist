# Release verification

Run checks from the repository root in a provisioned [environment](setup.md). Keep generated files and local test subjects out of the release archive.

## Reproduce the checks

1. Verify the reference assets and run the unit and integration suite. Supplying the asset root enables the CPU test of the real conditioning stack. Check the summary for skipped tests.
2. Exercise [two synthetic identities](data_preparation.md#restart-and-verify) in a fresh data root. Confirm optimizer progress, finite outputs, disjoint splits and strict checkpoint reloads.
3. For a geometry regression, keep the portrait, identity, checkpoints, seed, window, precision and rollback policy fixed. Compare **all** tokens and predictor features. A shortened prefix test cannot cover full-window behavior.
4. For a decoder regression, lock the AR export, masks, poses and camera metadata. Compare Gaussian arrays before rendering, then the raw float frames, decoded video frames and container hashes. Encoder versions can change container bytes. Diagnose differences first at the earliest divergent intermediate stage.
5. Inspect the [contact sheet and motion](inference.md) for identity, color, silhouettes, teeth and motion artifacts. A matched reference can have visible flaws.

```bash
python scripts/check_assets.py
AP_AR_ASSET_ROOT="$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 \
  python -m unittest discover -s tests -v

python scripts/compare_ar_speed.py outputs/baseline/ar/076_FREE outputs/demo/ar/076_FREE
python inference.py --stage verify --case 076_FREE --output outputs/demo
```

Run the comparison after generating the two example runs. For the optional SM90 kernel, use [the attention and cache checks](ar_speed.md) on the target machine.

### Check teeth refinement

The automatic fit estimates two dental arches from the FLAME shape and the Gaussians bound to the teeth. The result approximates a smile and may differ from the subject’s actual teeth.

To isolate the effect of automatic refinement, export the same completed run twice with identical motion controls. The commands below reuse the AR points and canonical decoder output on CPU.

```bash
python demo.py --from-run outputs/demo --case 076_FREE --output outputs/teeth-auto
python demo.py --from-run outputs/demo --case 076_FREE --no-teeth --output outputs/teeth-off
```

Check both `demo.json` files. Expect identical `point_cloud.ply` hashes and `dental_refinement` values of `auto` and `off`. If the first result says `skipped`, read `dental_reason` before comparing frames. For an applied fit, inspect the same open-mouth and closed-mouth frames for lip intersections, jaw motion and color.

For Studio_01, the automatic CPU re-export kept all 30,249 AR points and produced 33,373 Gaussians. We decoded 973 motion frames and 180 turntable frames. With refinement off, the preview, Gaussian PLY and turntable matched the earlier export byte for byte. We also replayed 16 cameras at two poses using the saved decoder output, FLAME skinning and the CPU rasterizer. This check did not exercise the CUDA rasterizer. The fitted teeth can look unusually uniform.

## Validation on the reference stack

The reference and portrait demo measurements below predate automatic teeth refinement. To reproduce the original mouth, use `--no-teeth` with `inference.py`, `scripts/drive_flame.py` and `demo.py`. These measurements used a provisioned Linux environment and one H100. Full runs, training subjects and numerical reference arrays are kept separately. The counts describe those checks only.

| Check | Coverage | Result |
| --- | --- | --- |
| CPU suite | Supplied reference assets, small optimizer and resume tests, corruption checks, window, prefix, rollback and portrait identity selection | 121 passed |
| Data preparation | Two synthetic tracked identities, two fitting iterations each, one held out | Both fits and both indexes validated |
| AR update | Full-size network initialized for training, one optimizer update, 16 new tokens per subject for the export | Reloaded checkpoint produced 253 points per subject including the prefix |
| Decoder update | Full model initialized from the reference weights, one side view, 56-pixel source, 64-pixel render, LPIPS disabled | Loss 0.3000862, gradient norm 0.0370700, validation loss 0.2830401. Strict inference reload accepted all 1,137 tensors |
| Full fast AR | One identity regenerated through the 9,600-token window with rollback enabled | 121,000 tokens matched and 120,999 FP32 predictor rows were bitwise identical, with 30,249 points |
| Multiview | Three identities including two with reused geometry, 16 views and two poses each | Raw and canonical Gaussians, all 96 floating-point frames and all 51 original MP4s matched the previous run |
| CPU FLAME replay | One identity, fitted controls and 973 frames at 30 fps | The control archive and video matched the previous run |

The portrait routing tests use a simulated fitter. A separate CPU preflight checked a single photo and the Pixel3DMM weights. The full AR and decoder comparisons above reuse supplied identities.

The training exercise proves an update and file compatibility under the stated conditions. It does not evaluate convergence, a full-resolution training schedule, perceptual-loss training, multi-GPU scaling or a clean installation. The inference comparisons use the **existing** reference weights. Some soft mouth details and irregular clothing boundaries remain in the reference. A fresh portrait, environment or checkpoint needs its own evaluation.

## Portrait demo validation

The demo suite adds 21 checks covering foreground handling, offline weights, archive contents, the CPU renderer, PLY coordinates and viewer staging. The combined suite passed 142 tests on the provisioned reference system. The following full-pipeline measurements used a separate synthetic portrait and existing model weights.

| Check | Observed result |
| --- | --- |
| Studio_01 from an opaque RGB portrait | MODNet matte and a new 800-step Pixel3DMM fit. The mean 68-landmark reprojection error on the 256-pixel crop was 3.00 px. This measures 2D alignment. |
| AR on one H100 with `--fast` | 1,000 prompt tokens, 120,000 new tokens, 30,249 points and features of shape `[1,120999,1024]`. Rollback was enabled and did not trigger. |
| Gaussian decoding | All 16 camera videos and the grid decoded at both poses. The largest per-frame mean absolute error of an encoded view relative to raw RGB was 0.76 on a 0–255 scale. |
| Timings of that invocation | AR took 1,052 s. Fitting, AR and decoding together took 1,393 s. The complete job including CPU rendering and packaging took about 25 min 16 s. Cache state, compiler and hardware affect elapsed time. |
| Avatar exports | Verified the 20,424 mesh vertices and 40,576 faces, both PLY layouts, archive contents and SHA256 values. Decoded all 180 orbit frames and 973 expression frames at 640×640, 30 fps. |
| Reuse | Re-exported the same run with 30 motion frames on CPU. Mask, frontal preview, OBJ, both PLY files and orbit were byte-identical. Passing the saved mask to the input stage reproduced the original RGBA input exactly. |
| Local viewer | Exercised all four example selections, interactive points, Gaussian views and original-file downloads in Chrome. Tested upload transport with a stubbed callback. The GPU run used the CLI shared with the UI. |

On Studio_01 the shirt breaks up below the neck, particularly at oblique angles. This is more pronounced than in the earlier run with a supplied mask. The matte and conditioning path changed together, so this comparison does not isolate the cause. Teeth and inner-mouth details remain soft. Inspect the full videos before drawing quality conclusions.


### Preset gallery

The README and Gradio show `076_FREE`, `097_EMO-3`, `148_EMO-1` and `Studio_04` in that order. The first three presets use their supplied FLAME identities. Studio_04 uses an identity fitted from 64 landmarks. These examples do not measure automatic matting or fitting accuracy.

We retained the input portraits, masks, 30,249 ordered AR points and original FLAME motion controls. The four saved presets use manually fitted dental arches. Their motion clips, turntables, previews and Gaussian PLY files share the same fit, recorded as `manual_fit` in `demo.json`. We checked the Gaussian PLY attributes against the refined heads and verified each 973-frame motion clip against its approved render by SHA256. We decoded all 180 orbit frames and 973 motion frames per head. The six-second README loop uses motion frames 793–972. Teeth can look uniform and clothing below the neck can fragment.
