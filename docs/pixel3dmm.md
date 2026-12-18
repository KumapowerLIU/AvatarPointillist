# Single-image FLAME fitting with Pixel3DMM

By default, `inference.py` uses [Pixel3DMM](https://arxiv.org/abs/2505.00615) to predict dense UV coordinates and surface normals. We use those predictions to fit AvatarPointillist's FLAME 2023 model with an explicit jaw. The adapter uses the generic FLAME loader with our existing identity basis and disables MICA. To reuse an existing identity, [select `--identity provided`](#use-the-fitted-identity) and skip this installation.

## Installation

Keep [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm/tree/fcd1fa973c7715b02a8948dfc679dff53cf85924) in a separate checkout. Its [CC BY-NC 4.0 license](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/LICENSE) and the individual asset terms apply. Use trusted checkpoints and the licensed FLAME files from [setup](setup.md#reference-files). Skip upstream's combined preprocessing installer and FLAME download scripts. The fitting CLI supplies the Pixel3DMM environment paths.

For isolation, use a separate Python 3.10 environment with the [base dependencies](setup.md#build) through PyTorch3D. The reference stack uses PyTorch 2.6.0+cu124, PyTorch3D 0.7.9, NumPy 1.23.5, PyTorch Lightning 2.1.0 and timm 1.0.9. Provide CUDA 12.4, a compatible C++ compiler, FFmpeg and one allocated GPU. Run these commands from a directory outside AvatarPointillist with the fitting environment active.

```bash
git clone https://github.com/SimonGiebenhain/pixel3dmm.git
cd pixel3dmm
git checkout --detach fcd1fa973c7715b02a8948dfc679dff53cf85924
python -m pip install 'Cython<3' numpy==1.23.5 dreifus==0.1.24 pyvista==0.44.2 vtk==9.3.1 \
  mediapy==1.2.2 tyro==0.8.14 environs==11.2.1 marshmallow==3.21.3 distinctipy==1.3.4 wandb
python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae'

pre=src/pixel3dmm/preprocessing
git clone https://github.com/jhb86253817/PIPNet.git "$pre/PIPNet"
git -C "$pre/PIPNet" checkout --detach b9eab58816437403a34aa5bc3adeafe5081fd36b
# PIPNet imports a legacy name removed in SciPy 1.14.
python - "$pre/PIPNet/lib/functions.py" <<'PYTHON'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
old = "from scipy.integrate import simps"
new = "try:\n    " + old + "\nexcept ImportError:\n    from scipy.integrate import simpson as simps"
if new not in text:
    if text.count(old) != 1:
        raise RuntimeError("Check the PIPNet revision")
    path.write_text(text.replace(old, new))
PYTHON
(cd "$pre/PIPNet/FaceBoxesV2/utils" && bash make.sh)
git clone https://github.com/FacePerceiver/facer.git "$pre/facer"
git -C "$pre/facer" checkout --detach ddd35c76ff840174b8a5403ad1c1255e37b8782b
cp "$pre/replacement_code/farl.py" "$pre/facer/facer/face_parsing/farl.py"
cp "$pre/replacement_code/facer_transform.py" "$pre/facer/facer/transform.py"
python -m pip install -e "$pre/facer" -e . numpy==1.23.5 timm==1.0.9 opencv-python==4.9.0.80
python -m pip check
```

The SciPy import adjustment applies only to the PIPNet checkout. Make sure FFmpeg is on `PATH` for the diagnostic frame.

## Required weights

Paths below are relative to the Pixel3DMM checkout. Preserve the original `assets/` directory.

| Weights | Destination |
| --- | --- |
| [Pixel3DMM UV and normal predictors](https://huggingface.co/SimonGiebenhain/Pixel3dmm/tree/main) | `pretrained_weights/uv.ckpt` and `pretrained_weights/normals.ckpt` |
| [PIPNet WFLW landmarks](https://drive.google.com/file/d/1nVkaSbxy3NeqblwMTGvLg4nF49cI_99C/view) | `$pre/PIPNet/snapshots/WFLW/pip_32_16_60_r18_l2_l1_10_1_nb10/epoch59.pth` |
| [FaceBoxesV2 detector](https://github.com/jhb86253817/PIPNet/tree/b9eab58816437403a34aa5bc3adeafe5081fd36b/FaceBoxesV2/weights) | `$pre/PIPNet/FaceBoxesV2/weights/FaceBoxesV2.pth` |

Before running the offline fitter, populate the fitting environment's Torch Hub checkpoint cache (`$TORCH_HOME/hub/checkpoints/`) with [ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth), [RetinaFace MobileNet](https://github.com/elliottzheng/face-detection/releases/download/0.0.1/mobilenet0.25_Final.pth) and [FaRL CelebM](https://github.com/FacePerceiver/facer/releases/download/models-v1/face_parsing.farl.celebm.main_ema_181500_jit.pt). Keep the original filenames. The fitter checks the SHA256 of all seven checkpoint files before use. Return to the AvatarPointillist root before using the fitting CLI.

## Fit during inference

Use a photo of one face with visible eyes and jaw. Prefer a frontal view and a neutral expression. Supply an upright RGB or RGBA image. Only the copy sent to face detection is composited on white. The exported PNG preserves the full-resolution color and original alpha.

From the AvatarPointillist environment, point to the external checkout and the Python executable in the fitting environment. Keep FFmpeg on `PATH`. The fitter and inference use the same allocated GPU in sequence.

```bash
export PIXEL3DMM_ROOT=/path/to/pixel3dmm
export PIXEL3DMM_PYTHON=/path/to/fitting-env/bin/python
python inference.py --case ada --image data/photos/ada.png --mask data/masks/ada.png \
  --output outputs/ada --check
python inference.py --case ada --image data/photos/ada.png --mask data/masks/ada.png \
  --output outputs/ada
```

You can also pass `--pixel3dmm-root` and `--pixel3dmm-python` per invocation. The defaults are `../pixel3dmm` next to AvatarPointillist and the current Python interpreter. For RGBA, omit `--mask`. The CPU check skips fitting. The second command saves the identity in `outputs/ada/identity/ada/` and runs both generation stages.

## Fit one identity separately

To inspect the fit before running AR, use the standalone fitter.

```bash
# In the fitting environment with one allocated CUDA device visible
python -m scripts.fit_pixel3dmm --image data/photos/ada.png \
  --pixel3dmm-root /path/to/pixel3dmm --output data/inputs/ada
```

The output directory must be new. Keep fitted data and portraits in the ignored `data/` tree or outside Git. Use `--flame-assets` to point at another copy of the same verified FLAME assets. PIPNet and FaRL run on CPU. Each dense predictor runs on the selected GPU, including a mirrored pass. The single-frame tracker estimates the camera for 500 steps and optimizes for 800 steps using the upstream UV, normal, silhouette and landmark losses. The neutral initialization carries no MICA prior. The generic loader reads the project's explicit-jaw `flame2023.pkl` via a temporary path. We remove the two extra eye centers from the static landmarks to obtain 17 contour plus 51 inner landmarks. We keep the project's FLAME topology and all 300 identity directions.

The single-frame `fit.mp4` shows the crop, fitted overlay and rendered surface normals. Check the alignment of the eyes, nose, lips and chin. Large yaw, occlusion and extreme expressions can bias the fit. A single image leaves the hidden parts of the head uncertain. If the fit is poor, try another photo in a fresh directory. A failed fit never substitutes a mean identity or a previous person's coefficients.

The directory contains `portrait.png`, `canonical_flame_param.npz` with only the FP32 `shape` vector, `fit.mp4` and `identity.json` with hashes and 68-point reprojection errors. The errors are measured on the 256×256 fit crop against the detector used for fitting. They indicate image alignment and cannot establish 3D accuracy. Camera, jaw, pose and expression estimates do not become part of the identity. The AR loader uses the shape to build its canonical mesh and sample 8,192 points with normals. Its fixed 1,000-token prompt is unchanged.

## Use the fitted identity

Switch back to the AvatarPointillist environment. For an RGB portrait, supply an aligned full-resolution grayscale foreground mask. The cropped semantic segmentation used for tracking does not cover the full source image. For RGBA omit `--mask` in both commands.

```bash
python inference.py --identity provided --image data/inputs/ada/portrait.png --mask data/masks/ada.png \
  --motion toy_data/motion_demo/076_FREE --output outputs/ada-reuse --check
python inference.py --identity provided --image data/inputs/ada/portrait.png --mask data/masks/ada.png \
  --motion toy_data/motion_demo/076_FREE --output outputs/ada-reuse
```

The motion directory supplies the driving poses. To run AR alone, use `--stage ar` without a mask. See [inference](inference.md) for the decoder and replay. Multi-view training still needs calibrated tracks as described in [data preparation](data_preparation.md).
