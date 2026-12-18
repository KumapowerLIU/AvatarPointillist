# Environment and assets

Run all commands from the repository root on Linux. The reference environment uses Python 3.10, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, CUDA toolkit 12.4, PyTorch3D 0.7.9 and an H100. The pinned direct Python requirements describe the tested runtime. Transitive versions and platform tools can vary. Start in a clean environment to avoid unrelated optional imports in Accelerate.

## Build

Install a CUDA-compatible driver and toolkit, a C++17 host compiler, Git, a Python development environment and the shared libraries needed by OpenCV. Select only an allocated device before running CUDA code. For building without a visible GPU, set `FORCE_CUDA=1` and an appropriate `TORCH_CUDA_ARCH_LIST`. The H100 value is `9.0`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools<81' wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation chumpy==0.70
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9'
bash scripts/install_rasterizer.sh
python -m pip check
python -c 'import torch, chumpy, pytorch3d._C, diff_gaussian_rasterization._C'
```

The FLAME pickle references Chumpy. Keep NumPy 1.23.5 and Python 3.10 for compatibility. Both native extensions must be importable even for AR export. The rasterizer script fetches GLM 0.9.9.8 if missing, then builds the repository's modified CUDA source. For offline use, populate `gaussian_avatar/submodules/diff-gaussian-rasterization/third_party/glm` and supply local sources or wheels first. Training the decoder from scratch or using perceptual loss needs [additional cached weights](train_decoder.md). For training data preparation, also [link FLAME assets](data_preparation.md#install-the-fitting-components).

For default portrait inference, [install Pixel3DMM and its weights](pixel3dmm.md) separately and put FFmpeg on `PATH`. The `--identity provided` route and VHAP training pipeline do not need Pixel3DMM.

## Reference files

Use trusted local files. The [reference model store](https://huggingface.co/KumaPower/AvatarPointillist) may require access. Retain directory names from [the checksum list](../configs/model_sha256.json). Obtain the applicable FLAME and dataset permissions independently. The source package includes previews of the [four examples](../examples/README.md) and omits model checkpoints, FLAME assets, training recordings and motion captures. Provisioned inference runs offline. The [portrait demo](demo.md) can additionally fetch MODNet for automatic foreground estimation.

```text
pretrain_model/
  checkpoint_ar.pth
  dinov2-base/{config.json,model.safetensors,preprocessor_config.json}
  shapevae-256.ckpt
  gaussian_decoder/model.safetensors
toy_data/
  flame/{flame_assets,flame_vhap}/
  infer_img/076_FREE/{00026_10.png,canonical_flame_param.npz}
  motion_demo/076_FREE/{transforms.json,flame_param/00000.npz,flame_param/00001.npz}
```

```bash
python scripts/check_assets.py
```

The checker hashes 23 reference files, including ARKit controls for CPU replay. It does not check input photos, masks or motion directories. Use `inference.py --check` with your intended arguments to check these inputs before generation. The prefix and two sampling tables are in Git. Keep model and data paths immutable during a run. The legacy AR checkpoint, FLAME models and local point dictionaries use pickle. Only load trusted files and compiled extensions.

## H100 fast path

Use the same PyTorch, Triton 3.2.0 and toolkit versions as the reference environment. The optional kernel targets SM90. A mismatch aborts the fast path. Choose the standard path on other architectures. The launcher can build the library on demand.

```bash
export AP_AR_QUERY_LIB=$(bash scripts/build_ar_query.sh)
python scripts/check_single_query.py "$AP_AR_QUERY_LIB" --out outputs/attention-check.json
```

For a disconnected runtime set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Set `XFORMERS_DISABLED=1` to match the reference run. Each inference CLI invocation should see exactly one CUDA device. Keep compilation output and run directories outside the source archive.
