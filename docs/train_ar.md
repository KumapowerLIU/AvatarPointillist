# Train the geometry autoregressor

Use [configs/train_ar.yaml](../configs/train_ar.yaml) and the local FLAME, DINOv2 and ShapeVAE files listed there. The trainer expects fitted Gaussian avatars and tracked images. It does not download assets. Only use trusted FLAME and checkpoint files.

## Training data

The data pipeline writes `data/manifests/ar_train.json`. Hold validation subjects out of this split. Each entry describes one fitted identity. Paths in the configuration, command line and manifest are absolute or relative to the repository root. A legacy one-element list wrapping this mapping also works.

```json
{
  "sample_057": {
    "base_path": "data/fits/057/point_cloud/iteration_600000",
    "img_path": "data/tracked/057/UNION"
  }
}
```

- `base_path/point_cloud.ply` supplies local XYZ and one integer-valued face binding per vertex. The released topology uses IDs 0 through 10,143.
- `base_path/flame_param.npz` supplies the 300 identity coefficients in `shape`. The trainer uses a neutral expression, zero pose and no offsets to convert points to canonical space.
- `img_path/sequences_trainval.txt` lists sequences such as `FREE`, one per line. Each sequence is a sibling of `UNION`. The trainer selects an available camera from 02, 04, 06, 08, 10 and 12, then the first, quarter, middle or last frame. An example is `data/tracked/057/FREE/images/00000_02.png`. If present, `FREE/transforms.json` specifies the allowed frames. Provide RGBA portraits or RGB portraits already composited onto white. This stage ignores separate mask files.
- A sample contains a DINOv2 portrait and 8,192 sampled positions with normals for ShapeVAE. Both encoders remain frozen. FLAME runs on the training device, so keep `num_workers: 0`.

Canonical coordinates use the fixed bounds shared with inference. The trainer quantizes each axis into 1,024 bins, sorts by Y, X and Z, then emits `[x, y, z, 1024 + face_id]`. It adds four BOS and four EOS tokens before cropping point-aligned windows of up to 9,600 tokens. The shifted loss ignores right padding. Training uses the fitted point sequence directly. The fixed prefix and automatic height rollback belong to inference.

## Train and resume

For one GPU, select the device through your launcher. Run a single successful optimizer update first.

```bash
accelerate launch --num_processes 1 train_ar.py \
  --config configs/train_ar.yaml \
  --manifest data/manifests/ar_train.json \
  --checkpoint-dir outputs/train_ar \
  --max-steps 1
```

Continue that run with the same configuration and assets.

```bash
accelerate launch --num_processes 1 train_ar.py \
  --config configs/train_ar.yaml \
  --manifest data/manifests/ar_train.json \
  --checkpoint-dir outputs/train_ar \
  --resume outputs/train_ar/checkpoint_1.pth
```

For a fresh full run, omit both `--max-steps` and `--resume` and select an empty output directory. Use single-device training or standard Accelerate DDP. The test environment uses Accelerate 1.9.0. Sharded optimizers are unsupported.

- `--max-steps` caps total successful updates, including resumed steps. OneCycleLR uses the full configured horizon, calculated after loader sharding as `max_epoch * ceil(batches_per_rank / gradient_accumulation_steps)`. Configure at least three scheduled updates. A partial final accumulation is included. AMP overflows do not advance the scheduler.
- Checkpoints are written after `save_every` successful updates and at the end. They contain the unwrapped `model` expected by `test_ar.py`, AdamW and scheduler state, AMP scaler when used, rank-local Torch RNG states and the next epoch and batch. The manifest digest, training settings and process count must match for resume. Invalid checkpoints stop the run. The manifest hash does not detect edits to files referenced by the manifest.
- To fine-tune with a fresh optimizer, use `--init-weights <file>` and a separate output directory. Legacy archives containing pickled Python objects also require `--trust-legacy-checkpoint`. Enable this only for a verified archive from a trusted source. Legacy model-only files cannot resume an optimizer.

## CPU checks

Run the following from the repository root with the training dependencies installed.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  python -m unittest discover -s tests -p 'test_train_ar*.py' -v
```

To include the asset test, set `AP_AR_ASSET_ROOT="$PWD"` in the same command. The default tests exercise padding and compare six uninterrupted updates against three updates followed by a three-update resume, using a small instance of the production AR classes and synthetic conditioning. The asset test creates a two-point fit with a synthetic portrait, runs real FLAME, DINOv2 and ShapeVAE on CPU, and verifies a parameter update on a one-layer AR model. These checks do not measure convergence or generated visual quality.
