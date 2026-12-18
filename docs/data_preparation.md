# Prepare training data

Run commands from the repository root. CPU checks need NumPy and Pillow. Fitting and AR export use CUDA. Select one allocated GPU through `CUDA_VISIBLE_DEVICES` or your job launcher. Commands run in the foreground and stop at the first failure.

This workflow starts with local [VHAP](https://github.com/ShenhanQian/VHAP) tracks in the NeRF export layout. Obtain permission for the recordings and the model assets before processing them. Tracking, camera calibration and raw dataset acquisition are external steps. For inference with released weights, skip training data preparation. The [inference CLI](inference.md) uses [Pixel3DMM](pixel3dmm.md) by default for a single portrait.

## Export the tracked sequences

Export each capture separately with FLAME 2023, 300 identity coefficients and 100 expression coefficients. Use numeric subject directories and retain leading zeros. Store at least two sequences per subject so fitting can hold out a sequence. For instance, `data/tracked/001/EMO-1/` and `data/tracked/001/FREE/` each contain the following files.

| File | Required content |
| --- | --- |
| `canonical_flame_param.npz` | The subject's floating-point `shape` vector of length 300. |
| `transforms.json` | The arrays `timestep_indices`, `camera_indices` and `frames`. Number times from zero, keep a consistent camera order across sequences, and include one frame per time and camera. |
| `images/00000_08.png` and other frames | RGBA with a foreground alpha channel or RGB already composited over white. Include at least one camera from 02, 04, 06, 08, 10 or 12 for AR conditioning. Use multiple distinct training views after reserving camera 08 or, if unavailable, the last camera. |
| Per-frame masks | Single-channel foreground masks with the same dimensions as the images. Required for RGB. The decoder accepts foreground values above 180 or alpha above 127. GSA and AR use the RGB directly or composite RGBA onto white. |
| Per-timestep FLAME archives | Floating-point `expr [1,100]`, `rotation [1,3]`, `neck_pose [1,3]`, `jaw_pose [1,3]`, `eyes_pose [1,6]` and `translation [1,3]`. Include `shape [300]` and `static_offset [V,3]` or `[1,V,3]` at time zero. All cameras at that time share the same archive. |

Every frame specifies `timestep_index`, `camera_index`, an OpenGL camera-to-world `transform_matrix [4,4]`, intrinsics `fl_x`, `fl_y`, `cx`, `cy`, and sequence-relative paths `file_path`, `flame_param_path` and optionally `fg_mask_path`. Set `w` and `h` to the resolution used for calibration if the PNGs were resized. The merger preserves the raw export and writes adjusted image dimensions to the fitting files. The GSA renderer uses a centered horizontal field of view. Prefer centered, square-pixel views for fitting.

```bash
python -m data_preparation validate --stage tracked
python -m data_preparation combine
```

`combine` writes `data/tracked/<id>/UNION/`. It assigns globally contiguous timestep IDs across sequences and records the training and held-out sequence names in `sequences_trainval.txt` and `sequences_test.txt`. A subject-seeded split preserves the original grouped selection, with at least one held-out sequence. Use `--division-mode last` for an explicit lexicographically last holdout. The remaining sequences use a held-out camera for validation. The three transform files are `transforms_train.json`, `transforms_val.json` and `transforms_test.json`.

## Install the fitting components

Use the environment in [the setup guide](setup.md). The [GaussianAvatars](../gaussian_avatar/README.md) tree has separate license notices and uses licensed [FLAME assets](../gaussian_avatar/doc/download.md). Point its local asset directory at the same FLAME files used by AR. The final directory must contain `flame2023.pkl`, `FLAME_masks.pkl`, `head_template_mesh.obj` and `landmark_embedding_with_eyes.npy`.

```bash
mkdir -p gaussian_avatar/flame_model/assets
ln -s "$PWD/toy_data/flame/flame_assets/flame" gaussian_avatar/flame_model/assets/flame
```

Run the link command only when the target path is absent. The setup guide builds the bundled rasterizer through [scripts/install_rasterizer.sh](../scripts/install_rasterizer.sh). The bound RGB fitting route can run without the unbound `simple-knn` initializer, mesh viewer or `nvdiffrast`. The optional fitting metrics use LPIPS and may need separate weights.

## Fit identities and split by subject

```bash
python -m data_preparation fit --dry-run
python -m data_preparation fit
python -m data_preparation index-ar --val-subjects 002
python -m data_preparation validate --stage ar
```

Replace `002` with one or more subject IDs present in the export. Keep at least one different subject for training. `fit` runs the RGB mesh-bound GSA implementation serially, with white background and the evaluation split enabled. By default it skips intermediate evaluation and saves the final point cloud and checkpoint at 600,000 iterations. Set `--evaluate` to include periodic metrics. Pass the same `--iterations` to `fit` and `index-ar` if you change the length. This is a recipe for producing compatible targets. Exact reproduction of the original fits requires the original data and training schedule.

Each `data/fits/<id>/point_cloud/iteration_600000/` supplies `point_cloud.ply` with finite local XYZ and one integral `binding_0` face ID per point, plus `flame_param.npz` with identity and motion. The indexer writes `data/manifests/ar_train.json` and `ar_val.json`, both keyed by `sample_<id>`. Each record points `base_path` at the fit iteration and `img_path` at the subject's `UNION`. Continue with [AR training](train_ar.md) or use the released AR checkpoint to prepare decoder supervision.

## Export AR features and index the decoder

```bash
python -m data_preparation export-ar --dry-run
python -m data_preparation export-ar --weights pretrain_model/checkpoint_ar.pth
python -m data_preparation index-decoder
python -m data_preparation validate
```

The exporter picks one portrait per identity in both splits from the first fitting train/validation sequence. It prefers the earliest camera 08 image and falls back to the first available AR view. The other conditioning input is the fitted `flame_param.npz`. One call to `test_ar.py` processes every pending identity in batches of one. It uses `configs/inference_ar.yaml`, the original `sequence_mean_floor.npy`, four BOS tokens, greedy sampling, the 9,600-token window and automatic height rollback. Add `--fast-ar` for the ring cache. To use the optional single-query kernel, also set `AP_AR_QUERY_LIB` as in [the fast launcher](../scripts/run_fast_ar.sh).

For a separate research run, `--legacy_gt_prefix` supplies the first 4,000 fitted tokens including BOS. Use the same option on `export-ar`, `index-decoder` and final `validate`. This mode exposes ground-truth geometry to the generator, including for held-out subjects. Report such results separately from fixed-prefix evaluation.

Each `data/ar_exports/sample_<id>/` must pass the checks below. Use only artifacts you generated or trust. The historical `new_point_data.npy` dictionary uses Python pickle.

| Artifact | Check |
| --- | --- |
| `generation.json` | Complete status, matching source paths, prompt mode, point count and compatible settings |
| `topk_1_topp_0.95_temp_0.0.npy` | Four BOS tokens and one XYZ/face tuple per point, preserving the fixed prefix when used |
| `new_point_data.npy` | XYZ and binding agree with those tokens |
| `topk_1_topp_0.95_temp_0.0_embed.npy` | Finite FP32 predictors of shape `[1,4N+3,1024]`. After three leading rows, four rows describe each point. |
| `gs_interp.npz` | Normalized `my_lbs_weights [N,5]` and `my_shapedirs_up [N,3,400]` |

The decoder holds out entire subjects. It uses every tracked sequence of each subject, including the GSA within-person test sequences. `decoder_gs.json` maps sample IDs to AR directories. `decoder_train.json` and `decoder_val.json` list sequence IDs such as `001_FREE`. [Decoder training](train_decoder.md) reads these three files from `data/manifests/`.

## Restart and verify

- `--data-root` changes the default `data` directory on each command. Use the same path throughout and adjust training configurations accordingly.
- `combine`, `fit` and `export-ar` accept `--dry-run` and `--resume`. Resume compares existing sequence lists and checksums of the source and merged camera metadata, checks final fit payloads, or checks AR output data and settings, respectively. It never deletes a partial run. Move affected partial directories aside before restarting. Manifest creation accepts identical content and rejects conflicting indexes.
- Keep inputs and weights immutable for a dataset. Existing paths alone cannot detect all in-place changes. Use a fresh data root for changed sources, checkpoints, split definitions or generation settings.
- `validate` decodes the tracked images and masks and scans all AR features in chunks. On large datasets this can take time. Passing the checks establishes data consistency. Review renderings and evaluate held-out subjects separately.

The CPU suite uses synthetic images, geometry, and feature arrays. It covers a ten-identity batch with one existing export, corrupt and truncated artifacts, split conflicts and shape checks.

```bash
python -m unittest discover -s tests -p 'test_prepare*.py' -v
```

For a GPU installation check, use two synthetic identities in an isolated directory. The GSA loop skips the optimizer step on the last iteration, so two iterations include one update. The colored ellipses only test data flow.

```bash
smoke="$(mktemp -d)/smoke"
python -m data_preparation.fixture --data-root "$smoke" --subjects 2
python -m data_preparation combine --data-root "$smoke"
python -m data_preparation fit --data-root "$smoke" --iterations 2
python -m data_preparation index-ar --data-root "$smoke" --iterations 2 --val-subjects 002
python -m data_preparation validate --data-root "$smoke" --stage ar
accelerate launch --num_processes 1 train_ar.py --config configs/train_ar.yaml \
  --manifest "$smoke/manifests/ar_train.json" --checkpoint-dir "$smoke/train_ar" --max-steps 1
```

Optionally test the decoder input path with a deliberately short export. This run keeps the 249-point prefix and adds at most four points. Use it only to exercise the file formats in this isolated directory. Production export defaults to 120,000 new tokens.

```bash
python -m data_preparation export-ar --data-root "$smoke" --max-new-tokens 16 \
  --weights "$smoke/train_ar/checkpoint_1.pth"
python -m data_preparation index-decoder --data-root "$smoke"
python -m data_preparation validate --data-root "$smoke"
```

To test a full decoder update on the short export, use Bash and point both splits to the synthetic directory. This example initializes from the reference model, reduces resolution and skips LPIPS so no AlexNet download is needed.

```bash
opts=(
  data.root_dirs="$smoke/tracked"
  data.gs_dirs="$smoke/manifests/decoder_gs.json"
  data.train_ids="$smoke/manifests/decoder_train.json"
  data.val_ids="$smoke/manifests/decoder_val.json"
  data.dataset.sample_side_views=1
  data.dataset.source_image_res=56
  data.dataset.render_image_res=64
  train.init_model="$PWD/pretrain_model/gaussian_decoder/model.safetensors"
  model.human_model_path="$PWD/toy_data/flame"
  train.loss.perceptual_weight=0
  train.accum_steps=1
  train.max_steps=1
  train.scheduler.warmup_steps=0
  saver.output_dir="$smoke/train_decoder"
)
python train_decoder.py --check-data "${opts[@]}"
python train_decoder.py "${opts[@]}"
```

Inspect the reported loss, gradient norm and validation loss. Check for a complete `$smoke/train_decoder/step-00000001` before a separate reload check. Use the normal configuration and full-length exports for real training.
