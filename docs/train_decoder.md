# Train the Gaussian decoder

Run from the repository root after [setup](setup.md) and [data preparation](data_preparation.md). The decoder trains on tracked sequences paired with cached AR outputs. There is no live AR model in the optimizer. Keep the exports, split files and referenced assets immutable throughout a run.

## Check before allocating GPUs

```bash
python train_decoder.py --check
python train_decoder.py --check-data
CUDA_VISIBLE_DEVICES='' python train_decoder.py --check-model \
  train.init_model=pretrain_model/gaussian_decoder/model.safetensors
```

- `--check` resolves [train_decoder.yaml](../configs/train_decoder.yaml), including only the model section of the shared base config. It rejects incompatible conditioning, invalid batch sizes and unknown override names.
- `--check-data` checks the two identity sets are disjoint and reads one full sample per split. Use the data preparation validator for the entire dataset. An unreadable image or malformed feature file stops the loader with the sample ID and cause.
- `--check-model` instantiates the production architecture and strictly loads a complete checkpoint on CPU. The CUDA extension must still be importable. This mode bypasses pretrained downloads and does not render images.

Each split file lists strings such as `001_EMO-1`. The loader reads `data/tracked/001/EMO-1` and resolves the AR directory through `sample_001.base_path` in `data/manifests/decoder_gs.json`. Both splits share the same manifest. The point dictionary uses Python pickle, so load only your own or trusted exports. Binding indices lie in `[0, 10144)`. For N points the loader checks exactly `[1, 4N+3, 1024]` predictor features, drops the three rows before the first coordinate predictor and keeps all 4N rows in order. The decoder groups these into four rows per point alongside XYZ and binding. FLAME interpolation requires `[N, 5]` skinning weights and `[N, 3, 400]` shape directions.

The production model uses DINOv2 ViT-L/14 with registers, joint Q/K normalization, binding, AR features, subdivision level 1 and an XYZ offset scale of 0.2. The model constructor spells the binding flag `use_binding_as_condion`. The first sampled view supplies the source and participates in supervision along with 16 additional views. The source is resized to 518×518 for a 14-pixel patch grid. Targets use 512×512. The loader tracks the principal point through padding, cropping and resizing. It composites training backgrounds with black, gray or white. Validation selects deterministic views with a white background.

## Warm starts and offline use

Starting without a decoder checkpoint initializes the DINO backbone from pretrained weights, freezes it and trains the fusion head and decoder. To fine-tune the entire trainable part from a complete checkpoint, set `train.init_model` to the safetensors file. Both `train.init_model` and `train.resume` skip the separate DINO download. The AR stage's DINOv2 base model is a different architecture.

On a machine without network access, install the dependencies and stage the following cached weights under `$TORCH_HOME/hub/checkpoints/` before launching. Set `TORCH_HOME` to a writable cache directory on every worker. If unset, inspect the active cache with `python -c 'import torch; print(torch.hub.get_dir())'` and use its `checkpoints` subdirectory.

| File | When required |
| --- | --- |
| [dinov2_vitl14_reg4_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth) | Fresh decoder training with the pretrained encoder |
| [alexnet-owt-7be5be79.pth](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) | Any training or resume with positive perceptual weight |

The five LPIPS v0.1 calibration layers come directly from the installed `lpips==0.1.4` package. A missing backbone cache entry can trigger a Torch Hub download. Setting `train.loss.perceptual_weight=0` removes the AlexNet dependency and changes the optimization objective. Face parsing is disabled by default. To opt in, install `facexlib`, supply its local BiSeNet weights in `train.parsing_model_dir` and set a positive `train.loss.parsing_weight`.

## Update, resume and export

Use one allocated GPU for an initial update. The following example fine-tunes from the released weights and writes to a separate directory.

```bash
python train_decoder.py --config configs/train_decoder.yaml \
  train.init_model=pretrain_model/gaussian_decoder/model.safetensors \
  train.max_steps=1 saver.output_dir=outputs/decoder-example

python train_decoder.py --config configs/train_decoder.yaml \
  train.resume=outputs/decoder-example/step-00000001 \
  saver.output_dir=outputs/decoder-example
```

The second command continues to the configured horizon. Set a higher total `train.max_steps` to stop sooner. For a fresh full run, drop both checkpoint options and choose an empty output directory. The default schedule has 500 epochs, 3,000 warmup updates and cosine decay. AdamW uses a peak learning rate of 0.0004. Local batch size is fixed at one because point counts vary and the joint attention has no padding mask. Increase `train.accum_steps` for larger effective batches. The default of four gives four sequences per GPU per complete update. The last short accumulation in each epoch uses its actual size.

Training needs the differentiable CUDA rasterizer. Use one process or standard Accelerate DDP with a shared output path. Sharded models and optimizers are unsupported. Loader workers default to zero because a single full export can be hundreds of megabytes. If a pre-existing environment includes the optional Hugging Face `datasets` package, check that its `pyarrow` build imports on every node. Accelerate may import it during distributed loader preparation. This project does not depend on either package.

Each save writes a new step directory with the model, optimizer, scheduler, rank-specific Torch RNG states, resolved config and a final `progress.json` marker. Keep enough disk space for checkpoints. Existing directories are never overwritten. To recover from a partial save, resume the previous complete step into a fresh output directory. Resume checks the world size, model and training options, ordered split IDs and export mapping. The check cannot detect in-place edits to the underlying image and tensor files.

Use the **step directory** as `--decoder-weights` with [inference.py](../inference.py). The model is stored as `model.safetensors` with unwrapped keys. The trainer does not change the released checkpoint or inference settings.

## Objective and historical behavior

| Term | Default weight | Interpretation |
| --- | ---: | --- |
| Pixel | 1.0 | MSE over the entire composited RGB image |
| Perceptual | 1.0 | AlexNet LPIPS on the original decoder's [0, 1] inputs |
| Structural | 0.5 | 1 − SSIM |
| Offset | 0.1 | Mean squared distance of canonical point offsets from zero |
| Face parsing | 0.0 | Optional pixel loss on selected parsed facial regions |

The historical code called `PixelLoss()` with its MSE default despite a YAML field naming L1. It added the same full-image pixel loss twice under `masked_pixel_weight`. For an old value of W, set `train.loss.pixel_weight=W` and `train.loss.legacy_double_pixel=true` to restore that term's effective coefficient of 2W. This switch only changes the pixel term. Explicitly set `train.loss.pixel_loss_fn=l1` to try L1. These controls alone cannot reproduce an undocumented historical training run.

## CPU regression suite

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  python -m unittest discover -s tests -p 'test_train_decoder*.py' -v
```

The tests exercise two synthetic identities, predictor alignment, off-center intrinsics, corrupt exports, LPIPS calibration loading, and the pixel coefficient and its gradient. A small differentiable module replaces the transformer and CUDA rasterizer for the optimizer test. It uses the real loader, MSE, SSIM, offset loss, AdamW, scheduler and checkpoint code. It compares four continuous updates with runs resumed in the first and second epochs, including short final accumulation windows. These checks do not establish CUDA rendering quality or convergence.
