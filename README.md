<h1 align="center">AvatarPointillist</h1>

<p align="center">
  <strong>AutoRegressive 4D Gaussian Avatarization</strong><br>
  CVPR 2026
</p>

<p align="center">
  <a href="https://kumapowerliu.github.io/">Hongyu Liu</a><sup>1,2</sup>,
  <a href="https://xuanwangvc.github.io/">Xuan Wang</a><sup>2</sup>,
  <a href="https://zijian-wu.github.io/">Zijian Wu</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=w1tn5rUAAAAJ&amp;hl=en">Yating Wang</a><sup>2</sup>,
  <a href="http://raywzy.com/">Ziyu Wan</a><sup>3</sup>,<br>
  <a href="https://mayuelala.github.io/">Yue Ma</a><sup>1</sup>,
  <a href="https://liuruntao.github.io/">Runtao Liu</a><sup>1</sup>,
  <a href="https://yaourtb.github.io/">Boyao Zhou</a><sup>2</sup>,
  <a href="https://shenyujun.github.io/">Yujun Shen</a><sup>2</sup>,
  <a href="https://cqf.io/">Qifeng Chen</a><sup>1</sup>
  <br>
  <sup>1</sup> HKUST &nbsp; <sup>2</sup> Ant Group &nbsp; <sup>3</sup> City University of Hong Kong
</p>

<p align="center">
  <a href="https://kumapowerliu.github.io/AvatarPointillist/"><img src="https://img.shields.io/badge/Project-Page-087F76?style=flat-square" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2604.04787"><img src="https://img.shields.io/badge/arXiv-2604.04787-B31B1B?style=flat-square" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/KumaPower/AvatarPointillist"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-F0B72F?style=flat-square" alt="Model weights on Hugging Face"></a>
  <a href="#local-demo"><img src="https://img.shields.io/badge/Gradio-Local%20demo-334155?style=flat-square" alt="Run the local demo"></a>
</p>

**Turn a single portrait into an animatable 3D Gaussian head.** Generate the head once, then change the camera, pose and expression without running the autoregressive model again.

<p align="center">
  <img src="assets/demo.gif" width="100%" alt="Four portraits shown alongside their growing point clouds, rotating Gaussian heads and animated expressions">
  <br>
  <em>From top to bottom, 076_FREE, 097_EMO-3, 148_EMO-1 and Studio_04. Points appear in generation order, sped up for display. All four presets use the same camera path and FLAME motion. Their Gaussian heads include <a href="examples/README.md#dental-refinement">manually fitted teeth</a>.</em>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="docs/verification.md">Verification</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## Quick start

### Explore the examples without a GPU

Use a fresh Python 3.10–3.12 environment. The [four examples](examples/README.md) include the original portraits, ordered point clouds and Gaussian splats. You can inspect them without downloading model weights.

```bash
python -m pip install -r requirements-gradio.txt
python app.py --preview-only
```

Open [the local viewer](http://127.0.0.1:7860). Select a portrait, drag to rotate the point cloud or Gaussian head, and compare the camera orbit with the expression sequence.

### Run one head

1. Follow [Setup](docs/setup.md) to build the Linux environment and place the [checkpoints](https://huggingface.co/KumaPower/AvatarPointillist), FLAME assets and reference motion under the [expected paths](docs/setup.md#reference-files). Some assets require separate access.
2. [Install Pixel3DMM](docs/pixel3dmm.md) for new portraits. [Set the fitting paths](docs/pixel3dmm.md#fit-during-inference) in the AvatarPointillist environment.
3. Expose one CUDA device and run the commands below from the repository root. Use a clear, front-facing photo with the eyes and jaw visible.

```bash
python -m pip install -r requirements-demo.txt
python scripts/check_assets.py
python demo.py --image examples/076_FREE/portrait.png --output outputs/ada
```

This command fits a new identity from the image. The gallery uses each preset’s saved FLAME identity. To try your own JPEG or PNG, replace the image path. For opaque portraits, the demo estimates the foreground locally with [MODNet](https://huggingface.co/Xenova/modnet), downloading and verifying the weights on first use. To skip automatic matting, use a transparent PNG or pass `--mask data/masks/ada.png` with a matching grayscale mask. Choose a new output directory for each run. See [demo options and offline setup](docs/demo.md).

**[Training-free teeth refinement](docs/demo.md#teeth-refinement)** is on by default for new heads. It fits approximate teeth after decoding and skips the fit when there is too little evidence. Pass `--no-teeth` or uncheck **Refine teeth** in Gradio to keep the original mouth.

| In `outputs/ada/` | What to look for |
| --- | --- |
| `animation.mp4` · `rotation.mp4` | Watch facial motion and inspect the head from different angles. |
| `preview.png` · `mask.png` | Check the rendered face and foreground around the hair, ears and chin. |
| `flame_mesh.obj` · `point_cloud.ply` · `gaussian_avatar.ply` | Inspect the fitted mesh, ordered points and canonical Gaussian splats. |
| `avatar.zip` | Download the exports, source portrait, mask and checksums together. |

Keep the `run/` directory for [motion replay](docs/inference.md#replay). The Gaussian PLY stores a static head. The replay driver also needs the binding and deformation data from the run.

### Local demo

For interactive generation, use the configured GPU environment from the previous step. The app queues one generation at a time.

```bash
python -m pip install -c requirements.txt -r requirements-gradio.txt
python app.py
```

Open [the local Gradio app](http://127.0.0.1:7860), upload a portrait and select **Generate avatar**. Switch between motion, turntable, point cloud and 3D Gaussian views. To browse completed demo folders without a GPU, use `python app.py --preview-only --examples outputs` after generating an example such as `outputs/ada/`.

### More inference options

| Goal | Guide |
| --- | --- |
| Use an existing FLAME fit or run AR and decoding separately | [Staged inference](docs/inference.md#run-in-stages) |
| Drive a generated head with another expression sequence | [FLAME replay](docs/inference.md#replay) |
| Accelerate generation on the tested H100 stack | [Fast AR and height rollback](docs/ar_speed.md) |
| Check outputs against a reference run | [Numerical and visual checks](docs/verification.md) |

<details>
<summary><strong>Run the tracked 076_FREE example without Pixel3DMM</strong></summary>

Supply the reference portrait, its sibling `canonical_flame_param.npz`, an aligned grayscale mask and the motion directory. The first command checks paths and inputs on CPU.

```bash
image=toy_data/infer_img/076_FREE/00026_10.png
mask=examples/076_FREE/mask.png
motion=toy_data/motion_demo/076_FREE

python inference.py --identity provided --image "$image" --mask "$mask" \
  --motion "$motion" --output outputs/demo --check
python inference.py --identity provided --image "$image" --mask "$mask" \
  --motion "$motion" --output outputs/demo
python inference.py --stage verify --case 076_FREE --output outputs/demo
```

The reference motion has two poses and 16 cameras. Open `outputs/demo/review/076_FREE/contact.png` to compare both poses. The camera tour in `orbit.mp4` holds the first pose fixed.

</details>

## Method

![A portrait conditions a Transformer through DINOv2 and the fitted FLAME mesh. The Gaussian decoder combines generated positions and AR features to build an animatable head.](assets/method_overview.jpg)

1. **Fit the identity.** Pixel3DMM fits a FLAME head to the portrait. DINOv2 encodes the image and ShapeVAE encodes points sampled from the fitted mesh.
2. **Generate geometry.** A decoder-only Transformer predicts four tokens per point, one for each coordinate and one for the FLAME triangle that drives it. Generation starts from four BOS tokens and 249 fixed points in `sequence_mean_floor.npy`.
3. **Decode appearance and animate.** The Gaussian decoder combines the points, triangle bindings, aligned AR features and portrait features. The resulting Gaussians follow the mesh as the pose and expression change.

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Two paper examples with the input portrait, color-coded point generation order and three expressions per identity">
  <br>
  <em>Examples from the paper. The color gradient shows when each point was generated.</em>
</p>

## Training

Start from calibrated, tracked [VHAP exports](docs/data_preparation.md#export-the-tracked-sequences) for multiple subjects. Hold out entire identities and keep the same split for both stages. Try the [two-subject synthetic example](docs/data_preparation.md#restart-and-verify) to check the installation first.

| Stage | Output |
| --- | --- |
| [Prepare recordings and fit identities](docs/data_preparation.md) | Canonical point clouds, triangle bindings and subject splits |
| [Train the autoregressive model](docs/train_ar.md) | A geometry checkpoint for autoregressive generation |
| [Export geometry and aligned features](docs/data_preparation.md#export-ar-features-and-index-the-decoder) | Cached point sequences, AR features and skinning weights for each identity |
| [Train the Gaussian decoder](docs/train_decoder.md) | A decoder checkpoint for rendering and animation |

<details>
<summary><strong>Training commands</strong></summary>

Replace `076` with a validation subject in your dataset. Follow the [fitting setup](docs/data_preparation.md#install-the-fitting-components) before fitting.

```bash
python -m data_preparation validate --stage tracked
python -m data_preparation combine
python -m data_preparation fit
python -m data_preparation index-ar --val-subjects 076
python -m data_preparation validate --stage ar
accelerate launch train_ar.py --config configs/train_ar.yaml
```

The example below exports features with the reference AR checkpoint. To use the model you just trained, set `--weights` to its completed checkpoint.

```bash
python -m data_preparation export-ar --weights pretrain_model/checkpoint_ar.pth --resume
python -m data_preparation index-decoder
python -m data_preparation validate --stage decoder
python train_decoder.py --check-data
accelerate launch train_decoder.py --config configs/train_decoder.yaml
```

</details>

## Citation

If you use AvatarPointillist in your research, please cite [our paper](https://arxiv.org/abs/2604.04787).

```bibtex
@inproceedings{liu2026avatarpointillist,
  title     = {AvatarPointillist: AutoRegressive 4D Gaussian Avatarization},
  author    = {Hongyu Liu and Xuan Wang and Zijian Wu and Yating Wang and Ziyu Wan and Yue Ma and Runtao Liu and Boyao Zhou and Yujun Shen and Qifeng Chen},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026}
}
```

## Related projects

[HeadArtist](https://kumapowerliu.github.io/HeadArtist/) · [Follow-Your-Emoji](https://follow-your-emoji.github.io/) · [AvatarArtist](https://kumapowerliu.github.io/AvatarArtist/)

## Assets and terms

This source release candidate excludes checkpoints, licensed FLAME files and training recordings. Review the [third-party notices](THIRD_PARTY.md) and [original source notice](LEGAL.md) before redistribution. Use portraits and motion data you have permission to process.
