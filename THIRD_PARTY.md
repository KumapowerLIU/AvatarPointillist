# Source and model notices

This branch preserves the notices supplied with the research source. It does not assert a new blanket license over the project or grant rights to third-party model assets.

| Component | Evidence / upstream |
|---|---|
| Custom AR Transformer | Headers credit lucidrains/x-transformers and NVIDIA ODISE. Refer to [x-transformers](https://github.com/lucidrains/x-transformers/blob/main/LICENSE) and [ODISE](https://github.com/NVlabs/ODISE/blob/main/LICENSE). |
| Gaussian decoder / LAM / OpenLRM-derived modules | Existing Apache-2.0 headers credit Alibaba 3DAIGC and Zexin He. Preserve the headers and upstream notices. |
| DINOv2 vendored code | Apache-2.0 headers. See [upstream license](https://github.com/facebookresearch/dinov2/blob/main/LICENSE). |
| Michelangelo | Supplied license at `point_encoder/miche/LICENSE`. See [upstream](https://github.com/NeuralCarver/Michelangelo). The project uses the ShapeVAE component. |
| GaussianAvatars | `gaussian_avatar/LICENSE.md` (CC BY-NC-SA 4.0) and `gaussian_avatar/LICENSE_GS.md`. See the Toyota Motor Europe notice in [the upstream README](gaussian_avatar/README.md). |
| Differentiable Gaussian rasterizer | `gaussian_avatar/submodules/diff-gaussian-rasterization/LICENSE.md`. INRIA non-commercial research/evaluation terms in source. Modified CUDA source is retained. |
| FLAME / SMPL-derived code and assets | Existing MPG notices in the FLAME/LBS modules. Obtain model permissions through [FLAME](https://flame.is.tue.mpg.de/). Raw FLAME model assets are not included in the public Git branch. |
| GLM | The install script retrieves tag 0.9.9.8 from [g-truc/glm](https://github.com/g-truc/glm). Preserve its license when fetched. |
| Default [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm) portrait fitting for inference | External CC BY-NC 4.0 code. Obtain its models, PIPNet, FaceBoxesV2, facer, FaRL, nvdiffrast and FLAME separately under their respective terms. See [setup](docs/pixel3dmm.md). |
| Legacy foreground matting utility | Existing Microsoft MIT notice. Its original weights are separate. |
| Demo portrait matting | [MODNet](https://github.com/ZHKKKe/MODNet) and [Xenova's ONNX conversion](https://huggingface.co/Xenova/modnet/tree/fa2fa546052fba4c08921230a26cc69a333fca12). The demo verifies a separately downloaded checkpoint. |
| Local viewer | [Gradio](https://github.com/gradio-app/gradio) is an optional dependency. The interactive splat view requires a compatible browser. |

## Before distribution

Review upstream source and asset terms separately. The original decoder checkpoint includes FLAME buffers. The geometry sampling tables in `avatarpointillist/configs/geometry_config/` and the fixed `sequence_mean_floor.npy` prefix also need provenance and redistribution review. Keep checkpoints, subject data and personal images outside the source archive.

`LEGAL.md` records language precedence for original comments. The authors still need to choose applicable distribution terms for their own work. Review a clean source snapshot independently of private research history.
