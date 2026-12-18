import os
import argparse
from omegaconf import OmegaConf


def parse_configs(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str)
    args, unknown = parser.parse_known_args(argv)

    assert args.config is not None, "config is required"
    cfg = OmegaConf.load(args.config)
    if 'base_config' in cfg:
        base_cfg = OmegaConf.load(cfg.base_config)
        del cfg['base_config']
        cfg = OmegaConf.merge(base_cfg, cfg)

    cli_cfg = OmegaConf.from_cli(unknown)
    if argv is None and os.environ.get('APP_MODEL_NAME') is not None and cli_cfg.get('model_name') is None:
        cli_cfg.model_name = os.environ.get('APP_MODEL_NAME')
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # hard code
    cfg.source_size = cfg.data.dataset.source_image_res
    cfg.render_size = cfg.data.dataset.render_image.high
    _relative_path = os.path.join(cfg.experiment.parent, cfg.experiment.child)

    output_root = os.path.abspath(cfg.get('output_dir', os.path.join('outputs', _relative_path)))
    for key, folder in [('save_tmp_dump', 'save_tmp'), ('image_dump', 'images'),
                        ('video_dump', 'videos'), ('mesh_dump', 'meshes')]:
        if cfg.get(key) is None:
            cfg[key] = os.path.join(output_root, folder)
    if cfg.get('blender_path') is None:
        cfg.blender_path = 'blender'
    if cfg.get('motion_video_read_fps') is None:
        cfg.motion_video_read_fps = 30

    return cfg
