import os
import torch
import sys
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'avatarpointillist'))


torch.autograd.set_detect_anomaly(True)
import numpy as np
from PIL import Image
import argparse
import hashlib
import json
import time
from functools import partial
from omegaconf import OmegaConf
from transformers import Dinov2Model, AutoImageProcessor
from point_encoder.miche.encode import load_model
from torch.utils.data import DataLoader
from tqdm import tqdm

# from avatarpointillist.argeometry.TruncatedTrain import HumanAR_training
import random
import numpy as np
import torch
from avatarpointillist.argeometry.Transformer.autoregressive_wrapper import AutoregressiveWrapper
from avatarpointillist.argeometry.Transformer.decoder import Decoder
from avatarpointillist.argeometry.Transformer.transformerwarper import TransformerWrapper
from avatarpointillist.gstransformer.models.rendering.flame_model.flame_GSA import FlameHead
from avatarpointillist.argeometry.dataset.datasetgpt_test import DataHeadARGPTTest
from avatarpointillist.argeometry.Transformer import autoregressive_wrapper as ar_generation
from check_ar_prefix import (add_height_rollback_options, load_prefix_tokens,
                             resolve_height_rollback, validate_output_contract)
from ar_output_audit import validate_fixed_output, audit_duplicates


def generation_progress(iterable, interval=30):
    """Log completed tokens without changing the original generation loop."""
    total = len(iterable)
    start = last_report = time.monotonic()
    print(f"[AR] generating {total} new tokens", flush=True)
    for completed, item in enumerate(tqdm(iterable, disable=not sys.stderr.isatty()), 1):
        yield item
        now = time.monotonic()
        if completed == 1 or completed == total or now - last_report >= interval:
            elapsed = now - start
            print(f"[AR] tokens={completed}/{total} elapsed={elapsed:.1f}s "
                  f"tokens_per_second={completed / max(elapsed, 1e-6):.2f}", flush=True)
            last_report = now


def resolve_runtime_paths(args):
    """Resolve the local assets actually used, before loading GPU models."""
    fields = ('config_dir', 'pretrained_weights', 'dino_path', 'point_encoder_ckpt_path',
              'flame_base_path', 'file_path_train', 'face_npy_path', 'index_npy_path')
    paths = {}
    for field in fields + (('prefix_path',) if args.prefix_path else ()):
        path = os.path.realpath(os.path.expanduser(str(getattr(args, field))))
        if not os.path.exists(path):
            raise FileNotFoundError(f"{field}: {path}")
        setattr(args, field, path)
        paths[field] = path
    with open(args.file_path_train, encoding='utf-8') as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('Test manifest must be a nonempty mapping of sample IDs')
    for sample_id, source in manifest.items():
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in ('.', '..') or '/' in sample_id or '\\' in sample_id:
            raise ValueError(f'Unsafe sample ID: {sample_id!r}')
        for key in ('img_path', 'flame_path') + (() if args.prefix_path else ('ply_path',)):
            if not os.path.isfile(source[key]):
                raise FileNotFoundError(f'{sample_id}: {key}: {source[key]}')
        if os.path.exists(os.path.join(args.output_dir, sample_id)):
            raise FileExistsError(f'Refusing to overwrite sample output: {sample_id}')
    return paths


def write_generation_metadata(output_dir, metadata):
    destination = os.path.join(output_dir, 'generation.json')
    with open(destination + '.tmp', 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2)
        handle.write('\n')
    os.replace(destination + '.tmp', destination)



def set_seed(seed: int = 42, deterministic: bool = True):
    """
    Set random seeds for all relevant libraries to ensure reproducibility.

    Args:
        seed (int): The seed value to set.
        deterministic (bool): Whether to enable deterministic mode (affects CUDNN).

    Usage:
        set_seed(2025)
    """
    # Python built-in
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Set for multi-GPU as well





    print(f"[INFO] All seeds set to {seed}, deterministic={deterministic}")

def load_test_model(args, device):
    """Load test models"""
    print("Loading models...")

    # Create Hourglass Transformer model
    atten_layers = Decoder(
            dim = 1024,
            depth = 24,
            heads = 16,
            cross_attend = True,
            rotary_pos_emb = True,
            attn_flash = True,
            use_rmsnorm = True
        )
    base_model= TransformerWrapper(
                num_tokens = args.num_faces + args.n_discrete_size + 3 ,
                max_seq_len = 9600,
                attn_layers = atten_layers
            )
    # 8000 for original, 9600 for bug fix
    model = AutoregressiveWrapper(
                base_model, pad_value=args.num_faces + args.n_discrete_size + 2)

    # # Load pretrained weights
    if args.pretrained_weights:
        print(f"Loading pretrained weights from: {args.pretrained_weights}")
        # This run uses the user's trusted original archive, including Namespace metadata.
        checkpoint = torch.load(args.pretrained_weights, map_location='cpu', weights_only=False)

        model.load_state_dict(checkpoint["model"], strict=True)
        saved_args = checkpoint.get('args', {})
        if not isinstance(saved_args, dict):
            saved_args = vars(saved_args) if hasattr(saved_args, '__dict__') else {}
        args.checkpoint_metadata = {
            'strict_load': True, 'map_location': 'cpu', 'weights_only': False,
            'epoch': str(checkpoint.get('epoch')),
            'state_dict_entries': len(checkpoint['model']),
            'saved_args': {key: str(saved_args[key]) for key in
                           ('window_size', 'max_seq_len', 'n_discrete_size', 'num_faces', 'rope_theta')
                           if key in saved_args},
        }
        del checkpoint
        print("Model weights loaded successfully (strict=True, CPU load).", flush=True)

    model.to(device)
    model.eval()
    model=torch.compile(model)
    # Load DINO model
    dino_model, dino_loading_info = Dinov2Model.from_pretrained(
        args.dino_path, local_files_only=True, output_loading_info=True)
    args.dino_load_audit = {
        'path': args.dino_path, 'local_files_only': True,
        **{key: dino_loading_info.get(key, []) for key in
           ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')},
    }
    if any(args.dino_load_audit[key] for key in
           ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError(f'DINO checkpoint load is incomplete: {args.dino_load_audit}')
    dino_model.requires_grad_(False)
    dino_model.to(device=device, dtype=torch.float32)

    dino_model.eval()

    # Load point cloud encoder
    point_encoder = load_model(args.point_encoder_ckpt_path)
    args.point_encoder_load_audit = getattr(point_encoder, 'checkpoint_load_audit', None)
    point_encoder.requires_grad_(False)
    point_encoder.to(device)
    point_encoder.eval()

    # Create DINO image processor
    dino_img_processor = AutoImageProcessor.from_pretrained(args.dino_path, local_files_only=True)

    return model, dino_model, point_encoder, dino_img_processor


def process_condition_data(batch_data, dino_model, point_encoder, device, weight_dtype=torch.float32):
    """Process condition data"""
     # Process DINO features
    face_dino_imgs = batch_data["dino_imgs"]

    face_features = dino_model(
        face_dino_imgs.to(device)
    ).last_hidden_state
     # Process point cloud features
    pc_feature = point_encoder.encode_latents(
        batch_data["pc_normals"].to(device)
    )
    shape_latents = point_encoder.to_shape_latents(pc_feature[:, 1:])

    return face_features, pc_feature, shape_latents
def get_type_mask(tokens_to_generate, device, xyz_size=1024, face_nums=10144, group_size=4):
    end_idx = xyz_size + face_nums + 1
    vocab_size = xyz_size + face_nums + 3  # +3 for start, end, pad tokens
    fixed = os.environ.get('AP_AR_FIX') == '1'
    rows = group_size if fixed else tokens_to_generate
    type2mask = torch.full((rows, vocab_size), float("-inf"), device=device)

    for i in range(rows):
        # Key: i % group_size maps i to cyclic sequence [0, 1, 2, 3]
        position_in_group = i % group_size

        # First, second, third tokens can only be xyz type
        if position_in_group in [0, 1, 2]:
            type2mask[i, :xyz_size] = 0.0
        # Fourth token can only be face type
        elif position_in_group == 3:
            type2mask[i, xyz_size:xyz_size + face_nums] = 0.0

        # Legacy allows EOS everywhere; the fixed path only between points.
        if not fixed or position_in_group == 0:
            type2mask[i, end_idx] = 0.0

    return type2mask
def from_index_to_point(generated_ids, coord_bins=1024, bound_lower=None, bound_upper=None, output_path=None):
    """
    Convert generated token sequence to point cloud coordinates

    Args:
        generated_ids: Generated token sequence (batch_size, seq_len)
        coord_bins: Coordinate quantization level, default 512
        bound_lower: Global minimum boundary for denormalization
        bound_upper: Global maximum boundary for denormalization
        output_path: Path to save PLY file

    Returns:
        xyz_coords: Point cloud coordinates (N, 3)
        binding_values: Binding values (N,)
    """
    from avatarpointillist.argeometry.dataset.data_utils import save_ply

    generated_ids = generated_ids.cpu().numpy()
    batch_size, seq_len = generated_ids.shape

    # Subtract offset to restore original token range
    generated_ids = generated_ids

    # Group by 4, discard incomplete groups
    num_groups = seq_len // 4
    if num_groups == 0:
        print("Warning: No complete groups found in generated sequence")
        return None, None

    # Reshape to (batch_size, num_groups, 4)
    grouped_ids = generated_ids[:, :num_groups * 4].reshape(batch_size, num_groups, 4)

    # Process each batch
    all_xyz_coords = []
    all_binding_values = []

    for batch_idx in range(batch_size):
        batch_groups = grouped_ids[batch_idx]  # (num_groups, 4)

        # Skip first group (start token group)
        if num_groups > 1:
            point_groups = batch_groups[1:]  # Skip first group
        else:
            point_groups = batch_groups  # If only one group, also process

        xyz_coords = []
        binding_values = []

        for group in point_groups:
            # First 3 in each group are xyz coordinates, 4th is binding
            x_idx, y_idx, z_idx, binding_idx = group

            # Check if EOS token (1-2 = -1)
            if x_idx == -1 or y_idx == -1 or z_idx == -1 or binding_idx == -1:
                break  # Stop processing when encountering EOS token

            # Check if coordinates are in valid range [0, coord_bins-1]
            if (0 <= x_idx < coord_bins and
                0 <= y_idx < coord_bins and
                0 <= z_idx < coord_bins):

                # Convert quantized coordinates to normalized coordinates in [0,1] range
                x_norm = x_idx / (coord_bins - 1)
                y_norm = y_idx / (coord_bins - 1)
                z_norm = z_idx / (coord_bins - 1)

                xyz_coords.append([x_norm, y_norm, z_norm])
                binding_values.append(binding_idx-coord_bins)

        if len(xyz_coords) > 0:
            xyz_coords = np.array(xyz_coords)
            binding_values = np.array(binding_values)

            # Denormalize to original coordinate range
            if bound_lower is not None and bound_upper is not None:
                xyz_coords = xyz_coords * (bound_upper - bound_lower) + bound_lower

            all_xyz_coords.append(xyz_coords)
            all_binding_values.append(binding_values)

            print(f"Batch {batch_idx}: Generated {len(xyz_coords)} points")

            # Save PLY file
            if output_path is not None:
                ply_path = f"{output_path}_batch_{batch_idx}.ply"
                save_ply(ply_path, xyz_coords)
                print(f"Point cloud saved to: {ply_path}")
        else:
            print(f"Batch {batch_idx}: No valid points generated")
            all_xyz_coords.append(np.array([]).reshape(0, 3))
            all_binding_values.append(np.array([]))

    return all_xyz_coords, all_binding_values

def collate_fn(data):
    """Batch processing function"""
    dino_imgs = torch.stack([example["dino_img"] for example in data], dim=0)
    sequences = torch.stack([torch.from_numpy(example["sequence"]) for example in data], dim=0)
    pc_normals = torch.stack([torch.from_numpy(example["pc_normal"]) for example in data], dim=0)
    return {
        "sample_ids": [example['sample_id'] for example in data],
        "source_paths": [example['source_paths'] for example in data],
        "dino_imgs": dino_imgs,
        "sequences": sequences,
        "pc_normals": pc_normals
    }



def main():
    """Main function"""
    parser = argparse.ArgumentParser('Human AR Model Testing')
    parser.add_argument('--config_dir', type=str, default='configs/inference_ar.yaml', help='Path to config file')
    parser.add_argument('--pretrained_weights', type=str, default='pretrain_model/checkpoint_ar.pth', help='Path to pretrained model weights')
    # parser.add_argument('--test_data_path', type=str, required=True, help='Test data path')
    parser.add_argument('--output_dir', type=str, default='outputs/ar', help='Output directory')
    parser.add_argument('--max_length', type=int, default=120000, help='Maximum generation length')
    parser.add_argument('--window_size', type=int, default=9600, help='the original supported window is 9600')
    parser.add_argument('--fast_ar', action='store_true',
                        help='FP32 greedy single-GPU ring cache after the 9600-token window fills')
    add_height_rollback_options(parser)
    parser.add_argument('--file_path_test', type=str, default=None, help='Test data path')
    prefix = parser.add_mutually_exclusive_group()
    prefix.add_argument('--legacy_gt_prefix', action='store_true', help='Research only: prompt with GT from ply_path')
    prefix.add_argument('--prefix_path', type=str, default=None,
                        help='Raw geometry prefix (default sequence_mean_floor.npy), no ground truth required')
    parser.add_argument('--progress_seconds', type=float, default=30.0,
                        help='Seconds between completed-token progress log lines')
    parser.add_argument('--seed', type=int, default=0, help='Random seed; original default is zero')

    parser.add_argument('--topk', type=int, default=1, help='topk sampling')
    parser.add_argument('--topp', type=float, default=0.95, help='topp')
    parser.add_argument('--temp', type=float, default=0.0, help='temperature')
    # parser.add_argument('--batch_size', type=int, default=1, help='Batch size')

    args = parser.parse_args()
    if not args.legacy_gt_prefix and args.prefix_path is None:
        args.prefix_path = 'sequence_mean_floor.npy'
    os.environ.setdefault('AP_STABLE_INTERP', '1')
    os.environ.setdefault('AP_AR_FIX', '1')
    if args.window_size != 9600:
        parser.error('Only the 9600-token window is supported')
    if args.fast_ar:
        if args.window_size != 9600 or args.temp != 0 or os.getenv('AP_AR_GRAPH') == '1':
            parser.error('--fast_ar requires window 9600, temp 0 and AP_AR_GRAPH disabled')
    if args.max_length <= 0 or args.max_length % 4:
        parser.error('max_length must be positive and divisible by four')
    if args.progress_seconds <= 0:
        parser.error('progress_seconds must be positive')

    # Load config file
    print(f"Loading config from: {args.config_dir}")
    config = OmegaConf.load(args.config_dir)

    # Merge command line arguments and config file
    config.pretrained_weights = args.pretrained_weights
    config.config_dir = args.config_dir
    config.prefix_path = args.prefix_path
    config.progress_seconds = args.progress_seconds
    config.seed = args.seed
    # config.test_data_path = args.test_data_path
    config.output_dir = args.output_dir
    config.window_size = args.window_size
    config.max_length = args.max_length
    config.fast_ar = args.fast_ar
    config.height_rollback = args.height_rollback
    config.topk = args.topk
    config.topp = args.topp
    config.temp = args.temp
    if not args.file_path_test and not config.get('file_path_train'):
        parser.error('--file_path_test must specify an inference manifest')
    if args.file_path_test is not None:
        config.file_path_train = args.file_path_test
    # config.batch_size = args.batch_size

    # Convert to Namespace object
    args = argparse.Namespace(**config)
    set_seed(seed=args.seed)
    args.output_dir = os.path.realpath(os.path.expanduser(args.output_dir))
    resolved_paths = resolve_runtime_paths(args)
    prefix_metadata = None
    if args.prefix_path:
        _, prefix_metadata = load_prefix_tokens(args.prefix_path, args.n_discrete_size, args.num_faces)
        if prefix_metadata['prompt_tokens'] > 9600:
            raise ValueError('Explicit prompt exceeds the original effective window of 9600 tokens')
        print(f"[AR] prefix: {json.dumps(prefix_metadata)}", flush=True)
    rollback_source = 'default' if args.height_rollback is None else 'explicit'
    try:
        args.height_rollback = resolve_height_rollback(args, prefix_metadata)
    except ValueError as error:
        parser.error(str(error))
    if args.fast_ar or args.height_rollback:
        os.environ['AP_AR_FIX'] = '1'
    print(f"[AR] height_rollback={args.height_rollback} ({rollback_source})", flush=True)
    print(f"[AR] original effective window=9600; CLI/config window_size={args.window_size} "
          "is recorded but remains unused, as in the original source", flush=True)
    print(f"[AR] resolved assets: {json.dumps(resolved_paths)}", flush=True)
    ar_fixed = os.environ.get('AP_AR_FIX') == '1'
    print(f"[AR] AP_AR_FIX={int(ar_fixed)}; EOS at point boundaries={ar_fixed}", flush=True)
    code_paths = [__file__, ar_generation.__file__,
                  os.path.join(os.path.dirname(__file__), 'ar_output_audit.py'),
                  os.path.join(os.path.dirname(__file__), 'avatarpointillist/argeometry/Transformer/point_generation.py'),
                  os.path.join(os.path.dirname(__file__), 'avatarpointillist/argeometry/Transformer/full_window_graph.py'),
                  os.path.join(os.path.dirname(__file__), 'check_ar_prefix.py'),
                  os.path.join(os.path.dirname(__file__), 'avatarpointillist/argeometry/dataset/datasetgpt_test.py')]
    if args.fast_ar:
        from avatarpointillist.argeometry.Transformer import fast_window, decoder, transformerwarper
        code_paths.extend([fast_window.__file__, decoder.__file__, transformerwarper.__file__])
        if os.getenv('AP_AR_QUERY_LIB'):
            from avatarpointillist.argeometry.Transformer import single_query
            code_paths.extend([single_query.__file__, single_query.__file__[:-3] + '.cu',
                               os.environ['AP_AR_QUERY_LIB']])
    code_hashes = {}
    for code_path in code_paths:
        with open(code_path, 'rb') as handle:
            code_hashes[os.path.realpath(code_path)] = hashlib.sha256(handle.read()).hexdigest()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    human_model_path =args.flame_base_path
    flame_model_new  = FlameHead(
        300,
        100,
        flame_model_path=f'{human_model_path}/flame2023.pkl',
        flame_lmk_embedding_path=f"{human_model_path}/landmark_embedding_with_eyes.npy",
        flame_template_mesh_path=f"{human_model_path}/head_template_mesh.obj",
        flame_mask_path=f"{human_model_path}/FLAME_masks.pkl"

    )
    flame_model_new = flame_model_new.cuda()
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load models
    model, dino_model, point_encoder, dino_img_processor = load_test_model(args, device)

    # Create test dataset
    print("Creating test dataset...")
    test_dataset = DataHeadARGPTTest(args, device=device, test=True)

    # Create data loader
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        collate_fn=collate_fn,
        shuffle=False,
        drop_last=False
    )

    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Number of test batches: {len(test_dataloader)}")

    # Start testing
    print("Starting test...")
    model.eval()

    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float32):

        for batch_idx, batch_data in enumerate(tqdm(test_dataloader, desc="Processing batches", unit="batch")):
            sample_id = batch_data['sample_ids'][0]
            sample_output_dir = os.path.join(args.output_dir, sample_id)
            os.makedirs(sample_output_dir, exist_ok=False)
            stem = f"topk_{args.topk}_topp_{args.topp}_temp_{args.temp}"
            output_path = os.path.join(sample_output_dir, stem + '.npy')
            output_path_embe = os.path.join(sample_output_dir, stem + '_embed.npy')
            metadata = {
                'sample_id': sample_id, 'status': 'conditioning',
                'original_source_base_commit': '15c57c5ac2da940c8639f1b42ef3fa3932be6c79',
                'resolved_paths': resolved_paths, 'source_paths': batch_data['source_paths'][0],
                'code_sha256': code_hashes, 'checkpoint': args.checkpoint_metadata,
                'dino_load_audit': args.dino_load_audit,
                'point_encoder_load_audit': args.point_encoder_load_audit,
                'prefix': prefix_metadata,
                'prompt_mode': 'explicit_npy' if args.prefix_path else 'original_gt_first_4000',
                'parameters': {
                    'seed': args.seed, 'max_new_tokens': args.max_length,
                    'window_size_cli': args.window_size, 'window_size_effective': 9600,
                    'temperature': args.temp, 'topk': args.topk,
                    'topp_argument': args.topp, 'topp_used': False,
                    'compile': True, 'AP_AR_FIX': ar_fixed, 'fast_ar': args.fast_ar,
                    'height_rollback': args.height_rollback,
                    'height_rollback_source': rollback_source,
                    'eos_stop_enabled': ar_fixed,
                    'eos_allowed_at_all_token_positions': not ar_fixed,
                    'n_discrete_size': args.n_discrete_size, 'num_faces': args.num_faces,
                    'global_min': list(args.global_min), 'global_max': list(args.global_max),
                    'n_sample_points': args.n_sample_points,
                },
                'ar_feature_file': stem + '_embed.npy',
            }
            write_generation_metadata(sample_output_dir, metadata)
            sample_start = time.monotonic()
            try:
                tqdm.write(f"[AR] sample={sample_id}; processing conditions")
                face_features, pc_feature, shape_latents = process_condition_data(
                    batch_data, dino_model, point_encoder, device
                )
                # Explicit prefix is already exactly four BOS plus raw geometry tokens.
                # Without prefix_path, preserve the original first-4000-token GT prompt.
                prompts = (batch_data['sequences'] if args.prefix_path else
                           batch_data['sequences'][:, :4000]).to(device)
                metadata['prompt_tokens'] = int(prompts.shape[1])
                metadata['status'] = 'generating'
                write_generation_metadata(sample_output_dir, metadata)
                type_mask = get_type_mask(args.max_length, device,
                                          xyz_size=args.n_discrete_size, face_nums=args.num_faces)
                original_progress = ar_generation.tqdm
                ar_generation.tqdm = partial(generation_progress, interval=args.progress_seconds)
                try:
                    # The opt-in path stops only between complete xyz/binding points.
                    generated_ids, out_embedding = model.generate(
                        prompts, args.max_length, temperature=args.temp,
                        eos_token=(args.n_discrete_size + args.num_faces + 1) if ar_fixed else None,
                        type2mask=type_mask, filter_kwargs={"k": args.topk},
                        face_features=face_features, pc_feature=pc_feature,
                        shape_latents=shape_latents, **({'fast_ar': True} if args.fast_ar else {}),
                        **({'height_rollback': True} if args.height_rollback else {})
                    )
                finally:
                    ar_generation.tqdm = original_progress

                ids_numpy = generated_ids.cpu().numpy()
                np.save(output_path, ids_numpy)
                np.save(output_path_embe, out_embedding.cpu().numpy())
                metadata['eos_present'] = bool((ids_numpy == args.n_discrete_size + args.num_faces + 1).any())
                if ar_fixed:
                    metadata['generation'] = dict(model.last_generation_info)
                metadata['status'] = 'validating_decoder_contract'
                write_generation_metadata(sample_output_dir, metadata)
                if ar_fixed:
                    metadata['decoder_contract'] = validate_fixed_output(
                        ids_numpy, tuple(out_embedding.shape), prompts.cpu().numpy(),
                        args.max_length, metadata['generation'], args.n_discrete_size, args.num_faces)
                else:
                    metadata['decoder_contract'] = validate_output_contract(
                        ids_numpy, tuple(out_embedding.shape), prompts.cpu().numpy(),
                        args.max_length, args.n_discrete_size, args.num_faces)
                metadata['duplicate_audit'] = audit_duplicates(ids_numpy, prompts.shape[1])
                tqdm.write(f"[AR] tokens={tuple(generated_ids.shape)}, features={tuple(out_embedding.shape)}")
                xyz_coords_list, binding_values_list = from_index_to_point(
                    generated_ids,
                    coord_bins=args.n_discrete_size,
                    bound_lower=np.array(args.global_min, dtype=np.float32),
                    bound_upper=np.array(args.global_max, dtype=np.float32),
                    output_path=os.path.join(sample_output_dir, stem)
                )
                for xyz_coords, binding_values in zip(xyz_coords_list, binding_values_list):
                    if len(xyz_coords) != metadata['decoder_contract']['num_points']:
                        raise ValueError('Original point conversion and decoder feature counts disagree')
                    point_cloud_data = {'xyz': xyz_coords, 'binding': binding_values}
                    with torch.no_grad():
                        gs_xyz = torch.from_numpy(point_cloud_data['xyz']).float().to(device)
                        gs_binding = torch.from_numpy(point_cloud_data['binding']).long().to(device)
                        my_lbs_weights, my_shapedirs_up = flame_model_new.calculate_interpolated_properties(
                            my_v_cano=gs_xyz, face_indices_for_my_points=gs_binding)
                        my_lbs_weights = my_lbs_weights.cpu().numpy()
                        my_shapedirs_up = my_shapedirs_up.cpu().numpy()
                    np.savez(os.path.join(sample_output_dir, 'gs_interp.npz'),
                             my_lbs_weights=my_lbs_weights, my_shapedirs_up=my_shapedirs_up)
                    np.save(os.path.join(sample_output_dir, 'new_point_data.npy'), point_cloud_data)
                metadata['num_points'] = metadata['decoder_contract']['num_points']
                metadata['elapsed_seconds'] = time.monotonic() - sample_start
                metadata['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
                metadata['status'] = 'complete'
                write_generation_metadata(sample_output_dir, metadata)
                tqdm.write(f"[AR] complete sample={sample_id}, points={metadata['num_points']}, output={sample_output_dir}")
            except Exception as error:
                metadata['failed_phase'] = metadata['status']
                metadata['status'] = 'failed'
                metadata['error'] = f'{type(error).__name__}: {error}'
                metadata['elapsed_seconds'] = time.monotonic() - sample_start
                write_generation_metadata(sample_output_dir, metadata)
                raise

    print("Test completed!")


if __name__ == "__main__":
    main()
