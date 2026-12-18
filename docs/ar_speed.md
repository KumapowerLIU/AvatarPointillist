# Fast AR inference on one H100

Use `--fast` with [the local demo](../README.md#run-one-head) or [the inference CLI](inference.md#run-in-stages) to accelerate autoregressive geometry generation. Both paths keep the same weights, FP32 arithmetic, greedy sampling, 9,600-token window, point-boundary EOS checks and predictor features for the Gaussian decoder. Use the standard path on other GPU architectures.

## Historical benchmark

We measured generation of 120,000 new tokens on one H100 80 GB HBM3 **before height rollback became the default**. Each fast run used one portrait and was timed once. The baseline times come from earlier complete runs. Timing covers conditioning, token generation and export. It excludes loading weights, fitting the identity and Gaussian decoding.

| Portrait | Baseline (s) | Fast AR (s) | Speedup |
| --- | ---: | ---: | ---: |
| `148_EMO-1` | 4,428.52 | 1,043.58 | 4.24× |
| `097_EMO-3` | 4,410.00 | 1,042.39 | 4.23× |
| `076_FREE` | 4,634.81 | 1,043.02 | Excluded |

Fast AR averaged **17 min 23 s** across the three portraits. For the first two, dividing total baseline time by total fast time gives **4.24×** speedup, or 76.4% less elapsed time. Those baseline runs tried the earlier CUDA Graph implementation and fell back to eager execution after a short test. The historical `076_FREE` run disabled EOS stopping. Its sequence contained no EOS, so we compared the saved outputs but excluded its timing from the speedup.

For each portrait, 121,000 tokens, 120,999 FP32 predictor rows and 32 raw render frames matched bit for bit. Raw and canonical Gaussian exports had identical hashes across the two paths. All 51 videos decoded fully and matched their respective SHA-256 digests. Both decoder runs used stable interpolation, triangle binding and AR features. The comparison excluded a legacy interpolation file in the older `076_FREE` directory. Each portrait had only two captured poses. These checks apply to the tested inputs and environment.

## Run the fast path

Use [the reference environment](setup.md#h100-fast-path) on Linux with PyTorch 2.6.0+cu124, Triton 3.2.0, CUDA toolkit 12.4 and one visible SM90 device. Prepare the model files, FLAME assets and inputs before starting. The launcher uses the GPU you expose and does not allocate one.

To time AR alone, prepare one portrait and its matching FLAME shape per [input manifest](../configs/example_inference.json). Run each case separately with seed 0 from the repository root.

```bash
bash scripts/run_fast_ar.sh \
  --config_dir configs/inference_ar.yaml \
  --file_path_test configs/example_inference.json \
  --pretrained_weights pretrain_model/checkpoint_ar.pth \
  --prefix_path sequence_mean_floor.npy \
  --output_dir outputs/my-fast-run/ar \
  --window_size 9600 --max_length 120000 --seed 0 --temp 0 --topk 1 --topp 0.95
```

Use a fresh output directory. The launcher refuses to overwrite an existing sample. Load only trusted checkpoints and native libraries.

- **Full acceleration.** The launcher builds the single-query attention library with [build_ar_query.sh](../scripts/build_ar_query.sh) unless `AP_AR_QUERY_LIB` is already set. Keep `--fmad=false` and avoid fast math. To reuse a build, export the library path as shown [below](#verify-a-run).
- **PyTorch attention.** Leave `AP_AR_QUERY_LIB` unset and call `python test_ar.py --fast_ar` directly with the same arguments. This uses a ring buffer, fused RoPE and CUDA Graph replay. This combination has only had a short full-window test.
- **Reference baseline.** Run `python test_ar.py` without `--fast_ar` and set `AP_AR_FIX=1 AP_STABLE_INTERP=1 AP_AR_GRAPH=0`. The older cache-copy experiment (`AP_AR_GRAPH=1`) is incompatible with either accelerated path.

## Height rollback

The generator checks for a persistent vertical jump early in the point sequence. It enables rollback by default when the SHA-256 digest matches the standard `sequence_mean_floor.npy` and the settings match the reference prompt of 249 points, four BOS tokens, 1,024 coordinate bins, a 9,600-token window and temperature zero. Moving or renaming the file leaves the digest unchanged. Omitting `--prefix_path` selects the standard prefix.

For a controlled comparison, use the same policy on both runs. Pass `--no-height-rollback` to both runs to reproduce the historical benchmark policy. The lower-level `test_ar.py` and `run_fast_ar.sh` also accept `--no_height_rollback`. A custom prefix with compatible dimensions and settings can opt in with `--height_rollback`. Custom prefixes, ground-truth prompts and non-greedy sampling do not enable rollback automatically.

1. **Detect.** Consider newly generated points 330 through 1,999, indexed from zero. These correspond to points 579 through 2,248 including the prefix. If the absolute change in Y exceeds 24 bins, compare the median of the preceding 16 heights with the median of the 16 heights starting at the candidate. Rewind only if the medians differ by more than 128 bins. Leave the candidate alone if EOS or the token cap prevents confirmation.
2. **Rewind.** Retain the candidate's X token. Truncate every self-attention KV cache, the cache length and predictor features to just before X. Reuse the fixed image and shape context. Feed X again and check that the unconstrained greedy Y prediction matches the original. Each rewind adds 61 forward passes, including the prediction of the final Y used for confirmation.
3. **Replay.** Regenerate 16 points. Only when the absolute height jump still exceeds 24 bins, choose the highest-scoring Y in the intersection of the valid coordinate range and `[previous Y − 1, previous Y + 24]`. Generate all other tokens as usual. Repair ranges never overlap. The last possible repair is point 2,263 including the prefix, before the first window shift.

Inspect these fields in `generation.json`.

| Field | Meaning |
| --- | --- |
| `parameters.height_rollback` | Whether rollback was enabled |
| `parameters.height_rollback_source` | Default policy or explicit flag |
| `generation.height_rollback.rewinds` | Candidate and confirmation indices and the two medians |
| `generation.height_rollback.changes` | Greedy and selected Y values for each changed prediction |

The last two fields appear when rollback is enabled and use zero-based point indices including the prefix. When no rewind occurs, compare all tokens and features to the unconstrained run. After a rewind, compare the common prefix through the first divergent prediction, then inspect the rendered views and driven expressions. The thresholds come from a small portrait sample. Reassess them when changing preprocessing, point order or the prompt.

## Verify a run

```bash
# Check rollback, transient spikes, EOS, window shifts and predictor alignment on CPU.
CUDA_VISIBLE_DEVICES='' python tests/test_height_rollback.py -v

# Check the attention kernel on one allocated H100.
export AP_AR_QUERY_LIB=$(bash scripts/build_ar_query.sh)
python scripts/check_single_query.py "$AP_AR_QUERY_LIB" --out outputs/attention-check.json

# Compare completed samples with matching settings.
python scripts/compare_ar_speed.py outputs/my-baseline/ar/148_EMO-1 \
  outputs/my-fast-run/ar/148_EMO-1
```

The comparison exits with a nonzero status for any token or feature bit mismatch. Use `--prefix-only` for a shorter regression run. It omits the speedup. A full-window microbenchmark measures only the forward pass with fixed inputs and the same initial cache. End-to-end AR timings come from `generation.json`.

For a full pipeline comparison, use [staged inference](inference.md#run-in-stages) to generate each run and decode it with the same portrait, mask and motion directory. Check `diagnostics/input_contract.json`. The decoder skips three leading predictor rows, then consumes four rows per point. For the two-pose reference motion, use `--stage verify` to check all cameras and inspect the [rendered results](verification.md).

## How the fast path works

- **Window transition.** The prompt has 1,000 tokens. Without rewinds, the first 8,600 forward passes use the original generator. Pass 8,601 uses 9,599 history rows and the current row, filling the window.
- **Ring cache.** All 24 self-attention layers store K and V before rotary position encoding. Each step overwrites one slot, reads keys in chronological order and reapplies RoPE at positions 0 through 9,599. The current query uses position 9,599. Cross-attention reuses 514 conditioning rows. CUDA Graph replay handles subsequent steps.
- **Single-query attention.** The CUDA kernel uses blocks of 64 positions. It preserves the original multiply-add grouping, block maxima, denominator accumulation and normalization order. See [PyTorch 2.6 attention](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h) and [CUTLASS FastF32](https://github.com/NVIDIA/cutlass/blob/bbe579a9e3beb6ea6626d9227ec32d0dae119a49/include/cutlass/gemm/warp/mma_tensor_op_fast_f32.h).
- **Transition checks.** For eight consecutive steps spanning the ring boundary, compare logits, predictor features and every layer's self- and cross-attention caches. Any discrepancy stops the run. This check covers the transition only. Each portrait gets a fresh cache.

The fast path preserves the generation cap, window length and precision. It does not deduplicate points or use speculative decoding. Verify other devices, backends, weights, prompts and identities separately.
