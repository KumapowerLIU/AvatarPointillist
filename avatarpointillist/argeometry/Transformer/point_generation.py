"""Opt-in cached point generation; preserves the legacy predictor-feature shift.

The default uses the original transformer's full sliding token window.
fast_ar switches to a guarded ring cache only after the window fills.
"""
import os
from statistics import median

import torch
import torch.nn.functional as F


class _HeightRollback:
    """Confirm a persistent Y discontinuity before replaying its local neighborhood."""

    start, end = 330, 2000  # zero-based generated points, excluding the prompt
    span, jump, shift = 16, 24, 128

    def __init__(self, prompt_len, seq_len, window, temperature):
        if temperature != 0.:
            raise ValueError('Height rollback requires greedy decoding')
        # The first ring step evicts history. All possible replays must precede it.
        self.limit = min(seq_len // 4, self.end + self.span - 1)
        if prompt_len + 4 * self.limit > window:
            raise ValueError('Height rollback needs the detection range inside the first window')
        self.offset = prompt_len // 4 - 1
        self.ys = []
        self.repair_end = 0
        self.report = dict(start=self.start, end_exclusive=self.end, span=self.span,
                           jump=self.jump, shift=self.shift, rewinds=[], changes=[])

    def observe(self, j, sample, logits):
        """Return (selected Y, optional rewind point), using generated indices internally."""
        if j != len(self.ys):
            raise RuntimeError('Height history out of sync')
        y = int(sample.item())
        if j < self.repair_end:
            previous = self.ys[-1]
            if j == self.repair_end - self.span and y != self.report['rewinds'][-1]['greedy']:
                raise RuntimeError('Greedy Y changed before applying replay constraint')
            if abs(y - previous) > self.jump:
                lo, hi = max(0, previous - 1), min(logits.shape[-1], previous + self.jump + 1)
                scores = logits[:, lo:hi]
                if not torch.isfinite(scores.max()).item():
                    raise RuntimeError('No valid Y inside the replay constraint')
                sample = scores.argmax(dim=-1, keepdim=True) + lo
                selected = int(sample.item())
                self.report['changes'].append(dict(point=self.offset + j, previous=previous,
                                                   greedy=y, selected=selected))
                y = selected
        self.ys.append(y)

        # Include the suspect Y in the right-hand block. Never roll back a repaired
        # point, so successive replay regions are disjoint and progress is bounded.
        k = j + 1 - self.span
        if k >= max(self.start, self.repair_end) and abs(self.ys[k] - self.ys[k - 1]) > self.jump:
            before = median(self.ys[k - self.span:k])
            after = median(self.ys[k:])
            if abs(after - before) > self.shift:
                event = dict(point=self.offset + k, confirmed_at=self.offset + j,
                             previous=self.ys[k - 1], greedy=self.ys[k], before=before, after=after)
                self.report['rewinds'].append(event)
                print('[AR] height rollback', event, flush=True)
                self.repair_end = j + 1
                del self.ys[k:]
                return None, k
        return sample, None


def _truncate_self_attention(cache, current, keep):
    """Rewind pre-window self KV only. Cross KV contains fixed image and shape context."""
    if cache is None or cache.cache_length != current or not 0 < keep < current:
        raise RuntimeError('Cannot rewind a shifted or inconsistent AR cache')
    layers = [layer for layer in cache.attn_intermediates if layer.layer_type == 'a']
    if not layers or any(t.shape[-2] != current for layer in layers for t in layer.cached_kv):
        raise RuntimeError('Unexpected self-attention KV length during rollback')
    for layer in layers:
        layer.cached_kv = [t[..., :keep, :] for t in layer.cached_kv]
    cache.cache_length = keep


@torch.no_grad()
def generate_points(owner, prompts, seq_len, *, eos_token, temperature,
                    filter_logits_fn, filter_kwargs, type2mask, face_features,
                    pc_feature, shape_latents, progress, fast_ar=False, height_rollback=False, **kwargs):
    if not isinstance(prompts, torch.Tensor) or prompts.ndim != 2 or prompts.shape[0] != 1:
        raise ValueError('AP_AR_FIX requires one unpadded tensor prompt')
    prompt_len = prompts.shape[1]
    if prompt_len < 4 or prompt_len % 4 or seq_len <= 0 or seq_len % 4:
        raise ValueError('AP_AR_FIX requires complete four-token prompt and cap groups')
    if prompt_len > owner.max_seq_len or not owner.net.can_cache_kv:
        raise ValueError('AP_AR_FIX requires a cacheable prompt within the model window')
    if type2mask is None or type2mask.shape[0] not in (4, seq_len):
        raise ValueError('Expected a four-row cyclic mask or the legacy full mask')
    if not owner.net.can_cache_kv_outside_max_seq_len and prompt_len + seq_len > owner.max_seq_len:
        raise ValueError('Model cannot cache beyond its positional window')

    guard = (_HeightRollback(prompt_len, seq_len, owner.max_seq_len, temperature)
             if height_rollback else None)
    context = torch.cat((owner.dino_embedder(face_features),
                         owner.process_point_feature_michelangelo(pc_feature, shape_latents)), dim=1)
    blocked_masks = type2mask == float('-inf') if type2mask.shape[0] == 4 else None
    # These are output buffers, never transformer activations or KV storage.
    tokens = prompts.new_empty((1, prompt_len + seq_len))
    tokens[:, :prompt_len].copy_(prompts)
    token_count, feature_count = prompt_len, 0
    features = cache = None
    stop_reason, eos_step = 'token_cap', None
    forward_calls = 0
    graph = None
    fast = None
    fast_checks = 0
    if fast_ar:
        if (not prompts.is_cuda or kwargs or temperature != 0. or owner.max_seq_len != 9600
                or os.getenv('AP_AR_GRAPH') == '1'):
            raise ValueError('fast_ar requires the original greedy CUDA 9600-window path')
        from .fast_window import FastWindow, same_bits
    if os.getenv('AP_AR_GRAPH') == '1' and prompts.is_cuda and not kwargs and temperature == 0.:
        from .full_window_graph import FullWindowGraphStep
        graph = FullWindowGraphStep(owner.net, validation_steps=8, max_extra_bytes=16*1024**3)
        graph.report['connected_to_generator'] = True
    # Report progress once per logical token, even when a suffix is regenerated.
    steps = iter(progress(range(seq_len)))
    furthest = -1
    while True:
        step = token_count - prompt_len
        if step > furthest:
            if next(steps, None) is None:
                break
            furthest = step
        out = tokens[:, :token_count]
        x = out if step == 0 else out[:, -owner.max_seq_len:]
        if cache is not None:
            for inter in cache.attn_intermediates:
                if inter.layer_type == 'a':
                    inter.cached_kv = [value[..., -(owner.max_seq_len - 1):, :]
                                       for value in inter.cached_kv]
        if fast_ar and x.shape[1] == 9600 and (cache is not None or fast is not None):
            last_id = x[:, -1:]
            if fast is None:
                fast = FastWindow(owner.net, cache, last_id, start=owner.max_seq_len - 2)
            logits, embedding = fast.step(last_id)
            if fast_checks < 8:
                (ref_logits, ref_emb), cache = owner.net(
                    x, context=context, return_intermediates=True,
                    return_logits_and_embeddings=True, cache=cache, seq_start_pos=None)
                if not (same_bits(logits, ref_logits) and same_bits(embedding, ref_emb)
                        and fast.matches_cache(cache)):
                    raise RuntimeError(f'Fast AR mismatch at step {step}, refusing changed predictions')
                fast_checks += 1
                if fast_checks == 8:
                    cache = None
                    print('[AR] ring cache verified across wrap, continuing with CUDA Graph', flush=True)
        elif graph is not None and x.shape[1] == 9600 and cache is not None and not graph.disabled:
            (logits, embedding), cache = graph.step(x, context=context, cache=cache)
            if graph.report['status'] == 'validated_not_enabled':
                try:
                    graph.enable_replay(min_speedup=1.10)
                except RuntimeError as error:
                    graph._disable(str(error))
            if graph.disabled or graph.report['status'] == 'not_probed':
                if not graph.disabled:
                    graph._disable('Unexpected full window layout')
                print('[AR] CUDA graph fallback', graph.report, flush=True)
            elif graph.active and 'enabled_step' not in graph.report:
                graph.report['enabled_step'] = step + 1
                print('[AR] CUDA graph verified', graph.report, flush=True)
        else:
            (logits, embedding), cache = owner.net(
                x, context=context, return_intermediates=True,
                return_logits_and_embeddings=True, cache=cache, seq_start_pos=None, **kwargs)
        forward_calls += 1
        expected_rows = prompt_len if step == 0 else 1
        if embedding.ndim != 3 or embedding.shape[:2] != (1, expected_rows):
            raise ValueError('Unexpected cached predictor-feature shape')
        if features is None:
            features = embedding.new_empty((1, prompt_len + seq_len - 1, embedding.shape[-1]))
        features[:, feature_count:feature_count + expected_rows].copy_(embedding)
        feature_count += expected_rows

        blocked = blocked_masks[step % 4] if blocked_masks is not None else type2mask[step] == float('-inf')
        logits = logits[:, -1].masked_fill(blocked, float('-inf'))
        boundary = step % 4 == 0
        if eos_token is not None and not boundary:
            logits[:, eos_token] = float('-inf')
        if temperature == 0.:
            sample = logits.argmax(dim=-1, keepdim=True)
            if guard is not None and step % 4 == 1 and step // 4 < guard.limit:
                sample, rewind = guard.observe(step // 4, sample, logits)
                if rewind is not None:
                    # Keep the point's X in tokens. Re-feed it to predict Y, so
                    # both KV and predictors must end immediately *before* X.
                    keep = prompt_len + 4 * rewind
                    _truncate_self_attention(cache, token_count, keep)
                    feature_count, token_count = keep, keep + 1
                    continue
        else:
            filtered = filter_logits_fn(logits, **filter_kwargs)
            sample = torch.multinomial(F.softmax(filtered / temperature, dim=-1), 1)
        # One scalar check per point; never scan the growing output on the GPU.
        if eos_token is not None and boundary and sample.item() == eos_token:
            stop_reason, eos_step = 'eos', step
            break
        tokens[:, token_count:token_count + 1].copy_(sample)
        token_count += 1

    # EOS itself is not geometry. Its prediction consumed the final binding's
    # state: omit that one row to retain the original ids-1 / features[3:] rule.
    if feature_count != token_count - 1 + int(stop_reason == 'eos'):
        raise RuntimeError('AR predictors are out of sync with the output tokens')
    feature_count = token_count - 1
    owner.last_generation_info = {
        'implementation': 'fp32_ring_v1' if fast is not None else 'point_buffer_v1',
        'fast_ar_exact_steps': fast_checks, 'stop_reason': stop_reason,
        'single_query_cuda': bool(fast is not None and os.getenv('AP_AR_QUERY_LIB')),
        'eos_prediction_step': eos_step, 'eos_token': eos_token,
        'prompt_tokens': prompt_len, 'actual_new_tokens': token_count - prompt_len,
        'max_new_tokens': seq_len, 'forward_calls': forward_calls,
        'window_size': owner.max_seq_len, 'feature_rows': feature_count,
        'eos_exported': False, 'point_order_preserved': True,
        'cuda_graph': graph.report if graph is not None else None,
    }
    if guard is not None:
        owner.last_generation_info['height_rollback'] = guard.report
    return tokens[:, :token_count], features[:, :feature_count]
