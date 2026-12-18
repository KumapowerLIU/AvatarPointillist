"""Opt-in CUDA graph for full-window decoding, guarded by equality and timings.

Until enable_replay() passes the gates every returned result is eager.

The original model concatenates KV rather than updating fixed storage. This
adapter therefore copies every self AND cross KV into fixed graph inputs. The
copy cost and graph pool can outweigh launch savings; the timing/memory gates
are required. Outputs share graph tensor storage and must be consumed before
the next step, as the point generator already does for embeddings and logits.
"""
import copy
import dataclasses
import torch


def cache_signature(cache):
    return tuple((inter.layer_type, tuple((tuple(v.shape), v.dtype, v.device)
                 for v in inter.cached_kv)) for inter in cache.attn_intermediates)


def clone_cache_inputs(cache):
    result = copy.copy(cache)
    result.attn_intermediates = []
    for inter in cache.attn_intermediates:
        item = copy.copy(inter)
        item.cached_kv = tuple(v.detach().clone() for v in inter.cached_kv)
        result.attn_intermediates.append(item)
    return result


def copy_cache_inputs(destination, source):
    if cache_signature(destination) != cache_signature(source):
        raise ValueError('KV cache layout changed')
    destination.cache_length = source.cache_length
    for target, original in zip(destination.attn_intermediates, source.attn_intermediates):
        for target_value, original_value in zip(target.cached_kv, original.cached_kv):
            target_value.copy_(original_value)


def fresh_output_containers(value):
    """Protect captured objects from the generator's in-place KV-list rebinding."""
    if isinstance(value, torch.Tensor):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        result = copy.copy(value)
        for field in dataclasses.fields(value):
            setattr(result, field.name, fresh_output_containers(getattr(value, field.name)))
        return result
    if isinstance(value, list):
        return [fresh_output_containers(v) for v in value]
    if isinstance(value, tuple):
        return tuple(fresh_output_containers(v) for v in value)
    if isinstance(value, dict):
        return {k: fresh_output_containers(v) for k, v in value.items()}
    return value


def exact_outputs_equal(left, right):
    if not all(torch.equal(a, b) for a, b in zip(left[0], right[0])):
        return False
    if (left[1].cache_length != right[1].cache_length or
            cache_signature(left[1]) != cache_signature(right[1])):
        return False
    return all(torch.equal(a, b)
               for li, ri in zip(left[1].attn_intermediates, right[1].attn_intermediates)
               for a, b in zip(li.cached_kv, ri.cached_kv))


class FullWindowGraphStep:
    """Original net(x, context, cache) signature, restricted to its default path.

    Probe on at least three consecutive real steps; only then enable_replay().
    Eligibility: eval, FP32, one CUDA sample, full 9600 input, 9599 self KV,
    fixed cross KV. Sampling/EOS remain outside the graph. The default window
    must not be changed for the production model; small CPU tests use 8.
    """
    def __init__(self, net, *, window_size=9600, validation_steps=3,
                 max_extra_bytes=8 * 1024**3):
        if validation_steps < 3:
            raise ValueError('Require at least three consecutive exact replay checks')
        self.net, self.window = net, window_size
        self.validation_steps, self.max_extra_bytes = validation_steps, max_extra_bytes
        self.active = self.disabled = False
        self.graph = self.static_cache = self.static_x = self.static_context = self.outputs = None
        self.report = {'status': 'not_probed', 'exact_steps': 0,
                       'eager_ms': [], 'graph_with_copies_ms': [],
                       'precision': 'float32', 'connected_to_generator': False}

    def _eager(self, x, context, cache):
        return self.net(x, context=context, cache=cache, seq_start_pos=None,
                        return_intermediates=True, return_logits_and_embeddings=True)

    def _eligible(self, x, context, cache):
        if x.device.type != 'cuda' or context.device != x.device or context.dtype != torch.float32:
            return False
        if self.net.training or x.shape != (1, self.window) or cache is None:
            return False
        if getattr(self.net, 'max_seq_len', None) != self.window:
            return False
        if self.graph is None and any(p.dtype != torch.float32 for p in self.net.parameters()):
            return False
        layers = cache.attn_intermediates
        if not layers or not any(i.layer_type == 'c' for i in layers):
            return False
        return all(i.layer_type in ('a', 'c') and len(i.cached_kv) == 2 and
                   all(v.dtype == torch.float32 and v.device == x.device and
                       v.shape[0] == 1 and (i.layer_type != 'a' or v.shape[-2] == self.window - 1)
                       for v in i.cached_kv) for i in layers)

    def _disable(self, reason):
        self.active, self.disabled = False, True
        self.report.update(status='eager_fallback', reason=reason)
        # Never empty the global allocator cache or disturb other work.
        self.graph = self.static_cache = self.static_x = self.static_context = self.outputs = None

    def _prepare(self, x, context, cache):
        kv_bytes = sum(v.numel() * v.element_size()
                       for inter in cache.attn_intermediates for v in inter.cached_kv)
        self.report['extra_input_kv_bytes'] = kv_bytes
        free_bytes, _ = torch.cuda.mem_get_info(x.device)
        if free_bytes < 3 * kv_bytes + 1024**3:
            raise RuntimeError('Insufficient free memory for conservative graph probe')
        before = torch.cuda.memory_allocated(x.device)
        reserved_before = torch.cuda.memory_reserved(x.device)
        self.static_x, self.static_context = x.clone(), context.clone()
        self.static_cache = clone_cache_inputs(cache)
        # Capture only on an explicit side stream after fixed-shape warmup.
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                warm = self._eager(self.static_x, self.static_context, self.static_cache)
            del warm
        torch.cuda.current_stream(x.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self._eager(self.static_x, self.static_context, self.static_cache)
        torch.cuda.current_stream(x.device).wait_stream(stream)
        self.report['extra_allocated_bytes'] = torch.cuda.memory_allocated(x.device) - before
        self.report['extra_reserved_bytes'] = torch.cuda.memory_reserved(x.device) - reserved_before
        if max(self.report['extra_allocated_bytes'], self.report['extra_reserved_bytes']) > self.max_extra_bytes:
            raise RuntimeError('Graph exceeded the configured additional-memory budget')

    def _replay(self, x, context, cache):
        self._replay_started = False
        if x.shape != self.static_x.shape or context.shape != self.static_context.shape:
            raise ValueError('Input layout changed')
        self.static_x.copy_(x)
        self.static_context.copy_(context)
        copy_cache_inputs(self.static_cache, cache)
        self._replay_started = True
        self.graph.replay()
        result = fresh_output_containers(self.outputs)
        # Not part of arithmetic: default decoder uses this integer only for
        # the returned metadata; RoPE still uses arange(full_window), offset 0.
        result[1].cache_length = cache.cache_length + 1
        return result

    @staticmethod
    def _timed(fn):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        output = fn()
        end.record()
        end.synchronize()
        return output, start.elapsed_time(end)

    @torch.no_grad()
    def step(self, x, *, context, cache):
        if self.disabled or not self._eligible(x, context, cache):
            return self._eager(x, context, cache)
        if self.active:
            # Stage first: if replay fails, these independent input buffers
            # retain the previous state even if graph outputs were overwritten.
            try:
                return self._replay(x, context, cache)
            except Exception as error:
                snapshot = ((self.static_x, self.static_context, self.static_cache)
                            if self._replay_started else (x, context, cache))
                self._disable(f'{type(error).__name__}: {error}')
                return self._eager(*snapshot)

        eager, eager_ms = self._timed(lambda: self._eager(x, context, cache))
        try:
            if self.graph is None:
                self._prepare(x, context, cache)
            candidate, graph_ms = self._timed(lambda: self._replay(x, context, cache))
            if not exact_outputs_equal(eager, candidate):
                raise ValueError('Graph/eager logits, predictor features, or KV differ bitwise')
            self.report['exact_steps'] += 1
            self.report['eager_ms'].append(eager_ms)
            self.report['graph_with_copies_ms'].append(graph_ms)
            self.report['status'] = ('validated_not_enabled' if self.report['exact_steps'] >=
                                     self.validation_steps else 'validating')
        except Exception as error:
            self._disable(f'{type(error).__name__}: {error}')
        return eager

    def enable_replay(self, *, min_speedup=1.05):
        """Explicit second gate; never enable solely because capture succeeded."""
        if self.disabled or self.report['exact_steps'] < self.validation_steps:
            raise RuntimeError('Graph has not passed the exact-output validation gate')
        eager = sum(self.report['eager_ms'])
        candidate = sum(self.report['graph_with_copies_ms'])
        self.report['measured_probe_speedup'] = eager / max(candidate, 1e-9)
        if candidate * min_speedup >= eager:
            raise RuntimeError('Measured graph with full KV copies is not sufficiently faster')
        self.active = True
        self.report['status'] = 'replay_enabled'
