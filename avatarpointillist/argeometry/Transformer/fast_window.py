"""Opt-in, single-sample CUDA decode after the original window fills.

The graph owns its raw (before RoPE) circular KV. Every step presents contiguous
chronological K and V to the original attention backend. Only the token enters
the graph. Returned logits and features are valid until the next replay.
"""
import os
import torch
import triton
import triton.language as tl

from .decoder import apply_rotary_pos_emb


@triton.jit
def _gather_rotate(K, V, NewK, NewV, Start, Cos, Sin, OutK, OutV,
                   W: tl.constexpr, BLOCK: tl.constexpr):
    # One program covers a contiguous strip of a head. No two logical rows
    # map to the same physical row, and no thread reads the overwritten slot.
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, dim = flat // 64, flat % 64
    head, pos = row // W, row % W
    slot = pos + tl.load(Start)
    slot = tl.where(slot >= W, slot - W, slot)
    address = (head * W + slot) * 64 + dim
    fresh = pos == W - 1
    new_addr = head * 64 + dim
    a = tl.load(NewK + new_addr, fresh, 0.)
    b = tl.load(NewV + new_addr, fresh, 0.)
    k = tl.where(fresh, a, tl.load(K + address, ~fresh, 0.))
    v = tl.where(fresh, b, tl.load(V + address, ~fresh, 0.))
    # The original uses adjacent pairs and partial rotary on 32 of 64 channels.
    rot = dim < 32
    other = tl.where(fresh, tl.load(NewK + (new_addr ^ 1), fresh & rot, 0.),
                     tl.load(K + (address ^ 1), ~fresh & rot, 0.))
    phase = pos * 32 + dim
    c = tl.load(Cos + phase, rot, 0.)
    s = tl.load(Sin + phase, rot, 0.)
    partner = tl.where(dim % 2 == 0, -other, other)
    rotated = k * c + partner * s
    tl.store(OutK + flat, tl.where(rot, rotated, k))
    tl.store(OutV + flat, v)
    tl.store(K + address, a, fresh)
    tl.store(V + address, b, fresh)


def same_bits(x, y):
    return (x.shape == y.shape and x.dtype == y.dtype == torch.float32
            and torch.equal(x.view(torch.int32), y.view(torch.int32)))


class FastWindow:
    def __init__(self, net, cache, example_last_id, start=0):
        self.net = net
        self.window = net.max_seq_len
        self.device = example_last_id.device
        stack = net.attn_layers
        if (net.training or torch.is_grad_enabled() or self.device.type != 'cuda'
                or (torch.is_autocast_enabled() and torch.get_autocast_dtype('cuda') != torch.float32)
                or self.window != 9600
                or example_last_id.shape != (1, 1) or example_last_id.dtype != torch.long
                or tuple(stack.layer_types) != ('a', 'c', 'f') * 24
                or tuple(stack.layers_execute_order) != tuple(range(72))
                or stack.add_value_residual or not net.can_cache_kv_outside_max_seq_len
                or any(p.dtype != torch.float32 or p.device != self.device for p in net.parameters())):
            raise ValueError(f'Expected original FP32 9600-window evaluation model, got '
                             f'window={self.window}, eval={not net.training}, token={example_last_id.dtype}, '
                             f'autocast={torch.is_autocast_enabled()} dtype={torch.get_autocast_dtype("cuda")}')
        for kind, (_, block, _) in zip(stack.layer_types, stack.layers):
            if kind != 'f' and (block.qk_norm or block.rotate_num_heads != 16
                                or block.num_mem_kv or block.use_latent_kv
                                or block.value_rmsnorm is not None or block.head_scale):
                raise ValueError('Unsupported attention configuration')
        if torch.cuda.mem_get_info(self.device)[0] < 6 * 2**30:
            raise RuntimeError('Insufficient free memory for fast window validation')
        pos = torch.arange(self.window, device=self.device)
        freqs, scale = stack.rotary_pos_emb(pos)
        if freqs.shape != (1, self.window, 32) or freqs.dtype != torch.float32 or scale != 1.:
            raise ValueError('Unexpected rotary configuration')
        self.freqs = freqs
        self.cos, self.sin = freqs.cos().contiguous(), freqs.sin().contiguous()
        self.start = torch.zeros((), dtype=torch.int32, device=self.device)
        self.token = example_last_id.clone()
        self.rings, self.cross = [], []
        self.keys = torch.empty((1, 16, self.window, 64), dtype=torch.float32, device=self.device)
        self.values = torch.empty_like(self.keys)
        self.single_query = None
        if os.getenv('AP_AR_QUERY_LIB'):
            from .single_query import SingleQuery
            self.single_query = SingleQuery(self.device, os.environ['AP_AR_QUERY_LIB'])
        for _ in range(24):
            self.rings.append((torch.empty_like(self.keys), torch.empty_like(self.keys)))
        self.reset(cache, start)
        # Warmup/capture must not consume any of the real input history.
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self._forward()
        current.wait_stream(stream)
        self.reset(cache, start)

    def reset(self, cache, start=0):
        if not 0 <= start < self.window:
            raise ValueError('Invalid initial ring offset')
        layers = cache.attn_intermediates
        if tuple(l.layer_type for l in layers) != ('a', 'c') * 24:
            raise ValueError('Unexpected cache layer order')
        for i, layer in enumerate(layers):
            self_attn = layer.layer_type == 'a'
            length = self.window - 1 if self_attn else 514
            if len(layer.cached_kv) != 2 or any(
                    t.shape != (1, 16, length, 64) or t.device != self.device or t.dtype != torch.float32
                    for t in layer.cached_kv):
                raise ValueError('Unexpected initial KV layout')
            if self_attn:
                cut = min(self.window - start, length)
                for ring, t in zip(self.rings[i // 2], layer.cached_kv):
                    ring[:, :, start:start + cut].copy_(t[:, :, :cut])
                    if cut < length:
                        ring[:, :, :length - cut].copy_(t[:, :, cut:])
            elif len(self.cross) == i // 2:
                self.cross.append(tuple(t.clone(memory_format=torch.contiguous_format)
                                        for t in layer.cached_kv))
            else:
                for dst, t in zip(self.cross[i // 2], layer.cached_kv):
                    dst.copy_(t)
        self.start.fill_(start)

    def _forward(self):
        net = self.net
        x = net.project_emb(net.emb_dropout(net.post_emb_norm(net.token_emb(self.token) + 0)))
        for j, (norm, block, residual) in enumerate(net.attn_layers.layers):
            pre, post_branch, post_main = norm
            x, skip, kwargs = residual.prepare(x)
            x = pre(x)
            if j % 3 == 2:
                y = block(x)
            else:
                q = block.split_q_heads(block.to_q(x))
                if j % 3 == 0:
                    q = apply_rotary_pos_emb(q, self.freqs)
                    k, v = self.keys, self.values
                    # Both projections have one token and 16 contiguous heads.
                    nk, nv = block.to_k(x), block.to_v(x)
                    # Match eager's two rounded FP32 multiplies, then addition.
                    _gather_rotate[(k.numel() // 512,)](
                        *self.rings[j // 3], nk, nv, self.start, self.cos, self.sin, k, v,
                        W=self.window, BLOCK=512, enable_fp_fusion=False)
                else:
                    k, v = self.cross[j // 3]
                if j % 3 == 0 and self.single_query is not None:
                    h = self.single_query(q, k, v)
                else:
                    h, _ = block.attend(q, k, v, mask=None, attn_bias=None, prev_attn=None)
                y = block.to_out(block.merge_heads(h))
            if post_branch is not None:
                y = post_branch(y)
            x = residual(y, skip, **kwargs)
            if post_main is not None:
                x = post_main(x)
        x = net.attn_layers.final_norm(x)
        self.start.add_(1).remainder_(self.window)
        return net.to_logits(x), x

    def step(self, last_id):
        if last_id.shape != (1, 1) or last_id.device != self.device or last_id.dtype != torch.long:
            raise ValueError('Expected a single token on the captured device')
        self.token.copy_(last_id)
        self.graph.replay()
        return self.outputs

    def matches_cache(self, cache):
        """Check all W rows. The next step starts one row past the current oldest."""
        offset = (int(self.start.item()) - 1) % self.window
        layers = cache.attn_intermediates
        if tuple(l.layer_type for l in layers) != ('a', 'c') * 24:
            return False
        for i, layer in enumerate(layers):
            pair = (self.rings if i % 2 == 0 else self.cross)[i // 2]
            for value, reference in zip(pair, layer.cached_kv):
                if i % 2 == 0 and offset:
                    value = torch.roll(value, -offset, dims=-2)
                if not same_bits(value, reference):
                    print('cache mismatch', i, offset, value.shape, reference.shape, flush=True)
                    if value.shape == reference.shape:
                        bad = value.view(torch.int32) != reference.view(torch.int32)
                        idx = tuple(bad.nonzero()[0].tolist())
                        print('cache first', idx, int(bad.sum()), float(value[idx]), float(reference[idx]),
                              float((value-reference).abs().max()), flush=True)
                    return False
        return True
