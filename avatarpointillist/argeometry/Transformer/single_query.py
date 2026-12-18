"""Exact-backend candidate for the H100 PyTorch 2.6 FP32 single-query path."""
import ctypes
from pathlib import Path

import torch


class SingleQuery:
    def __init__(self, device, library):
        if (torch.cuda.get_device_capability(device) != (9, 0)
                or not torch.__version__.startswith('2.6.0+cu124')):
            raise ValueError('SingleQuery requires SM90 and PyTorch 2.6.0+cu124')
        self.device = torch.device(device)
        self.scratch = torch.empty(16 * 150 * (64 + 1 + 196), device=device, dtype=torch.float32)
        self.out = torch.empty((1,16,1,64), device=device, dtype=torch.float32)
        self.lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self.run = self.lib.ap_single_query
        self.run.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
        self.run.restype = ctypes.c_int

    def __call__(self, q, k, v):
        n = k.shape[-2]
        if (q.shape != (1, 16, 1, 64) or k.shape != (1, 16, n, 64) or k.shape != v.shape
                or n % 64 or not 0 < n <= 9600 or torch.is_grad_enabled()
                or torch.cuda.current_device() != self.scratch.device.index or any(
                    t.dtype != torch.float32 or not t.is_contiguous() or t.device != self.scratch.device
                    for t in (q, k, v))):
            raise ValueError('Invalid single query layout or device')
        error = self.run(q.data_ptr(), k.data_ptr(), v.data_ptr(), self.out.data_ptr(),
                         self.scratch.data_ptr(), n, torch.cuda.current_stream().cuda_stream)
        if error:
            raise RuntimeError(f'CUDA single-query launch failed with code {error}')
        return self.out
