"""CPU regression test for the Gaussian decoder's learned per-stream Q/K norms."""
import importlib.util
from pathlib import Path
import unittest

import torch


# Test attention independently of the optional CUDA rasterizer and PyTorch3D.
src = Path(__file__).resolve().parents[1] / "avatarpointillist/gstransformer/models/transformer_dit.py"
spec = importlib.util.spec_from_file_location("transformer_dit", src)
dit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dit)


class JointAttentionTest(unittest.TestCase):
    @torch.no_grad()
    def test_matches_explicit_two_stream_attention(self):
        torch.manual_seed(26)
        for last_layer in (False, True):
            with self.subTest(last_layer=last_layer):
                block = dit.SD3JointTransformerBlock(
                    dim=32, num_heads=4, eps=1e-6, context_pre_only=last_layer, qk_norm="rms_norm"
                ).eval()
                a = block.attn
                x, image = torch.randn(2, 7, 32), torch.randn(2, 3, 32)
                # Distinct learned scales expose skipped and incorrectly shared norms.
                norms = (a.norm_q, a.norm_k, a.norm_added_q, a.norm_added_k)
                for i, norm in enumerate(norms, 1):
                    norm.weight.copy_(torch.linspace(0.1, 0.5, 8) * i)
                actual = a(hidden_states=x, encoder_hidden_states=image)

                def stream(t, project_q, project_k, project_v, qnorm, knorm):
                    def project(layer):
                        return layer(t).view(2, t.size(1), 4, 8)
                    return qnorm(project(project_q)), knorm(project(project_k)), project(project_v)

                pts = stream(x, a.to_q, a.to_k, a.to_v, a.norm_q, a.norm_k)
                ctx = stream(image, a.add_q_proj, a.add_k_proj, a.add_v_proj, a.norm_added_q, a.norm_added_k)
                q, k, v = [torch.cat(pair, dim=1) for pair in zip(pts, ctx)]
                logits = torch.einsum("bqhd,bkhd->bhqk", q, k) / 8**0.5
                joint = torch.einsum("bhqk,bkhd->bqhd", logits.softmax(-1), v).reshape(2, 10, 32)
                expected_points = a.to_out[0](joint[:, :7])
                expected_image = joint[:, 7:] if last_layer else a.to_add_out(joint[:, 7:])
                torch.testing.assert_close(actual[0], expected_points, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(actual[1], expected_image, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
