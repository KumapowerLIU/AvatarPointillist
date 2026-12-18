"""CPU prefix-builder tests; no torch, model, or GPU is needed."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prefix_builder',ROOT/'build_prefix.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)

class PrefixBuilderTests(unittest.TestCase):
    def test_bounds_map_minimum_to_zero_and_maximum_to_last_bin(self):
        points=np.stack((builder.GLOBAL_MAX,builder.GLOBAL_MIN))
        sequence=builder.sort_point_cloud(points,np.array([4,9])).reshape(-1,4)
        np.testing.assert_array_equal(sequence,[[0,0,0,1033],[1023,1023,1023,1028]])

    def test_reversed_bounds_are_rejected(self):
        with self.assertRaises(ValueError):
            builder.sort_point_cloud(np.zeros((1,3)),np.zeros(1),builder.GLOBAL_MAX,builder.GLOBAL_MIN)

    def test_matches_actual_training_sort_and_quantization(self):
        source=ROOT/'avatarpointillist/argeometry/dataset/datasetgpt.py'
        tree=ast.parse(source.read_text())
        method=next(n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body
                    if isinstance(n,ast.FunctionDef) and n.name=='sort_point_cloud')
        ns={'np':np,'quantize_coords_numpy':builder.quantize_coords_numpy}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),ns)
        rng=np.random.default_rng(2)
        xyz=rng.uniform(builder.GLOBAL_MIN,builder.GLOBAL_MAX,(50,3)).astype(np.float32)
        binding=rng.integers(0,10144,50)
        model=types.SimpleNamespace(bound_lower=builder.GLOBAL_MIN,bound_upper=builder.GLOBAL_MAX,coord_bins=1024)
        np.testing.assert_array_equal(builder.sort_point_cloud(xyz,binding),ns['sort_point_cloud'](model,xyz,binding))

    def test_selects_real_sample_nearest_all_sample_xyz_mean(self):
        samples=[(name,np.array([[x,0,0,b],[x+1,1,0,b+1]]).reshape(-1)) for name,x,b in
                 [('a',0,1024),('b',10,9024),('c',30,6024)]]
        result,meta=builder.choose_real_prefix(samples,prefix_points=2)
        np.testing.assert_array_equal(result,samples[1][1])
        self.assertEqual(meta['sample_count'],3)
        self.assertFalse(meta['binding_averaged'])
        # Face ID magnitudes cannot change which geometry is selected.
        altered=[(n,s.reshape(-1,4).copy()) for n,s in samples]
        for _,s in altered:s[:,3]=1025
        self.assertEqual(builder.choose_real_prefix([(n,s.reshape(-1)) for n,s in altered],2)[1]['selected_id'],'b')

    def test_ties_are_deterministic_and_unsorted_input_rejected(self):
        a=np.array([[0,0,0,1024],[1,1,0,1025]]).reshape(-1)
        self.assertEqual(builder.choose_real_prefix([('z',a),('a',a)],2)[1]['selected_id'],'a')
        with self.assertRaises(ValueError):builder.choose_real_prefix([('bad',a.reshape(-1,4)[::-1].reshape(-1))],2)

    def test_noninteger_face_ids_and_short_samples_rejected(self):
        with self.assertRaises(ValueError):builder.sort_point_cloud(np.zeros((1,3)),np.array([1.5]))
        with self.assertRaises(ValueError):builder.choose_real_prefix([('short',np.array([0,0,0,1024]))],2)

    def test_output_never_overwrites_existing_or_original_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'representative.npy'
            builder.save_prefix(out,np.array([0,0,0,1024]),{})
            original=out.read_bytes()
            with self.assertRaises(FileExistsError):builder.save_prefix(out,np.ones(4),{})
            self.assertEqual(original,out.read_bytes())
        with self.assertRaises(ValueError):builder.save_prefix(ROOT/'sequence_mean_floor.npy',np.zeros(4),{})

    def test_full_cpu_cli_produces_real_valid_prefix_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=root/'samples';inputs.mkdir()
            for i,x in enumerate((-.2,-.1,.1)):
                np.savez(inputs/f'{i}.npz',xyz=np.array([[x,-.1,0.],[x,-.05,0.]]),binding=np.array([i,i+1]))
            out=root/'representative.npy'
            with contextlib.redirect_stdout(io.StringIO()):
                builder.main(['--canonical-dir',str(inputs),'--prefix-points','2','--output',str(out)])
            result=np.load(out,allow_pickle=False)
            meta=json.loads(out.with_suffix('.json').read_text())
            self.assertEqual(result.dtype,np.int64)
            self.assertEqual(meta['sample_count'],3)
            self.assertEqual(meta['selected_id'],'1')
            selected=np.load(inputs/'1.npz')
            np.testing.assert_array_equal(result,builder.sort_point_cloud(selected['xyz'],selected['binding']))

if __name__=='__main__':unittest.main(verbosity=2)
