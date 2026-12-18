import importlib.util
import unittest
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
path=root/'avatarpointillist/gstransformer/models/rendering/color_guard.py'
spec=importlib.util.spec_from_file_location('color_guard',path)
guard=importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class ColorTests(unittest.TestCase):
    def setUp(self):
        self.xyz=np.zeros((18,3),dtype=np.float32)
        self.scales=np.full((18,3),.004)
        self.scales[0]=.0006
        self.opacity=np.ones((18,1))
        self.colors=np.tile(np.array([.71,.53,.47],np.float32),(18,1,1))
        self.colors[0]*=1.25

    def check(self):
        return guard.guard_luminance(self.xyz,self.scales,self.opacity,self.colors)

    def test_outlier_is_local_and_preserves_channel_ratios(self):
        original=self.colors.copy()
        result,report=self.check()
        self.assertEqual(report['changed'],[0])
        self.assertFalse(np.shares_memory(result,self.colors))
        np.testing.assert_equal(self.colors,original)
        np.testing.assert_equal(result[1:],original[1:])
        ratio=result[0]/original[0]
        self.assertTrue(.7<ratio.mean()<1 and ratio.std()<1e-6)

    def test_edge_dark_isolated_and_invalid(self):
        self.xyz[0]=[.2,.2,.2]
        self.assertFalse(self.check()[1]['changed'])
        self.xyz[0]=0
        self.colors[2:11]*=.2
        self.assertFalse(self.check()[1]['changed'])
        self.colors[0]=np.nan
        with self.assertRaises(ValueError):
            self.check()
