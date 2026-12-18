import importlib.util
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().parents[1]/'avatarpointillist/gstransformer/models/rendering/connected_support.py'
spec = importlib.util.spec_from_file_location('connected_support', path)
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)


class ConnectivityTests(unittest.TestCase):
    def find(self, y, alpha=None):
        points = np.zeros((len(y), 3))
        points[:, 1] = y
        opacity = np.ones((len(y),1)) if alpha is None else alpha
        return support.detached_lower(points, opacity)['hidden']

    def test_no_support_preserves_everything(self):
        self.assertEqual(self.find([]), [])
        self.assertEqual(self.find([.05, -.14, -.155]), [])

    def test_paths_survive_and_dense_island_is_hidden(self):
        self.assertEqual(self.find([-.095, -.115, -.132, -.151, -.18, -.181]), [4, 5])

    def test_order_and_three_dimensions(self):
        points = np.array([[.04,-.14,0], [0,-.11,0], [0,-.09,0],
                           [0,-.11,-.05], [0,-.13,0]])
        alpha = np.ones(len(points))
        self.assertEqual(support.detached_lower(points,alpha)['hidden'], [0,3])
        np.testing.assert_equal(alpha, 1.)

    def test_faint_points_cannot_bridge(self):
        self.assertEqual(self.find([-.09,-.11,-.13,-.15,-.16], np.array([1,.01,1,.01,0])), [2,3])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.find([np.nan])
        with self.assertRaises(ValueError):
            self.find([-.082], np.ones(2))

    def test_sparse_trim_preserves_prefix_and_supported_hair(self):
        xyz=np.zeros((8,3))
        xyz[:,1]=[-.20,-.09,-.11,-.126,-.128,-.135,-.156,-.22]
        s=np.tile([.0003,.001,.009],(8,1))
        result=support.trim_sparse(xyz,s,np.ones(8),prefix_points=1)
        self.assertEqual(result['hidden'],[6,7])
        self.assertEqual(result['detached_generated'],[7])
        self.assertEqual(result['isolated_slivers'],[6,7])
        s[1,0]=np.nan
        with self.assertRaises(ValueError):
            support.trim_sparse(xyz,s,np.ones(8),prefix_points=1)
