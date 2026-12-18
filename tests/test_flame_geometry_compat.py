"""CPU-only tests; load math and selected production methods without extensions."""
import ast
import importlib.util
import os
from pathlib import Path
import types
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'avatarpointillist/gstransformer/models/rendering/flame_model'
spec = importlib.util.spec_from_file_location('geometry_compat', FOLDER/'geometry_compat.py')
geo = importlib.util.module_from_spec(spec); spec.loader.exec_module(geo)
tree = ast.parse((FOLDER/'flame_GSA.py').read_text())
cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlameHead')
names = {'calculate_interpolated_properties','calculate_interpolated_properties_with_normals','animation_forward_new','skinning'}
methods = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
namespace = dict(torch=torch,F=torch.nn.functional,
    interpolation_barycentric=geo.interpolation_barycentric,env_enabled=geo.env_enabled,
    lbs_polar_rotation=geo.lbs_polar_rotation,
    blend_shapes=lambda b,d:torch.einsum('bl,vcl->bvc',b,d))
exec(compile(ast.Module(body=methods,type_ignores=[]),str(FOLDER/'flame_GSA.py'),'exec'),namespace)

class FlameGeometryTests(unittest.TestCase):
    def test_small_triangles_are_scale_invariant(self):
        tri=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        for scale in (1e-7,1e-3,1.,1e3):
            got=geo.stable_barycentric(torch.tensor([[.2,.3,.4]])*scale,tri*scale)
            torch.testing.assert_close(got,torch.tensor([[.5,.2,.3]]))

    def test_outside_triangle_uses_closest_edge(self):
        tri=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        got=geo.stable_barycentric(torch.tensor([[2.,2.,100.]]),tri)
        torch.testing.assert_close(got,torch.tensor([[0.,.5,.5]]))

    def test_degenerate_triangles_are_finite_convex(self):
        tri=torch.tensor([[[0.,0.,0.]]*3,[[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]])
        got=geo.stable_barycentric(torch.tensor([[100.,2.,3.],[.4,2.,0.]]),tri)
        self.assertTrue(torch.isfinite(got).all())
        self.assertTrue((got>=0).all() and (got<=1).all())
        torch.testing.assert_close(got.sum(-1),torch.ones(2))
        torch.testing.assert_close((got[...,None]*tri).sum(-2),torch.tensor([[0.,0.,0.],[.4,0.,0.]]))

    def test_legacy_both_production_interpolation_methods(self):
        m=types.SimpleNamespace(v_template=torch.tensor([[0.,0.,0.],[.001,0.,0.],[0.,.001,0.]]),
            faces=torch.tensor([[0,1,2]]),lbs_weights=torch.eye(3),shapedirs=torch.arange(18.).reshape(3,3,2))
        m.get_flame_normals_pytorch3d=lambda:torch.tensor([[0.,0.,1.]]).expand(3,-1)
        points=torch.tensor([[.0002,.0003,0.]])
        for name in ('calculate_interpolated_properties','calculate_interpolated_properties_with_normals'):
            with patch.dict(os.environ,{'AP_STABLE_INTERP':'0'}):
                result=namespace[name](m,points,torch.tensor([0]))
                u,v,w=m.v_template[1:2]-m.v_template[0:1],m.v_template[2:3]-m.v_template[0:1],points-m.v_template[0:1]
                uu,uv,vv,wu,wv=[torch.einsum('ni,ni->n',a,b) for a,b in ((u,u),(u,v),(v,v),(w,u),(w,v))]
                den=uu*vv-uv*uv;den[den.abs()<1e-6]=1e-6
                b1,b2=(vv*wu-uv*wv)/den,(uu*wv-uv*wu)/den
                expected=torch.stack((1.-b1-b2,b1,b2),1)
                self.assertTrue(torch.equal(result[0],expected))
            with patch.dict(os.environ,{'AP_STABLE_INTERP':'1'}):
                result=namespace[name](m,points,torch.tensor([0]))
                torch.testing.assert_close(result[0],torch.tensor([[.5,.2,.3]]))

    def test_polar_rotation_discards_positive_stretch(self):
        r=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        got=geo.proper_polar_rotation(r@torch.diag(torch.tensor([.2,2.,3.])))
        torch.testing.assert_close(got,r)

    def test_polar_reflection_and_singular_safe(self):
        matrices=torch.stack((torch.diag(torch.tensor([-1.,2.,3.])),torch.zeros(3,3),torch.diag(torch.tensor([1.,0.,0.]))))
        got=geo.proper_polar_rotation(matrices)
        torch.testing.assert_close(got.transpose(-1,-2)@got,torch.eye(3).expand(3,3,3))
        torch.testing.assert_close(torch.linalg.det(got),torch.ones(3))
        torch.testing.assert_close(got[1:],torch.eye(3).expand(2,3,3))

    def test_wxyz_left_composition_and_half_turn(self):
        r=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
        qx=torch.tensor([[2**-.5,2**-.5,0.,0.]])
        q=geo.rotate_gaussian_quaternions(qx,r)
        torch.testing.assert_close(q,torch.tensor([[.5,.5,.5,.5]]))
        q=geo.matrix_to_quaternion_wxyz(torch.diag(torch.tensor([1.,-1.,-1.])))
        torch.testing.assert_close(q,torch.tensor([0.,1.,0.,0.]))

    def test_animation_flag_and_lbs_weighted_rotation(self):
        r=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        transform=torch.eye(4).reshape(1,1,4,4);transform[0,0,:3,:3]=r
        m=types.SimpleNamespace(v_template=torch.zeros(3,3),shapedirs=torch.zeros(3,3,400),
            posedirs=torch.zeros(1),parents=torch.tensor([-1]),J_regressor=torch.zeros(1,3),
            dtype=torch.float32,n_shape_params=300)
        m.get_transformed_mat=lambda **kw:(transform,torch.zeros(1,1,3))
        m.skinning=types.MethodType(namespace['skinning'],m)
        args=dict(v_cano=torch.tensor([[1.,0.,0.]]),shape=torch.zeros(1,300),expr=torch.zeros(1,100),
            rotation=torch.zeros(1,3),neck=torch.zeros(1,3),jaw=torch.zeros(1,3),eyes=torch.zeros(1,6),
            translation=torch.zeros(1,3),my_shapedirs_up=torch.zeros(1,3,400),
            my_lbs_weights=torch.ones(1,1),return_landmarks=False)
        with patch.dict(os.environ,{'AP_ROTATE_GS':'0'}):
            legacy=namespace['animation_forward_new'](m,**args)
            self.assertNotIn('lbs_rotation',legacy)
        with patch.dict(os.environ,{'AP_ROTATE_GS':'1'}):
            fixed=namespace['animation_forward_new'](m,**args)
            torch.testing.assert_close(fixed['lbs_rotation'],r.reshape(1,1,3,3))
            self.assertTrue(torch.equal(legacy['animated'],fixed['animated']))
        torch.testing.assert_close(fixed['animated'],torch.tensor([[[0.,1.,0.]]]))

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
