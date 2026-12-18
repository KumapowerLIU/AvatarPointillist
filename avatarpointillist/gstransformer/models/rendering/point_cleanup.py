"""Optional conservative shoulder artifact suppression, in canonical FLAME units."""
import numpy as np


def outliers(xyz, scales, opacity):
    from scipy.spatial import cKDTree
    centers = np.asarray(xyz)
    axes = np.sort(scales, axis=-1)
    weights = np.asarray(opacity).reshape(-1)
    if centers.shape != (len(weights), 3) or axes.shape != centers.shape:
        raise ValueError('Expected xyz and scale [N,3], opacity [N,1]')
    if not all(np.isfinite(a).all() for a in (centers, axes, weights)):
        raise ValueError('Non-finite Gaussian')
    active = (centers[:, 1] < -.12) & (weights >= 1/255)
    lower = np.flatnonzero(active)
    distance = cKDTree(centers).query(centers[lower], k=2)[0][:, 1]
    isolated = lower[distance > .03]
    needles = np.flatnonzero(active & (axes[:, 2] >= .006) & (axes[:, 2] > 12*axes[:, 1]))
    return dict(isolated=isolated.tolist(), needles=needles.tolist(),
                hidden=np.union1d(isolated, needles).tolist())


def masked_copy(gs):
    import copy
    report = outliers(*(getattr(gs, k).detach().cpu().numpy()
                        for k in ('xyz', 'scaling', 'opacity')))
    clean = copy.copy(gs)
    clean.opacity = gs.opacity.clone()
    clean.opacity[report['hidden']] = 0
    return clean, report
