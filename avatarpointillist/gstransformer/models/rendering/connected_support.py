"""Optional canonical-space filter for detached components below the neck.

This only returns indices. It never edits the AR sequence, GS predictions,
or the bindings. A single mask is reused in every pose and view.
"""
import numpy as np


def _touching(points, reference, radius):
    # Limit temporary memory even if an input has many points below the neck.
    hit = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), 256):
        query = points[start:start+256]
        for j in range(0, len(reference), 1024):
            diff = query[:, None] - reference[None, j:j+1024]
            hit[start:start+len(query)] |= (np.einsum('ijk,ijk->ij', diff, diff) <= radius ** 2).any(1)
    return hit


def detached_lower(xyz, opacity, radius=.022, anchor_y=-.10, min_support=.05):
    """Find visible lower GS lacking a path to the neck band in FLAME units.

    Strong centers can propagate support. Faint centers may be attached to
    the connected set but cannot bridge a gap. With no reliable anchor the
    conservative fallback is not to remove any points.
    """
    p = np.asarray(xyz, dtype=np.float64)
    alpha = np.asarray(opacity).reshape(-1)
    if p.shape != (len(alpha), 3) or not np.isfinite(p).all() or not np.isfinite(alpha).all():
        raise ValueError('Expected finite xyz [N,3] and opacity [N] or [N,1]')
    if not (np.isfinite(radius) and 0 < radius and np.isfinite(anchor_y)
            and 1/255 <= min_support <= 1):
        raise ValueError('Invalid support settings')
    y = p[:, 1]
    strong = alpha >= min_support
    seeds = np.flatnonzero(strong & (y >= anchor_y) & (y <= anchor_y + radius))
    lower = (alpha >= 1/255) & (y < anchor_y)
    pending = np.flatnonzero(strong & lower)
    weak = np.flatnonzero(~strong & lower)
    result = dict(radius=radius, anchor_y=anchor_y, min_support=min_support,
                  anchors=len(seeds), visible_lower=int(lower.sum()), hidden=[])
    if not len(seeds):
        return result
    frontier = seeds
    layers = [seeds]
    while len(pending) and len(frontier):
        hit = _touching(p[pending], p[frontier], radius)
        frontier, pending = pending[hit], pending[~hit]
        layers.append(frontier)
    unsupported = ~_touching(p[weak], p[np.concatenate(layers)], radius)
    result['hidden'] = np.union1d(pending, weak[unsupported]).tolist()
    return result


def trim_sparse(xyz, scaling, opacity, prefix_points=249):
    """Conservative alternative to full component removal: preserve dense prefix.

    Hide only detached generated points and thin, long, weakly supported
    generated points below the neck. Do not cascade removals.
    """
    result = detached_lower(xyz, opacity)
    centers = np.asarray(xyz, dtype=np.float64)
    axes = np.sort(np.asarray(scaling), axis=-1)
    if axes.shape != centers.shape or not np.isfinite(axes).all() or (axes < 0).any():
        raise ValueError('Expected finite non-negative scales [N,3]')
    if not 0 <= prefix_points <= len(centers):
        raise ValueError('Invalid prefix length')
    alpha = np.asarray(opacity).reshape(-1)
    result['detached_generated'] = [i for i in result['hidden'] if i >= prefix_points]
    result['isolated_slivers'] = []
    if result['anchors']:
        radius = .018
        strong = np.flatnonzero((alpha >= .05) & (centers[:,1] < -.12 + radius))
        # Include each candidate itself only if it belongs to the support set.
        candidates = np.flatnonzero((np.arange(len(centers)) >= prefix_points)
            & (alpha >= 1/255) & (centers[:,1] < -.12)
            & (axes[:,2] > .005) & (axes[:,2] > 3*axes[:,1]))
        for start in range(0, len(candidates), 128):
            ids = candidates[start:start+128]
            count = np.zeros(len(ids), dtype=int)
            for j in range(0, len(strong), 1024):
                ref = strong[j:j+1024]
                d = centers[ids,None] - centers[ref]
                nearby = np.einsum('ijk,ijk->ij',d,d) <= radius**2
                count += (nearby & (ids[:,None] != ref)).sum(1)
            result['isolated_slivers'].extend(ids[count <= 1].tolist())
    result['hidden'] = sorted(set(result['detached_generated'] + result['isolated_slivers']))
    return result
