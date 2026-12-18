"""Optional direct-RGB speckle suppression on static canonical Gaussian attributes."""
import numpy as np


def guard_luminance(xyz, scaling, opacity, shs):
    """Limit tiny bright outliers only in locally smooth, warm diffuse regions.

    Retain original chroma ratios and all geometry. This is a heuristic preview,
    not a decoder output or ground truth. Compute once per identity, never per frame.
    """
    centers = np.asarray(xyz)
    n = len(centers)
    if centers.shape != (n, 3) or shs.shape not in ((n, 1, 3), (n, 3)) or scaling.shape != (n, 3):
        raise ValueError('Expected direct RGB and three axes for every point')
    if not all(np.isfinite(x).all() for x in (centers, scaling, opacity, shs)):
        raise ValueError('Non-finite data')
    colors = np.asarray(shs).reshape(n, 3)
    if colors.dtype.kind != 'f' or np.min(colors) < 0 or np.max(colors) > 1:
        raise ValueError('Expected activated floating point RGB')
    alpha = np.asarray(opacity).reshape(n)
    size = np.max(scaling, axis=-1)
    y = colors @ np.array([.2126, .7152, .0722])
    reference = np.where((size > .0012) & (alpha > .05))[0]
    candidates = np.where((size < .00085) & (alpha > .05) & (y > .4))[0]
    output = colors.copy()
    changed = []
    if len(reference) >= 16:
        # NumPy only, small blocks to bound peak RAM on a 30k-point reconstruction.
        for start in range(0, len(candidates), 32):
            idx = candidates[start:start+32]
            diff = centers[idx, None] - centers[None, reference]
            d2 = np.einsum('bni,bni->bn', diff, diff)
            ids = np.argpartition(d2, 15, axis=1)[:, :16]
            local = reference[ids]
            spread = np.take_along_axis(d2, ids, axis=1).max(axis=1)
            p10, mid, p90 = np.percentile(y[local], [10, 50, 90], axis=1)
            r, g, b = np.median(colors[local], axis=1).T
            mask = ((spread < .015**2) & (p90-p10 < .105) &
                    (mid > .28) & (r-g > .03) & (g-b > .005) &
                    (y[idx]-mid > .065) & (y[idx]-p90 > .028))
            pick = idx[mask]
            output[pick] *= ((mid[mask]+.024)/y[pick])[:,None]
            changed.extend(pick.tolist())
    return output.reshape(shs.shape), dict(changed=changed, num_candidates=len(candidates))
