"""Profile costs for predictor allocations in the two applications."""
from itertools import product

import numpy as np

from experiments.revision.inference_study import profile_search as ps
from mixglm.inference.louis import _build_index
from mixglm.inference.vectorized import _recession_issue


def allocations(theta, score, info, free, ids, mask):
    """Price all subsets of each predictor's K slopes, profiling other free parameters."""
    if len(mask) == 2:
        return ps.changes(theta, score, info, free, ids, mask)
    result = {}
    for j, slopes in enumerate(ids.T):
        other = free.copy()
        other[slopes] = False
        cross = info[np.ix_(slopes, other)]
        solve = np.linalg.solve(info[np.ix_(other, other)], np.column_stack((cross.T, score[other])))
        block = info[np.ix_(slopes, slopes)] - cross @ solve[:, :-1]
        if not ps.stable(block):
            continue
        cov = np.linalg.inv(block)
        centre = theta[slopes] + cov @ (score[slopes]-cross @ solve[:, -1])
        losses = {}
        for active in product((False, True), repeat=len(slopes)):
            excluded = ~np.array(active)
            a = centre[excluded]
            losses[active] = float(a @ np.linalg.solve(cov[np.ix_(excluded, excluded)], a)) if a.size else 0.
        original = tuple(mask[:, j])
        for active, loss in losses.items():
            if active != original:
                trial = mask.copy()
                trial[:, j] = active
                result[ps.mask_key(trial)] = loss-losses[original]
    return result


def exchanges(comps, state, mask):
    if len(comps) != 2:
        raise ValueError("Exchange requires two regressions")
    yield mask[::-1], ps.exchange(comps, state)
