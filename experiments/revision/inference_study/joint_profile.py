"""Joint slope restrictions and information checks used by the bootstrap."""
import numpy as np


NULL = np.array([1.45, -1.45])
CRITICAL = -2*np.log(.05)  # two degrees of freedom

# The columns of TANGENT span the null space of the two restrictions.
C = np.eye(14)[2:4] - np.eye(14)[8:10]
TANGENT = np.delete(np.eye(14), [8, 9], axis=1)
TANGENT[8:10, 2:4] = np.eye(2)
TANGENT[:, 2:4] /= np.sqrt(2.)
ANCHOR = C.T @ NULL / 2
FREE = [i for i in range(14) if i not in (8, 9)]


def squared_distance(estimate, covariance, target):
    z = np.linalg.solve(np.linalg.cholesky(covariance), estimate-target)
    return float(z @ z)


def adequate(info):
    ev = np.linalg.eigvalsh(info)
    return ev[0] > 0 and ev[-1] <= 1e12 * ev[0]


def exchange(t):
    other = t.copy()
    other[0] = -t[0]
    other[1:6], other[7:12] = t[7:12], t[1:6]
    return other
