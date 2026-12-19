# src/mixglm/em/stopping.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any
import numpy as np


@dataclass
class StopState:
    """
    Tracks convergence for EM/GEM.
    """
    tol: float = 1e-6
    max_iter: int = 200
    min_iter: int = 1

    last_obj: Optional[float] = None
    n_iter: int = 0
    converged: bool = False
    reason: str = "running"

    def update(self, obj_value: float, *, allow_convergence: bool = True) -> bool:
        """
        Update with the new objective value and return True if we should stop.
        Uses relative improvement criterion.

        Only finite, nondecreasing accepted objectives can establish convergence.
        Disable convergence after an unsuccessful inner optimization step.
        """
        self.n_iter += 1
        self.converged = False
        curr = float(obj_value)
        if not np.isfinite(curr):
            self.reason = "rejected_nonfinite"
            return True

        if self.last_obj is None:
            self.last_obj = curr
            if self.n_iter >= self.max_iter:
                self.reason = "max_iter"
                return True
            return False

        prev = float(self.last_obj)
        if not np.isfinite(prev) or curr < prev:
            self.reason = "rejected_decrease" if np.isfinite(prev) else "rejected_nonfinite"
            return True
        rel = (curr - prev) / (1.0 + abs(prev))

        self.last_obj = curr

        if self.n_iter >= self.min_iter and rel < self.tol:
            self.converged = bool(allow_convergence)
            self.reason = "converged" if self.converged else "stalled_mstep"
            return True

        if self.n_iter >= self.max_iter:
            self.converged = False
            self.reason = "max_iter"
            return True

        return False

    def info(self) -> Dict[str, Any]:
        return {
            "n_iter": int(self.n_iter),
            "converged": bool(self.converged),
            "tol": float(self.tol),
            "max_iter": int(self.max_iter),
            "reason": self.reason,
        }
