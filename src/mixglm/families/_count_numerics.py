"""Count likelihoods and derivatives without small-mean or Poisson-limit floors."""
from __future__ import annotations

import numpy as np
from scipy import special
import math


def _inputs(y, mu, alpha=None):
    args = [np.asarray(y, dtype=float), np.asarray(mu, dtype=float)]
    if alpha is not None:
        args.append(np.asarray(alpha, dtype=float))
    arrays = np.broadcast_arrays(*args)
    yy, mm = arrays[:2]
    if np.any(~np.isfinite(yy) | (yy < 0) | (yy != np.floor(yy))):
        raise ValueError("Counts must be finite nonnegative integers.")
    if np.any(~np.isfinite(mm) | (mm <= 0)):
        raise ValueError("Count means must be positive and finite.")
    if alpha is not None and np.any(~np.isfinite(arrays[2]) | (arrays[2] <= 0)):
        raise ValueError("NB2 dispersion must be positive and finite.")
    return arrays


def poisson_logpmf(y, mu):
    y, mu = _inputs(y, mu)
    return y * np.log(mu) - mu - special.gammaln(y + 1)


def _tail_integrals(v):
    if v >= .125:
        L = math.log1p(v)
        return (1 + 1 / v) * L - 1, 1 - L / v, (L - v / (1 + v)) / v
    f, b, c, power = [], [], [], v
    for k in range(1, 30):
        f.append(power / (k * (k + 1)))
        b.append(power / (k + 1))
        c.append(k * power / (k + 1))
        power *= -v
    return math.fsum(f), math.fsum(b), math.fsum(c)


def _rising_tail(m, n, alpha):
    """Euler--Maclaurin tail through B6, after a 65536-term exact head.

    Uniform absolute truncation bounds for A, B, C are respectively
    m**(-5)/1260, m**(-5)/252, m**(-5)/36 (roundoff excluded).
    This avoids work and allocation proportional to an enormous count.
    """
    d = n - m
    logam = math.log(alpha) + math.log(m)
    Lm = float(np.logaddexp(0., logam))
    p = math.exp(-Lm)
    b = math.exp(-float(np.logaddexp(0., -logam)))
    rho = math.exp(math.log(alpha) - Lm)
    v = d * rho
    f, r, h = _tail_integrals(v)
    L = math.log1p(v)
    w, z = 1 / (1 + v), v / (1 + v)
    A = [d * (Lm + f), -L / 2]
    B = [d * (b + p * r), -p * z / 2]
    C = [d * p * (h + b * w), p * z * (b - p * w) / 2]
    for k, bernoulli in enumerate((1 / 6, -1 / 30, 1 / 42), 1):
        e0 = math.expm1(-(2 * k - 1) * L)
        e1 = math.expm1(-2 * k * L)
        e2 = math.expm1(-(2 * k + 1) * L)
        factor = bernoulli * rho ** (2 * k - 1) / (2 * k)
        A.append(factor * e0 / (2 * k - 1))
        B.append(factor * p * e1)
        C.append(factor * p * (-e1 + 2 * k * p * e2))
    return np.array([math.fsum(A), math.fsum(B), math.fsum(C)])


def _rising_sums(y, alpha):
    """Log rising factorial, and its two log-dispersion derivatives.

    Integer-count recurrences avoid subtracting almost equal special functions.
    Large counts use a bounded Euler--Maclaurin tail, not a large allocation.
    """
    shape = y.shape
    yy, aa = y.ravel(), alpha.ravel()
    if np.any(yy > 2 ** 53 - 1):
        raise ValueError("Count exceeds the exact integer range of the recurrence.")
    out = [np.zeros_like(yy) for _ in range(3)]
    for a in np.unique(aa):
        mask = aa == a
        counts, inv = np.unique(yy[mask].astype(np.int64), return_inverse=True)
        head = min(int(counts[-1]), 65536)
        j = np.arange(head, dtype=float)
        with np.errstate(divide="ignore"):
            logx = np.log(j) + np.log(a)
        L = np.logaddexp(0., logx)
        v = np.exp(-L)
        q = np.exp(-np.logaddexp(0., -logx))
        terms = (L, q, q * v)
        cumulative = np.array([
            np.concatenate(([0.0], np.cumsum(term, dtype=np.longdouble))) for term in terms
        ])
        values = np.zeros((3, len(counts)))
        for index, count in enumerate(counts):
            values[:, index] = (cumulative[:, count] if count <= head else
                                cumulative[:, head] + _rising_tail(head, int(count), float(a)))
        for k in range(3):
            out[k][mask] = values[k, inv]
    return tuple(v.reshape(shape) for v in out)


def _mean_terms(mu, alpha):
    logx = np.log(alpha) + np.log(mu)
    L = np.logaddexp(0.0, logx)
    q = np.exp(-np.logaddexp(0.0, -logx))
    v = np.exp(-L)
    # L-q and q^2-(L-q) cancel at small alpha*mu. Their convergent
    # power series retain the O((alpha*mu)^2) terms used by Louis blocks.
    D = L - q
    E = q * q - D
    small = logx < np.log(0.01)
    x = np.exp(np.where(small, logx, -np.inf))
    ds = np.zeros_like(x)
    es = np.zeros_like(x)
    power = x.copy()
    for m in range(2, 12):
        sign = (-1.0) ** m
        ds += sign * (m - 1) / m * power
        es += sign * (m - 1) ** 2 / m * power
        power *= x
    # Form D/alpha and E/alpha before squaring x: x*x may underflow
    # even when the requested log-dispersion derivative is representable.
    D_over_alpha = np.where(small, mu * ds, D / alpha)
    E_over_alpha = np.where(small, mu * es, E / alpha)
    # Direct L/alpha remains accurate down to underflow of alpha*mu.
    # In that limit its continuous value is mu, not zero.
    ratio = np.ones_like(x)
    np.divide(np.log1p(x), x, out=ratio, where=x > 0)
    rL = np.where(small, mu * ratio, L / alpha)
    return L, q, v, D_over_alpha, E_over_alpha, rL


def nb2_logpmf(y, mu, alpha):
    y, mu, alpha = _inputs(y, mu, alpha)
    A, _, _ = _rising_sums(y, alpha)
    L, _, _, _, _, rL = _mean_terms(mu, alpha)
    logx = np.log(alpha) + np.log(mu)
    log_mu_minus_L = np.where(
        logx > 0, -np.log(alpha) - np.logaddexp(0.0, -logx), np.log(mu) - L
    )
    return A - special.gammaln(y + 1) + y * log_mu_minus_L - rL


def nb2_logalpha_derivatives(y, mu, alpha):
    y, mu, alpha = _inputs(y, mu, alpha)
    _, B, C = _rising_sums(y, alpha)
    _, q, v, Da, Ea, _ = _mean_terms(mu, alpha)
    return B + Da - y * q, C + Ea - y * q * v


def nb2_loglink_derivatives(y, mu, alpha):
    """Return s_eta, H_etaeta, s_loga, H_loga_loga, H_eta_loga."""
    y, mu, alpha = _inputs(y, mu, alpha)
    sa, haa = nb2_logalpha_derivatives(y, mu, alpha)
    _, q, v, _, _, _ = _mean_terms(mu, alpha)
    muv = np.where(q > .5, q / alpha, mu * v)
    se = np.where(np.log(alpha) + np.log(mu) < 700, (y - mu) * v, y * v - muv)
    hee = -muv * v - y * q * v
    hea = -se * q
    return se, hee, sa, haa, hea


def zero_inflated_logpmf(y, base_logpmf, logit_theta):
    if not np.isfinite(logit_theta):
        raise ValueError("Inflation logit must be finite.")
    logtheta = -np.logaddexp(0.0, -logit_theta)
    logone = -np.logaddexp(0.0, logit_theta)
    return np.where(
        np.asarray(y) == 0,
        np.logaddexp(logtheta, logone + base_logpmf),
        logone + base_logpmf,
    )
