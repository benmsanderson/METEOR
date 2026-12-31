"""
Match each region's and gridcell's noise to its training data, month by month.

A few dozen EOFs miss part of a location's variability (about half of a region's
monthly precipitation variance), and the VAR model, with one covariance for the
whole year, puts too much of the rest in some months. Both distort the link
between coupled variables. Matching rescales what the modes give a location and
adds random draws for what is missing, so that its variance, and its covariance
with a coupled parent, are the training data's.
"""

from zlib import crc32

import numpy as np


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def _projected(covariance, a, b):
    """Return the covariance, per place, of PCs projected with ``a`` and ``b``."""
    return (a * (covariance @ b)).sum(axis=0)


def _from_modes(pcs, in_month, projection):
    """Return the variance the modes gave each place in this month, and in any."""
    return [
        _projected(np.cov(x, rowvar=False), projection, projection)
        for x in (pcs[in_month], pcs)
    ]


def match_month(in_month, own, own_modes, parent=None):
    """
    Match all places in one calendar month.

    Parameters
    ----------
    in_month : np.ndarray
        Boolean, (n_time,): the training months to match.
    own : np.ndarray
        Training anomalies of the variable, (n_time, n_place).
    own_modes : tuple of np.ndarray
        Training PCs (n_time, n_modes) and their projection (n_modes, n_place).
    parent : tuple of np.ndarray, optional
        For a coupled variable: the parent's anomalies, its PCs, their projection
        for the parent itself and through the coupling, and the parent's match.

    Returns
    -------
    np.ndarray
        Shape (n_place, 4): factors on the variable's own modes and on the
        parent's, then loadings on the parent's residual draw and on its own.
    """
    pcs, projection = own_modes
    variance = own[in_month].var(axis=0)
    trained, usual = _from_modes(pcs, in_month, projection)
    if parent is None:
        kept = np.minimum(trained, variance)
        zero = np.zeros_like(kept)
        factors = np.sqrt(_ratio(kept, usual))
        return np.stack([factors, zero, zero, np.sqrt(variance - kept)], axis=1)

    field, parent_pcs, parent_projection, coupled, parent_match = parent
    trained_c, usual_c = _from_modes(parent_pcs, in_month, coupled)
    shrink = np.minimum(1.0, _ratio(variance, trained + trained_c))
    own_factor = np.sqrt(_ratio(shrink * trained, usual))
    coupled_factor = np.sqrt(_ratio(shrink * trained_c, usual_c))
    missing = np.maximum(variance - shrink * (trained + trained_c), 0)
    shared = _projected(np.cov(parent_pcs, rowvar=False), parent_projection, coupled)
    x, y = own[in_month], field[in_month]
    wanted = ((x - x.mean(axis=0)) * (y - y.mean(axis=0))).mean(axis=0)
    wanted -= parent_match[:, 0] * coupled_factor * shared
    limit = np.sqrt(missing)
    loading = np.clip(_ratio(wanted, parent_match[:, 3]), -limit, limit)
    rest = np.sqrt(np.maximum(missing - loading**2, 0))
    return np.stack([own_factor, coupled_factor, loading, rest], axis=1)


def residual_draws(seed, variable, place, shape):
    """
    Draw the standard normals that belong to one variable at one place.

    They depend only on the arguments, so a coupled variable can recreate its
    parent's draws.
    """
    key = crc32(f"{variable}|{place}".encode())
    return np.random.default_rng([int(seed), key]).standard_normal(shape)
