"""Split-conformal calibration for radial localization error."""

import math

import numpy as np


def _coordinate_arrays(y_true, y_pred):
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if truth.ndim != 2 or prediction.ndim != 2 or truth.shape != prediction.shape:
        raise ValueError("Coordinates must be equally shaped 2-D arrays.")
    if truth.shape[1] != 2 or truth.shape[0] == 0:
        raise ValueError("Coordinates must have shape (n_samples, 2), n_samples > 0.")
    if np.any(~np.isfinite(truth)) or np.any(~np.isfinite(prediction)):
        raise ValueError("Calibration coordinates must be finite.")
    return truth, prediction


def fit_conformal_radius(y_true, y_pred, coverage=0.68):
    """Fit a split-conformal radial error quantile on calibration data."""
    truth, prediction = _coordinate_arrays(y_true, y_pred)
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1.")
    scores = np.linalg.norm(truth - prediction, axis=1)
    rank = min(int(math.ceil((len(scores) + 1) * coverage)), len(scores))
    return float(np.partition(scores, rank - 1)[rank - 1])


def evaluate_calibration(y_true, y_pred, radius, coverage=0.68):
    """Evaluate radial-set coverage and absolute calibration error."""
    truth, prediction = _coordinate_arrays(y_true, y_pred)
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1.")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and non-negative.")
    errors = np.linalg.norm(truth - prediction, axis=1)
    empirical = float(np.mean(errors <= radius))
    return {
        "nominal_coverage": float(coverage),
        "radius_m": float(radius),
        "empirical_coverage": empirical,
        "ece": abs(empirical - coverage),
        "n": int(len(errors)),
    }
