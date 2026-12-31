"""Audited wrappers for obstacle loss and floor-censored RSSI observations."""

import numpy as np

from obstacles import calculate_obstacle_loss


def audited_obstacle_loss(x1, y1, x2, y2, obstacles):
    """Return checked obstacle loss and crossed obstacle names."""
    total_loss_db, crossed_names = calculate_obstacle_loss(
        x1, y1, x2, y2, obstacles
    )
    if not np.isfinite(total_loss_db) or total_loss_db < 0:
        raise ValueError("Obstacle loss must be finite and non-negative.")
    if not isinstance(crossed_names, list):
        raise TypeError("Obstacle names must be returned as a list.")
    return float(total_loss_db), crossed_names


def validate_rssi(rssi_dbm, floor_dbm=-110.0):
    """Validate negative RSSI values and identify floor-censored readings."""
    values = np.asarray(rssi_dbm, dtype=float)
    if not np.isfinite(floor_dbm) or floor_dbm >= 0:
        raise ValueError("The RSSI floor must be a finite negative dBm value.")
    if np.any(~np.isfinite(values)):
        raise ValueError("RSSI values must be finite; represent missing data with NaN separately.")
    if np.any(values > 0) or np.any(values < floor_dbm):
        raise ValueError(
            "RSSI must be negative and within the configured floor "
            f"[{floor_dbm}, 0] dBm."
        )
    censored = values <= floor_dbm
    return values, censored


def floor_censor(rssi_dbm, floor_dbm=-110.0):
    """Clip weak RSSI to the receiver floor and return its censoring mask."""
    values = np.asarray(rssi_dbm, dtype=float)
    if np.any(~np.isfinite(values)):
        raise ValueError("Cannot floor-censor non-finite RSSI values.")
    if not np.isfinite(floor_dbm) or floor_dbm >= 0:
        raise ValueError("The RSSI floor must be a finite negative dBm value.")
    censored = values <= floor_dbm
    return np.maximum(values, floor_dbm), censored
