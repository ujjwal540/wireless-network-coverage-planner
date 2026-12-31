"""CSV adapter for independent Wi-Fi RSSI localization datasets."""

import csv
import os

import numpy as np


def load_external_wifi_csv(path, x_column="x_m", y_column="y_m",
                           rssi_columns=None, ap_prefix="rssi_"):
    """Load coordinates, RSSI values, and a missing-AP mask without split mutation."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"External Wi-Fi CSV not found: {path}")
    with open(path, "r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("External Wi-Fi CSV must have a header.")
        names = list(reader.fieldnames)
        if x_column not in names or y_column not in names:
            raise ValueError(
                f"CSV must contain coordinate columns {x_column!r} and {y_column!r}."
            )
        selected = list(rssi_columns) if rssi_columns is not None else [
            name for name in names if name.lower().startswith(ap_prefix.lower())
        ]
        if not selected or any(name not in names for name in selected):
            raise ValueError("No valid RSSI columns were found in the CSV.")
        rows = list(reader)

    if not rows:
        raise ValueError("External Wi-Fi CSV contains no data rows.")

    def numeric_column(name):
        result = []
        for row_number, row in enumerate(rows, start=2):
            raw = row.get(name, "")
            if raw is None or not raw.strip():
                result.append(np.nan)
                continue
            try:
                result.append(float(raw))
            except ValueError as error:
                raise ValueError(
                    f"Non-numeric value in column {name!r}, row {row_number}."
                ) from error
        return np.asarray(result, dtype=float)

    coordinates = np.column_stack((numeric_column(x_column), numeric_column(y_column)))
    if np.any(~np.isfinite(coordinates)):
        raise ValueError("External ground-truth coordinates must all be finite.")
    rssi = np.column_stack([numeric_column(name) for name in selected])
    observed_mask = np.isfinite(rssi)
    if np.any(rssi[observed_mask] >= 0):
        raise ValueError("Observed Wi-Fi RSSI values must be negative dBm values.")
    return {
        "coordinates": coordinates,
        "rssi_dbm": rssi,
        "observed_mask": observed_mask,
        "rssi_columns": selected,
        "row_count": int(len(rows)),
        "source_path": os.path.abspath(path),
    }


def evaluate_external(model, dataset, floor_dbm=-110.0, predictor=None):
    """Evaluate a pre-fitted estimator on external rows with explicit AP masks.

    By default, the model receives RSSI columns followed by binary observation
    masks. Supply ``predictor`` when its training feature layout differs.
    """
    coordinates = np.asarray(dataset["coordinates"], dtype=float)
    rssi = np.asarray(dataset["rssi_dbm"], dtype=float)
    mask = np.asarray(dataset["observed_mask"], dtype=bool)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("External coordinates must have shape (n_samples, 2).")
    if rssi.ndim != 2 or mask.shape != rssi.shape or len(rssi) != len(coordinates):
        raise ValueError("External RSSI and mask arrays have incompatible shapes.")
    if np.any(~np.isfinite(coordinates)):
        raise ValueError("External ground-truth coordinates must be finite.")
    if not np.isfinite(floor_dbm) or floor_dbm >= 0:
        raise ValueError("floor_dbm must be a finite negative value.")
    imputed = np.where(mask, rssi, floor_dbm)
    features = np.column_stack((imputed, mask.astype(float)))
    predictions = np.asarray(
        predictor(model, features) if predictor is not None else model.predict(features),
        dtype=float,
    )
    if predictions.shape != coordinates.shape or np.any(~np.isfinite(predictions)):
        raise ValueError("The external estimator must return finite (n_samples, 2) coordinates.")
    errors = np.linalg.norm(coordinates - predictions, axis=1)
    return {
        "n": int(len(errors)),
        "mean_error_m": float(np.mean(errors)),
        "median_error_m": float(np.median(errors)),
        "p90_error_m": float(np.percentile(errors, 90)),
        "observed_ap_fraction": float(np.mean(mask)),
        "errors_m": errors,
        "predictions": predictions,
    }
