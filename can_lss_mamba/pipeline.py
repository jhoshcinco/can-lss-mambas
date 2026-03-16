from __future__ import annotations

from .behavior import behavior_features, zscore_features
from .preprocessing import CANRecord, compute_dt, records_to_arrays, standardize_payload, time_diff_features


def _concat_rows(*matrices: list[list[float]]) -> list[list[float]]:
    if not matrices:
        return []
    n = len(matrices[0])
    out = []
    for i in range(n):
        row = []
        for m in matrices:
            row.extend(m[i])
        out.append(row)
    return out


def build_base_features(records: list[CANRecord], per_id_dt: bool = False) -> dict[str, list]:
    timestamps, meta, payload = records_to_arrays(records)
    ids = [[float(m[0])] for m in meta]
    dlc = [[float(m[1])] for m in meta]

    payload_z, payload_mean, payload_std = standardize_payload(payload)
    dt = compute_dt(timestamps, per_id=[m[0] for m in meta] if per_id_dt else None)
    tfeat = time_diff_features(dt)

    x_base = _concat_rows(payload_z, ids, dlc, tfeat) if payload_z else []
    return {
        "x_base": x_base,
        "payload_mean": payload_mean,
        "payload_std": payload_std,
        "timestamps": timestamps,
        "ids": [m[0] for m in meta],
        "dlc": [m[1] for m in meta],
        "time_features": tfeat,
    }


def build_augmented_features(
    x_base: list[list[float]],
    y_hat_temp: list[int],
    k_attack: int,
    windows: tuple[int, int, int] = (5, 10, 20),
) -> dict[str, list]:
    phi_raw = behavior_features(y_hat_temp, k_attack=k_attack, windows=windows)
    phi_std, phi_mean, phi_stddev = zscore_features(phi_raw)
    x_full = _concat_rows(x_base, phi_std)
    return {
        "x_full": x_full,
        "phi_raw": phi_raw,
        "phi_std": phi_std,
        "phi_mean": phi_mean,
        "phi_stddev": phi_stddev,
    }
