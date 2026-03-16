from __future__ import annotations

from typing import Sequence


def zscore_features(x: Sequence[Sequence[float]], mean: Sequence[float] | None = None, std: Sequence[float] | None = None) -> tuple[list[list[float]], list[float], list[float]]:
    rows = [list(map(float, r)) for r in x]
    if not rows:
        return [], [], []

    d = len(rows[0])
    if mean is None:
        mean = [sum(r[c] for r in rows) / len(rows) for c in range(d)]
    else:
        mean = list(map(float, mean))

    if std is None:
        std = []
        for c in range(d):
            m = mean[c]
            var = sum((r[c] - m) ** 2 for r in rows) / len(rows)
            std.append(var**0.5)
    else:
        std = list(map(float, std))

    std = [1.0 if s < 1e-12 else s for s in std]
    z = [[(r[c] - mean[c]) / std[c] for c in range(d)] for r in rows]
    return z, mean, std


def _window_indices(i: int, n: int, w: int) -> list[int]:
    lo = max(0, i - w)
    hi = min(n, i + w + 1)
    return [j for j in range(lo, hi) if j != i]


def behavior_features(y_hat: Sequence[int], k_attack: int, windows: Sequence[int] = (5, 10, 20)) -> list[list[float]]:
    labels = [int(v) for v in y_hat]
    n = len(labels)
    if n == 0:
        return []

    out = [[] for _ in range(n)]
    for w in windows:
        for i in range(n):
            idx = _window_indices(i, n, int(w))
            neigh = [labels[j] for j in idx]
            denom = max(1, len(neigh))

            counts = []
            for c in range(1, k_attack + 1):
                cnt = sum(1 for v in neigh if v == c)
                counts.append(cnt)
                out[i].append(float(cnt))
                out[i].append(float(cnt) / float(denom))

            atk_cnt = sum(1 for v in neigh if v != 0)
            atk_ratio = float(atk_cnt) / float(denom)
            if atk_cnt > 0 and k_attack > 0:
                dom_idx = max(range(len(counts)), key=lambda ix: counts[ix])
                dom_class = dom_idx + 1
                dom_count = counts[dom_idx]
            else:
                dom_class = 0
                dom_count = 0

            out[i].append(float(atk_cnt))
            out[i].append(atk_ratio)
            out[i].append(float(dom_class))
            out[i].append(float(dom_count))

    return out
