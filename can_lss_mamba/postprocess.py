from __future__ import annotations

from typing import Sequence


def adjust_probabilities(
    probs: Sequence[Sequence[float]],
    y_hat: Sequence[int],
    w: int = 6,
    alpha: float = 0.3,
    dominant_threshold: float = 0.2,
    uncertain_threshold: float = 0.9,
    normal_suppress_threshold: float = 0.3,
) -> list[list[float]]:
    p = [list(map(float, row)) for row in probs]
    labels = [int(v) for v in y_hat]
    if len(p) != len(labels):
        raise ValueError("y_hat length must match probs rows")

    out = [row[:] for row in p]
    n = len(out)
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        idx = [j for j in range(lo, hi) if j != i]
        neigh = [labels[j] for j in idx]
        denom = max(1, len(neigh))

        attacks = [v for v in neigh if v != 0]
        if not attacks:
            continue

        classes = sorted(set(attacks))
        dom = max(classes, key=lambda c: attacks.count(c))
        r_dom = float(sum(1 for v in neigh if v == dom)) / float(denom)

        c_base = max(range(len(out[i])), key=lambda k: out[i][k])
        p_base = out[i][c_base]
        uncertain = (c_base != dom) or (p_base < uncertain_threshold)

        if r_dom > dominant_threshold and uncertain:
            delta = r_dom * alpha
            kappa = 0.3 if c_base == dom else 1.0
            out[i][dom] += delta * kappa
            if c_base == 0 and r_dom > normal_suppress_threshold:
                out[i][0] -= delta

            out[i] = [max(0.0, v) for v in out[i]]
            s = sum(out[i])
            if s > 0:
                out[i] = [v / s for v in out[i]]

    return out
