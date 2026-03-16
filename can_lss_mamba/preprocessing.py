from __future__ import annotations

import ast
import csv
import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass
class CANRecord:
    timestamp: float
    can_id: int
    dlc: int
    data: list[int]  # len 8, 0..255


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    s = str(value).strip().lower()
    return s in {"", "nan", "none", "null", "missing"}


def _parse_int_like(value: object, default: int = 0) -> int:
    if _is_missing(value):
        return default
    s = str(value).strip().lower()
    if s.startswith("0b"):
        return int(s, 2)
    if s.startswith("0x"):
        return int(s, 16)
    if set(s).issubset({"0", "1"}) and len(s) > 1:
        return int(s, 2)
    try:
        return int(s)
    except ValueError:
        return default


def _tokenize_data(data_field: object) -> list[str]:
    if _is_missing(data_field):
        return []
    if isinstance(data_field, (list, tuple)):
        return [str(x).strip() for x in data_field]

    s = str(data_field).strip()
    if not s:
        return []

    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(x).strip() for x in parsed]
        except (ValueError, SyntaxError):
            pass

    if "," in s:
        return [tok.strip() for tok in s.split(",") if tok.strip()]
    if " " in s:
        return [tok.strip() for tok in s.split(" ") if tok.strip()]
    if len(s) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in s):
        return [s[i : i + 2] for i in range(0, len(s), 2)]
    return [s]


def _parse_byte(token: object) -> int:
    if _is_missing(token):
        return 0
    s = str(token).strip().lower()
    if s == "00":
        return 0
    if s.startswith("0x"):
        return max(0, min(255, int(s, 16)))
    if set(s).issubset({"0", "1"}) and len(s) in {8, 16}:
        return max(0, min(255, int(s[-8:], 2)))
    if all(c in "0123456789abcdef" for c in s) and len(s) <= 2:
        return max(0, min(255, int(s, 16)))
    try:
        return max(0, min(255, int(float(s))))
    except ValueError:
        return 0


def parse_data_field(data_field: object) -> list[int]:
    tokens = _tokenize_data(data_field)
    parsed = [_parse_byte(tok) for tok in tokens]
    if len(parsed) < 8:
        parsed.extend([0] * (8 - len(parsed)))
    return parsed[:8]


def parse_can_row(row: dict[str, object]) -> CANRecord:
    timestamp = float(row.get("Timestamp", 0.0) or 0.0)
    can_id = _parse_int_like(row.get("ID", 0), default=0)
    dlc = _parse_int_like(row.get("DLC", 0), default=0)
    data = parse_data_field(row.get("DATA", ""))
    return CANRecord(timestamp=timestamp, can_id=can_id, dlc=dlc, data=data)


def parse_can_csv(path: str) -> list[CANRecord]:
    out: list[CANRecord] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out.append(parse_can_row(row))
    return out


def compute_dt(timestamps: Sequence[float], per_id: Sequence[int] | None = None) -> list[float]:
    if not timestamps:
        return []

    ts = [float(t) for t in timestamps]
    if per_id is None:
        dt = [0.0]
        dt.extend(max(0.0, ts[i] - ts[i - 1]) for i in range(1, len(ts)))
        return dt

    dt: list[float] = []
    last_t: dict[int, float] = {}
    for t, cid in zip(ts, per_id):
        c = int(cid)
        prev = last_t.get(c)
        dt.append(0.0 if prev is None else max(0.0, t - prev))
        last_t[c] = t
    return dt


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * q
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def _rolling_mean(x: Sequence[float], w: int) -> list[float]:
    out: list[float] = []
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        seg = x[lo : i + 1]
        out.append(_mean(seg))
    return out


def _rolling_std(x: Sequence[float], w: int) -> list[float]:
    out: list[float] = []
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        seg = x[lo : i + 1]
        out.append(_std(seg))
    return out


def time_diff_features(dt: Sequence[float], w: int = 5) -> list[list[float]]:
    x = [float(v) for v in dt]
    if not x:
        return []

    eps = 1e-12
    mean_x = _mean(x)
    std_x = _std(x)
    min_x = min(x)
    max_x = max(x)

    z = [(v - mean_x) / (std_x + eps) for v in x]
    mm = [(v - min_x) / (max_x - min_x + eps) for v in x]

    med = _percentile(x, 0.5)
    q75 = _percentile(x, 0.75)
    q25 = _percentile(x, 0.25)
    robust = [(v - med) / ((q75 - q25) + eps) for v in x]

    log_raw = [math.log1p(max(0.0, v)) for v in x]
    log_m = _mean(log_raw)
    log_s = _std(log_raw)
    logn = [(v - log_m) / (log_s + eps) for v in log_raw]

    ratio = [v / (mean_x + eps) for v in x]
    mean_w = _rolling_mean(x, w)
    std_w = _rolling_std(x, w)
    rel_dev = [(v - mw) / (mw + eps) for v, mw in zip(x, mean_w)]

    return [
        [z[i], mm[i], robust[i], logn[i], ratio[i], mean_w[i], std_w[i], rel_dev[i]]
        for i in range(len(x))
    ]


def standardize_payload(payload: Sequence[Sequence[float]], mean: Sequence[float] | None = None, std: Sequence[float] | None = None) -> tuple[list[list[float]], list[float], list[float]]:
    rows = [list(map(float, row)) for row in payload]
    if any(len(r) != 8 for r in rows):
        raise ValueError("payload must have shape [N, 8]")
    if not rows:
        return [], [0.0] * 8, [1.0] * 8

    if mean is None:
        mean = [_mean([r[c] for r in rows]) for c in range(8)]
    else:
        mean = list(map(float, mean))

    if std is None:
        std = [_std([r[c] for r in rows]) for c in range(8)]
    else:
        std = list(map(float, std))

    std = [1.0 if s < 1e-12 else s for s in std]
    z = [[(r[c] - mean[c]) / std[c] for c in range(8)] for r in rows]
    return z, mean, std


def records_to_arrays(records: Iterable[CANRecord]) -> tuple[list[float], list[list[int]], list[list[int]]]:
    rs = list(records)
    timestamps = [r.timestamp for r in rs]
    meta = [[r.can_id, r.dlc] for r in rs]
    payload = [r.data for r in rs]
    return timestamps, meta, payload
