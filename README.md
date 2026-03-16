# can-lss-mambas

Implementation of the actionable 2026 CAN IDS feature pipeline for CAN-LSS-Mamba experiments.

## What is implemented

- CAN row parsing for `Timestamp`, `ID`, `DLC`, `DATA` with missing-value to zero handling.
- Payload standardization (`[N,8]` bytes -> z-score features).
- 8 engineered time-difference features.
- Behaviour feature extraction from predicted labels over context windows `{5,10,20}`.
- Probability adjustment post-layer (`w=6`, `alpha=0.3` defaults).
- End-to-end feature builders for base and augmented vectors.
- CLI to generate JSON outputs from CSV.

## Quick start

```bash
python -m can_lss_mamba.cli --input data.csv --output-prefix run1
python -m can_lss_mamba.cli --input data.csv --output-prefix run1 --label-col Label --k-attack 4
```

Outputs:

- `run1_x_base.json`
- `run1_time_features.json`
- (if labels supplied) `run1_x_full.json`, `run1_phi_std.json`
- (if `--apply-adjust`) `run1_probs_adjusted.json`
