# Actionable extraction and CAN‑LSS‑Mamba mapping for the 2026 Mamba‑based CAN IDS

## Executive summary

The 2026 paper **“A mamba‑based lightweight and dynamically adaptive intrusion detection framework for in‑vehicle CAN bus”** contains two portable ideas for a CAN‑LSS‑Mamba thesis implementation:

1. A temporal channel from timestamp-derived features (8 engineered inter-arrival features) passed into a Mamba/SSM stack.
2. A dynamic adaptive post-layer that uses local predicted-label context and probability adjustment.

This note maps those ideas to concrete implementation steps, flags paper ambiguities, and provides pseudocode templates.

## 1) Pipeline mapping

```mermaid
flowchart LR
  A[Raw CAN logs: Timestamp, ID, DLC, DATA] --> B[Preprocess parse + fill missing + standardize DATA]
  A --> C[Compute 8 time-difference features]
  C --> D[Mamba temporal stack]
  B --> E[Base features: payload + ID + DLC + time latent]
  E --> F[Train temporary classifier]
  F --> G[Context windows over predicted labels w in {5,10,20}]
  G --> H[Behaviour features Phi(i)]
  E --> I[Augment x_full = concat(x_base, Phi_std)]
  H --> I
  I --> J[Train final classifier]
  J --> K[Inference-time probability adjuster: w=6, alpha=0.3]
  K --> L[Final class]
```

## 2) Core reproducible details from the paper

- Fields used: Timestamp, ID, DLC, DATA.
- Missing values filled with `"00"`.
- DATA is standardized (Z-score style).
- Timestamp channel uses 8 engineered time-difference features:
  - TimeDiff-ZScore
  - TimeDiff-MinMax
  - TimeDiff-Robust
  - TimeDiff-LogNorm
  - TimeDiff-Ratio
  - TimeDiff-Mean-W5
  - TimeDiff-Std-W5
  - TimeDiff-RelDev-W5
- Behaviour-feature windows use `w in {5,10,20}`.
- Probability adjuster uses `w = 6`, `alpha = 0.3`, with rule-based trigger thresholds.

## 3) Ambiguities you should fix explicitly in thesis code

The paper leaves several implementation details underspecified. Decide and document these in your repo:

- Definition of base `dt`: global consecutive messages vs per-ID intervals.
- DATA normalization granularity: per-byte-position vs global.
- Train-only fit for normalization stats (recommended to avoid leakage).
- Exact decomposition of their reported base feature dimensionality.
- How the fixed split and cross-validation are combined.

## 4) CAN‑LSS‑Mamba implementation blueprint

Use this as the default observation design:

- `x_t = [payload_z8, id_encoding, dlc_encoding, tdiff_feat8]`
- Backbone: CAN‑LSS‑Mamba over `(B, T, D)`.
- Head: per-message logits.
- Optional post-processing:
  - Behaviour features `Phi(i)` for second-stage model, or
  - probability adjustment directly on softmax outputs.

## 5) Pseudocode templates

### 5.1 Time-difference features

```python
def compute_time_features(timestamps):
    dt = [0.0] + [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
    dt = np.asarray(dt, dtype=np.float64)

    z = (dt - dt.mean()) / (dt.std() + 1e-12)
    mm = (dt - dt.min()) / (dt.max() - dt.min() + 1e-12)
    med = np.median(dt)
    iqr = np.percentile(dt, 75) - np.percentile(dt, 25)
    rb = (dt - med) / (iqr + 1e-12)

    ln = np.log1p(np.clip(dt, a_min=0.0, a_max=None))
    ln = (ln - ln.mean()) / (ln.std() + 1e-12)
    ratio = dt / (dt.mean() + 1e-12)

    mean_w5 = rolling_mean(dt, 5)
    std_w5 = rolling_std(dt, 5)
    rel_w5 = (dt - mean_w5) / (mean_w5 + 1e-12)

    return np.stack([z, mm, rb, ln, ratio, mean_w5, std_w5, rel_w5], axis=-1).astype(np.float32)
```

### 5.2 Behaviour features from predicted labels

```python
def behaviour_features(y_hat, K_attack, windows=(5, 10, 20)):
    T = len(y_hat)
    chunks = []

    for w in windows:
        feat = np.zeros((T, 2 * K_attack + 4), dtype=np.float32)
        for i in range(T):
            lo, hi = max(0, i - w), min(T, i + w + 1)
            idx = [j for j in range(lo, hi) if j != i]
            neigh = y_hat[idx]
            denom = max(1, len(neigh))

            for c in range(1, K_attack + 1):
                cnt = np.sum(neigh == c)
                feat[i, 2 * (c - 1)] = cnt
                feat[i, 2 * (c - 1) + 1] = cnt / denom

            atk_cnt = np.sum(neigh != 0)
            counts = [np.sum(neigh == c) for c in range(1, K_attack + 1)]
            dom_c = (int(np.argmax(counts)) + 1) if atk_cnt > 0 else 0
            dom_cnt = max(counts) if atk_cnt > 0 else 0

            feat[i, 2 * K_attack + 0] = atk_cnt
            feat[i, 2 * K_attack + 1] = atk_cnt / denom
            feat[i, 2 * K_attack + 2] = dom_c
            feat[i, 2 * K_attack + 3] = dom_cnt

        chunks.append(feat)

    phi = np.concatenate(chunks, axis=-1)  # shape: [T, 6K + 12]
    return zscore(phi)
```

### 5.3 Probability adjustment post-layer

```python
def adjust_probs(probs, y_hat, w=6, alpha=0.3):
    out = probs.copy()
    T, C = out.shape

    for i in range(T):
        lo, hi = max(0, i - w), min(T, i + w + 1)
        idx = [j for j in range(lo, hi) if j != i]
        neigh = y_hat[idx]
        denom = max(1, len(neigh))

        atk = neigh[neigh != 0]
        if len(atk) == 0:
            continue

        dom = int(np.bincount(atk).argmax())
        r_dom = np.sum(neigh == dom) / denom

        c_base = int(np.argmax(out[i]))
        p_base = out[i, c_base]
        uncertain = (c_base != dom) or (p_base < 0.9)

        if r_dom > 0.2 and uncertain:
            delta = r_dom * alpha
            kappa = 0.3 if c_base == dom else 1.0
            out[i, dom] += delta * kappa
            if c_base == 0 and r_dom > 0.3:
                out[i, 0] -= delta

            out[i] = np.maximum(out[i], 0)
            out[i] /= out[i].sum() + 1e-12

    return out
```

## 6) Suggested ablations for thesis results

Minimum ablation set:

1. Payload-only
2. ID-only
3. Timing-only (8 engineered features)
4. Fused payload+ID+DLC+timing
5. Fused + behaviour features and/or probability adjuster

Recommended reporting:

- Per-class precision/recall/F1, macro-F1
- ROC-AUC/PR-AUC (OVR)
- FPR under normal-only slices
- Inference latency and throughput
- Params/MACs

## 7) Practical evaluation protocol (leakage-aware)

- Prefer blocked temporal splits over purely random splits.
- Fit scalers on train only.
- If using behaviour features derived from predictions, generate them from out-of-fold predictions on training data before fitting second-stage models.
- Keep inference post-layer optional behind a config flag for fair ablations.

## 8) Notes on T-shaped windows

The 2026 paper references T-shaped windows only as a baseline method; it does not define a T-shaped window as part of its proposed main pipeline. Do not assume T-shaped window hyperparameters are specified for the proposed model.
