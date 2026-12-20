"""Live MLOps distribution drift and alpha-decay telemetry."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import ks_2samp, spearmanr

EPS = 1e-6


def _to_finite_1d(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError(f"'{name}' must contain at least one finite numeric value.")
    return finite


def compute_psi(
    expected: np.ndarray | Sequence[float],
    actual: np.ndarray | Sequence[float],
    bins: int = 10,
) -> float:
    """Compute the Population Stability Index (PSI) between expected and actual distributions.

    Interpretation guidelines:
      - PSI < 0.10: negligible shift (HEALTHY)
      - 0.10 <= PSI < 0.25: moderate shift (WARN)
      - PSI >= 0.25: major shift (RETRAIN_REQUIRED)
    """
    if bins < 2:
        raise ValueError(f"bins must be >= 2, got {bins}.")

    exp = _to_finite_1d(expected, "expected")
    act = _to_finite_1d(actual, "actual")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    interior = np.unique(np.quantile(exp, quantiles[1:-1]))

    if interior.size == 0:
        # Degenerate constant expected distribution: compare against a tight band around the value.
        c = float(exp[0])
        if np.allclose(act, c, atol=1e-12):
            return 0.0
        lo = min(c, float(np.min(act)))
        hi = max(c, float(np.max(act)))
        interior = np.linspace(lo, hi, bins + 1)[1:-1]

    edges = np.concatenate(([-np.inf], interior, [np.inf]))
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / exp.size, EPS, None)
    act_pct = np.clip(act_counts / act.size, EPS, None)
    exp_pct = exp_pct / np.sum(exp_pct)
    act_pct = act_pct / np.sum(act_pct)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def compute_ks_drift(
    expected: np.ndarray | Sequence[float],
    actual: np.ndarray | Sequence[float],
    *,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Run a two-sample Kolmogorov-Smirnov test for covariate/prediction distribution drift."""
    exp = _to_finite_1d(expected, "expected")
    act = _to_finite_1d(actual, "actual")

    res = ks_2samp(exp, act)
    stat = float(res.statistic)
    p_value = float(res.pvalue)
    return {
        "statistic": stat,
        "p_value": p_value,
        "alpha": float(alpha),
        "drift_detected": bool(p_value < alpha),
    }


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    res = spearmanr(x, y)
    val = float(res.statistic)
    return 0.0 if not np.isfinite(val) else val


def compute_rolling_ic(
    signal_series: np.ndarray | Sequence[float],
    forward_returns: np.ndarray | Sequence[float],
    window: int = 60,
    *,
    decay_threshold: float = 0.02,
) -> dict[str, Any]:
    """Compute rolling Spearman rank Information Coefficient (IC) and alpha-decay alert."""
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}.")

    sig = np.asarray(signal_series, dtype=np.float64).ravel()
    ret = np.asarray(forward_returns, dtype=np.float64).ravel()
    if sig.size != ret.size:
        raise ValueError(
            f"signal_series length ({sig.size}) must match forward_returns length ({ret.size})."
        )

    valid_mask = np.isfinite(sig) & np.isfinite(ret)
    sig = sig[valid_mask]
    ret = ret[valid_mask]
    n_obs = int(sig.size)

    if n_obs < 2:
        return {
            "window": int(window),
            "observations": n_obs,
            "overall_ic": 0.0,
            "latest_ic": 0.0,
            "mean_rolling_ic": 0.0,
            "min_rolling_ic": 0.0,
            "threshold": float(decay_threshold),
            "decay_alert": False,
            "rolling_ic_tail": [],
        }

    overall_ic = _safe_spearman(sig, ret)
    if n_obs < window:
        rolling_vals = [overall_ic]
    else:
        rolling_vals = [
            _safe_spearman(sig[end - window : end], ret[end - window : end])
            for end in range(window, n_obs + 1)
        ]

    latest_ic = float(rolling_vals[-1])
    mean_ic = float(np.mean(rolling_vals))
    min_ic = float(np.min(rolling_vals))
    decay_alert = bool(latest_ic < decay_threshold)

    return {
        "window": int(window),
        "observations": n_obs,
        "overall_ic": overall_ic,
        "latest_ic": latest_ic,
        "mean_rolling_ic": mean_ic,
        "min_rolling_ic": min_ic,
        "threshold": float(decay_threshold),
        "decay_alert": decay_alert,
        "rolling_ic_tail": [round(v, 6) for v in rolling_vals[-20:]],
    }


def evaluate_drift_health(
    expected: np.ndarray | Sequence[float],
    actual: np.ndarray | Sequence[float],
    signal_series: np.ndarray | Sequence[float] | None = None,
    forward_returns: np.ndarray | Sequence[float] | None = None,
    *,
    bins: int = 10,
    window: int = 60,
    psi_warn_threshold: float = 0.10,
    psi_retrain_threshold: float = 0.25,
    ks_alpha: float = 0.01,
    ic_warn_threshold: float = 0.02,
    ic_retrain_threshold: float = 0.0,
) -> dict[str, Any]:
    """Evaluate aggregate drift health returning HEALTHY, WARN, or RETRAIN_REQUIRED."""
    psi = compute_psi(expected, actual, bins=bins)
    ks = compute_ks_drift(expected, actual, alpha=ks_alpha)

    rolling_ic: dict[str, Any] | None = None
    rolling_ic_60d: float | None = None
    if signal_series is not None or forward_returns is not None:
        if signal_series is None or forward_returns is None:
            raise ValueError(
                "Both signal_series and forward_returns must be provided together."
            )
        rolling_ic = compute_rolling_ic(
            signal_series,
            forward_returns,
            window=window,
            decay_threshold=ic_warn_threshold,
        )
        rolling_ic_60d = float(rolling_ic["latest_ic"])

    alert_reasons: list[str] = []
    retrain_triggered = False
    warn_triggered = False

    if psi >= psi_retrain_threshold:
        retrain_triggered = True
        alert_reasons.append(
            f"PSI ({psi:.4f}) >= retrain threshold ({psi_retrain_threshold:.2f})"
        )
    elif psi >= psi_warn_threshold:
        warn_triggered = True
        alert_reasons.append(
            f"PSI ({psi:.4f}) >= warn threshold ({psi_warn_threshold:.2f})"
        )

    if ks["drift_detected"]:
        warn_triggered = True
        alert_reasons.append(
            f"KS test detected shift (stat={ks['statistic']:.4f}, p={ks['p_value']:.4g})"
        )

    if rolling_ic is not None and rolling_ic_60d is not None:
        if rolling_ic_60d < ic_retrain_threshold:
            retrain_triggered = True
            alert_reasons.append(
                f"Rolling {window}d IC ({rolling_ic_60d:.4f}) < retrain floor "
                f"({ic_retrain_threshold:.2f})"
            )
        elif rolling_ic["decay_alert"]:
            warn_triggered = True
            alert_reasons.append(
                f"Rolling {window}d IC ({rolling_ic_60d:.4f}) < decay threshold "
                f"({ic_warn_threshold:.2f})"
            )

    if retrain_triggered:
        status = "RETRAIN_REQUIRED"
    elif warn_triggered:
        status = "WARN"
    else:
        status = "HEALTHY"

    return {
        "status": status,
        "psi": psi,
        "ks": ks,
        "rolling_ic": rolling_ic,
        "rolling_ic_60d": rolling_ic_60d,
        "alert_reasons": alert_reasons,
    }
