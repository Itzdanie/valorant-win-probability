"""Confidence interval for a simulated win probability, shared by every
tier's Monte Carlo simulator."""

from __future__ import annotations

import math

Z_95 = 1.959963984540054  # two-sided 95% normal quantile


def wilson_interval(p_hat: float, n: int) -> tuple[float, float]:
    """95% Wilson score interval ``(low, high)`` for a proportion ``p_hat``
    observed over ``n`` trials. Unlike ``p_hat +/- z * se``, it keeps a
    nonzero width when there are no wins or all wins.
    """
    z2 = Z_95**2
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denom
    half = Z_95 * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4 * n**2)) / denom
    # The interval always contains p_hat; including it here stops rounding
    # error from nudging a bound past it when p_hat is 0 or 1.
    return max(0.0, min(p_hat, center - half)), min(1.0, max(p_hat, center + half))
