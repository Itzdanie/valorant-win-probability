"""What the next round is worth: P(team A wins the map) if team A wins the
next round, if it loses it, and the swing between the two."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from winprob.numerics.confidence import wilson_interval


@dataclass(frozen=True)
class NextRound:
    """``p_round`` is P(team A wins the next round), so the win probability now
    is ``p_round * p_if_win + (1 - p_round) * p_if_lose``. ``swing_ci`` is the
    95% interval on the swing (Monte Carlo only)."""

    p_round: float
    p_if_win: float
    p_if_lose: float
    swing_ci: tuple[float, float] | None = None

    @property
    def swing(self) -> float:
        return self.p_if_win - self.p_if_lose


def split_playouts(a_wins: np.ndarray, a_won_next: np.ndarray) -> NextRound | None:
    """Split one set of playouts by who won their first simulated round.
    ``None`` if every playout went the same way: the other branch is unseen."""
    n_win = int(a_won_next.sum())
    n_lose = a_won_next.size - n_win
    if n_win == 0 or n_lose == 0:
        return None
    p_win = float(a_wins[a_won_next].mean())
    p_lose = float(a_wins[~a_won_next].mean())
    win_low, win_high = wilson_interval(p_win, n_win)
    lose_low, lose_high = wilson_interval(p_lose, n_lose)
    # Newcombe's interval for a difference: combine the two Wilson intervals
    swing = p_win - p_lose
    ci = (
        max(-1.0, swing - math.hypot(p_win - win_low, lose_high - p_lose)),
        min(1.0, swing + math.hypot(win_high - p_win, p_lose - lose_low)),
    )
    return NextRound(n_win / a_won_next.size, p_win, p_lose, ci)
