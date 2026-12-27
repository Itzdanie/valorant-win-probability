"""Tier 3's buy policy, survivor carryover, and round income.

What a team buys is drawn from what real teams did in the same spot: the
credits they had, how many players survived last round, and whether it was
the round after a pistol, the one after that, a round where saving is
pointless, or any other. The fitted table is ``buy_defaults.py``.

An earlier version saved only when the bank was under 5000. That never
happened: the smallest loss bonus alone is 9500 for the team, while real
teams save at 10-15k because they are thinking about the next round.
"""

from __future__ import annotations

import numpy as np

from winprob.economy.buy_type import ECO_MAX, SEMI_BUY_MAX, SEMI_ECO_MAX
from winprob.economy.constants import (
    KILL_REWARD,
    TEAM_CREDIT_CAP,
    TEAM_LOSS_BONUS_BY_STREAK,
    TEAM_ROUND_WIN_REWARD,
)
from winprob.tier1.states import ROUNDS_PER_HALF

PHASES = ("after pistol", "third round", "last chance", "ordinary")
CREDIT_CUTS = np.array([10000.0, 12500.0, 15000.0, 17500.0, 20000.0, 25000.0, 30000.0])
MAX_SURVIVOR_BIN = 3  # 3, 4 and 5 survivors buy alike

LOADOUT_KNOTS = np.array([0.0, ECO_MAX, SEMI_ECO_MAX, SEMI_BUY_MAX, np.inf])

# Real medians were ~4.4-4.9 (win) and ~1.8-2.4 (loss) kills per team-round
# (see winprob.economy.constants); kept as round, fixed numbers rather than
# simulated kill-by-kill, since only their average economic contribution
# matters for the round-win model here, not their variance.
MEAN_KILLS_IF_WON = 4.0
MEAN_KILLS_IF_LOST = 2.0

# team-total loss bonus, indexed by streak 0-3 (0 unused)
_LOSS_BONUS_ARRAY = np.array([0, *(TEAM_LOSS_BONUS_BY_STREAK[k] for k in (1, 2, 3))])

# Own-team survivor count (0-5) by round outcome, from the real data: a
# won round leaves a real, varied spread of survivors (mean 2.85); a lost
# round is overwhelmingly a full wipe (mean 0.17).
SURVIVOR_DIST = {
    True: np.array([0.015, 0.148, 0.240, 0.271, 0.224, 0.102]),
    False: np.array([0.886, 0.072, 0.030, 0.010, 0.002, 0.000]),
}


def buy_phase(total: np.ndarray, last_chance: np.ndarray) -> np.ndarray:
    """Index into ``PHASES`` for a gun round, from rounds already played."""
    in_half = total % ROUNDS_PER_HALF
    return np.where(last_chance, 2, np.where(in_half == 1, 0, np.where(in_half == 2, 1, 3)))


def loadout_bands(loadout: np.ndarray) -> np.ndarray:
    """Split each loadout into thousands of credits inside each buy-type band.
    The first rifles and shields are worth far more than topping up a full buy."""
    low, high = LOADOUT_KNOTS[:-1], LOADOUT_KNOTS[1:]
    return (np.clip(np.asarray(loadout, dtype=float)[:, None], low, high) - low) / 1000.0


def draw_buy(
    rng: np.random.Generator,
    habits: np.ndarray,
    bank: np.ndarray,
    survivors: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """What each team spends this round and the gear it then holds (kept gear
    included), drawn from ``habits`` (``buy_defaults.BUY_HABITS`` as an array)."""
    credit = np.searchsorted(CREDIT_CUTS, bank, side="right")
    cell = habits[phase, credit, np.minimum(survivors, MAX_SURVIVOR_BIN)]
    kind = (rng.random(len(bank))[:, None] > np.cumsum(cell[:, 0], axis=1)[:, :-1]).sum(axis=1)
    rows = np.arange(len(bank))
    return np.minimum(cell[rows, 1, kind], bank), cell[rows, 2, kind]


def draw_survivors(rng: np.random.Generator, won: np.ndarray) -> np.ndarray:
    """How many of a team's own players survive this round, by outcome."""
    n = len(won)
    survivors = np.zeros(n, dtype=np.int64)
    for outcome in (True, False):
        mask = won == outcome
        count = int(mask.sum())
        if count > 0:
            survivors[mask] = rng.choice(6, size=count, p=SURVIVOR_DIST[outcome])
    return survivors


def apply_round_income(
    bank_after_spend: np.ndarray,
    won: np.ndarray,
    streak_after: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """A team's bank after this round's win/loss bonus and kill reward,
    capped at the team credit cap. All amounts are team totals (five players).

    The spike-plant bonus is deliberately NOT included, though it is real
    income for attackers (300/player, validated). Fed through this model's
    buy buckets it gave attackers ~+1.7k of loadout per round against
    +0.13k to +0.34k in the real data, on top of the attacker edge already
    in the fitted intercept (a double count). Without it the simulated gap
    is +0.18k / +0.26k, matching the real data.
    """
    bonus = np.where(won, TEAM_ROUND_WIN_REWARD, _LOSS_BONUS_ARRAY[streak_after])
    kills_mean = np.where(won, MEAN_KILLS_IF_WON, MEAN_KILLS_IF_LOST)
    kills = rng.poisson(kills_mean)

    income = bonus + kills * KILL_REWARD
    return np.minimum(bank_after_spend + income, TEAM_CREDIT_CAP)
