"""Tier 3 Monte Carlo: Tier 1's score/side state, plus exact credits,
survivors, and ults ready (0-5) per team. Monte Carlo only - too many
combinations to enumerate exactly (project spec).

Each round, a team's buy (credits spent, and the gear it ends up holding) is
drawn from what real teams did with the same credits, survivors and kind of
round. That loadout feeds the fitted round-win regression (plus an ult-use boost on the logit) to get a
round-win probability, oriented by which side team A is on (reusing Tier
1's side rules exactly). Credits, survivors, and effectively the economy
all reset at the real pistol rounds and in overtime, matching how the
real game resets them.

Setting ``economy_and_ults_affect_outcome=False`` makes round-win
probability always equal ``p_atk`` - credits, survivors, and ults still
evolve in the background, but don't feed back into the outcome - which is
what Requirement 7 checks: with that off, Tier 3 should reduce to Tier 1's
own model, round for round.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from winprob.economy.constants import TEAM_OVERTIME_ROUND_CREDITS, TEAM_PISTOL_ROUND_CREDITS
from winprob.tier1.overtime import ENDLESS_OVERTIME
from winprob.numerics.confidence import wilson_interval
from winprob.next_round import split_playouts
from winprob.tier1.states import ROUNDS_PER_HALF, WIN_SCORE, Side, map_winner
from winprob.tier3.buy_defaults import BUY_HABITS, LOADOUT_CURVE
from winprob.tier3.economy_sim import (
    apply_round_income,
    buy_phase,
    draw_buy,
    draw_survivors,
    loadout_bands,
)
from winprob.tier3.regression_defaults import (
    BASE_INTERCEPT,
    HALF2_COEF,
    MAP_EFFECTS,
    POOL_AVERAGE_MAP_EFFECT,
)
from winprob.tier3.ult_model import SLOTS, initial_ready, slot_params, step_ults

_HABITS = np.array(BUY_HABITS, dtype=float)
_CURVE = np.array(LOADOUT_CURVE)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _map_winner_vec(score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    """Vectorized :func:`winprob.tier1.states.map_winner`: 1.0/0.0 if
    decided, NaN if not."""
    both_in_ot = (score_a >= ROUNDS_PER_HALF) & (score_b >= ROUNDS_PER_HALF)
    margin = score_a - score_b
    a_wins = (both_in_ot & (margin >= 2)) | (~both_in_ot & (score_a == WIN_SCORE))
    b_wins = (both_in_ot & (margin <= -2)) | (~both_in_ot & (score_b == WIN_SCORE))
    return np.where(a_wins, 1.0, np.where(b_wins, 0.0, np.nan))


def _no_future_value_in_saving(my_score: np.ndarray, opp_score: np.ndarray, total: np.ndarray) -> np.ndarray:
    """True when there's no reason to save credits this round instead of
    spending everything affordable: either this is round 12 (whatever's
    banked gets wiped by round 13's pistol reset regardless of outcome),
    losing this round ends the map outright (match point against me), or
    I'm one win from clinching but losing just ties 12-12 into overtime's
    own reset.
    """
    round_12 = total == ROUNDS_PER_HALF - 1
    my_loss_ends_it = _map_winner_vec(my_score, opp_score + 1) == 0.0
    one_win_from_clinch_but_tie_resets = (my_score == ROUNDS_PER_HALF) & (opp_score == ROUNDS_PER_HALF - 1)
    return round_12 | my_loss_ends_it | one_win_from_clinch_but_tie_resets


def _a_is_atk(total: np.ndarray, a_started_atk: bool) -> np.ndarray:
    """Vectorized version of Tier 1's side rule: one swap after round 12,
    another at the start of overtime (round 25 is on the starting side),
    then a swap every round."""
    in_half1 = total < ROUNDS_PER_HALF
    in_ot = total >= 2 * ROUNDS_PER_HALF
    ot_parity_even = ((total - 2 * ROUNDS_PER_HALF) % 2) == 0
    half2_side_atk = not a_started_atk
    ot_side_atk = np.where(ot_parity_even, a_started_atk, half2_side_atk)
    return np.where(in_half1, a_started_atk, np.where(in_ot, ot_side_atk, half2_side_atk))


def simulate_win_probability(
    score_a: int,
    score_b: int,
    bank_a: float,
    bank_b: float,
    ults_a: int,
    ults_b: int,
    streak_a: int,
    streak_b: int,
    n: int,
    rng: np.random.Generator,
    survivors_a: int = 0,
    survivors_b: int = 0,
    a_started: Side = "atk",
    economy_and_ults_affect_outcome: bool = True,
    p_atk: float = 0.5,
    ult_boost_scale: float = 1.0,
    map_name: str | None = None,
    agents_a: Sequence[str] | None = None,
    agents_b: Sequence[str] | None = None,
    ready_a: Sequence[bool] | None = None,
    ready_b: Sequence[bool] | None = None,
    with_next_round: bool = False,
) -> tuple:
    """Estimate P(team A wins the map) from a Tier 3 state over ``n``
    simulated playouts. Returns ``(p_hat, ci_low, ci_high)``.

    ``map_name``, if given, uses that map's real fitted attack-side effect
    (one of the 12 in ``winprob.tier3.regression_defaults.MAP_EFFECTS``);
    otherwise falls back to the round-count-weighted average across all 12.

    Ults are tracked per player slot. ``ults_a``/``ults_b`` is how many of
    each team's ults are ready now (the first that many slots, or exactly the
    slots flagged in ``ready_a``/``ready_b``). ``agents_a``/``agents_b`` (five
    agent names each) give every slot its real charge speed, use rate and win
    boost; left as None, slots use the pooled generic values. Ults can't be
    ready at the start of a pistol round or an overtime round (they reset).

    With ``with_next_round=True`` a fourth value is returned: the same playouts
    split by who won their first round (see :mod:`winprob.next_round`), or
    ``None`` if the map is over or every playout's first round went the same way.
    """
    winner = map_winner(score_a, score_b)
    if winner is not None:
        return (winner, winner, winner, None) if with_next_round else (winner, winner, winner)

    if map_name is None:
        map_effect = POOL_AVERAGE_MAP_EFFECT
    elif map_name in MAP_EFFECTS:
        map_effect = MAP_EFFECTS[map_name]
    else:
        raise ValueError(
            f"{map_name!r} isn't one of the maps the round-win model was fit on: "
            f"{sorted(MAP_EFFECTS)}"
        )

    a_started_atk = a_started == "atk"

    params_a = slot_params(agents_a)
    params_b = slot_params(agents_b)
    flags_a = initial_ready(ults_a, ready_a)
    flags_b = initial_ready(ults_b, ready_b)
    start_total = score_a + score_b
    starts_on_reset = start_total in (0, ROUNDS_PER_HALF) or start_total >= 2 * ROUNDS_PER_HALF
    if starts_on_reset and (flags_a.any() or flags_b.any()):
        raise ValueError(
            f"ults can't be ready at the start of round {start_total + 1} "
            "(pistol and overtime rounds reset every ult); pass no ready ults."
        )

    sa = np.full(n, score_a, dtype=np.int64)
    sb = np.full(n, score_b, dtype=np.int64)
    bank_a_arr = np.full(n, float(bank_a))
    bank_b_arr = np.full(n, float(bank_b))
    ready_a_arr = np.tile(flags_a, (n, 1))
    ready_b_arr = np.tile(flags_b, (n, 1))
    # slots start at the age they'd have if the half had begun empty
    age0 = start_total % ROUNDS_PER_HALF if start_total < 2 * ROUNDS_PER_HALF else 0
    age_a_arr = np.full((n, SLOTS), age0, dtype=np.int64)
    age_b_arr = np.full((n, SLOTS), age0, dtype=np.int64)
    post_a_arr = np.zeros((n, SLOTS), dtype=bool)
    post_b_arr = np.zeros((n, SLOTS), dtype=bool)
    streak_a_arr = np.full(n, streak_a, dtype=np.int64)
    streak_b_arr = np.full(n, streak_b, dtype=np.int64)
    survivors_a_arr = np.full(n, survivors_a, dtype=np.int64)
    survivors_b_arr = np.full(n, survivors_b, dtype=np.int64)

    a_wins = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    a_won_next = None  # who won each playout's first round

    while active.any():
        idx = np.flatnonzero(active)
        total = sa[idx] + sb[idx]
        pistol = (total == 0) | (total == ROUNDS_PER_HALF)
        overtime = total >= 2 * ROUNDS_PER_HALF
        reset = pistol | overtime
        a_is_atk = _a_is_atk(total, a_started_atk)

        bank_a_arr[idx] = np.where(pistol, TEAM_PISTOL_ROUND_CREDITS, bank_a_arr[idx])
        bank_b_arr[idx] = np.where(pistol, TEAM_PISTOL_ROUND_CREDITS, bank_b_arr[idx])
        bank_a_arr[idx] = np.where(overtime, TEAM_OVERTIME_ROUND_CREDITS, bank_a_arr[idx])
        bank_b_arr[idx] = np.where(overtime, TEAM_OVERTIME_ROUND_CREDITS, bank_b_arr[idx])
        # gear (and so survivor carryover) resets along with credits at a
        # pistol round or in overtime, same as the real economy.
        survivors_a_arr[idx] = np.where(reset, 0, survivors_a_arr[idx])
        survivors_b_arr[idx] = np.where(reset, 0, survivors_b_arr[idx])
        # ult points reset at pistol rounds and in overtime too
        reset_col = reset[:, None]
        for ready_arr, age_arr, post_arr in (
            (ready_a_arr, age_a_arr, post_a_arr),
            (ready_b_arr, age_b_arr, post_b_arr),
        ):
            ready_arr[idx] = np.where(reset_col, False, ready_arr[idx])
            age_arr[idx] = np.where(reset_col, 0, age_arr[idx])
            post_arr[idx] = np.where(reset_col, False, post_arr[idx])

        force_a = _no_future_value_in_saving(sa[idx], sb[idx], total)
        force_b = _no_future_value_in_saving(sb[idx], sa[idx], total)
        fixed_credits = np.where(pistol, TEAM_PISTOL_ROUND_CREDITS, TEAM_OVERTIME_ROUND_CREDITS)
        spend_a, loadout_a = draw_buy(rng, _HABITS, bank_a_arr[idx], survivors_a_arr[idx], buy_phase(total, force_a))
        spend_b, loadout_b = draw_buy(rng, _HABITS, bank_b_arr[idx], survivors_b_arr[idx], buy_phase(total, force_b))
        spend_a, loadout_a = np.where(reset, fixed_credits, spend_a), np.where(reset, fixed_credits, loadout_a)
        spend_b, loadout_b = np.where(reset, fixed_credits, spend_b), np.where(reset, fixed_credits, loadout_b)

        if economy_and_ults_affect_outcome:
            gear_edge_a = (loadout_bands(loadout_a) - loadout_bands(loadout_b)) @ _CURVE
            gear_edge_atk = np.where(a_is_atk, gear_edge_a, -gear_edge_a)
            half2 = (~(total < ROUNDS_PER_HALF)).astype(float)
            logit = BASE_INTERCEPT + map_effect + gear_edge_atk + HALF2_COEF * half2

            # each ready ult adds its agent's boost to its own team's side of the round
            boost_a = (ready_a_arr[idx] * params_a["boost"]).sum(axis=1)
            boost_b = (ready_b_arr[idx] * params_b["boost"]).sum(axis=1)
            logit += ult_boost_scale * np.where(a_is_atk, boost_a - boost_b, boost_b - boost_a)

            p_atk_wins = _sigmoid(logit)
            p_a_wins_round = np.where(a_is_atk, p_atk_wins, 1.0 - p_atk_wins)
            # pistol rounds are ~50/50 regardless of buy (project spec) - not
            # run through the regression at all.
            p_a_wins_round = np.where(pistol, 0.5, p_a_wins_round)
        else:
            # matches Tier 1 exactly when this toggle is off (Requirement 7):
            # Tier 1 has no pistol-round special case, so neither does this.
            if p_atk in (0.0, 1.0) and (overtime & (sa[idx] == sb[idx])).any():
                raise ValueError(ENDLESS_OVERTIME.format(p_atk=p_atk))
            p_a_wins_round = np.where(a_is_atk, p_atk, 1.0 - p_atk)

        a_wins_round = rng.random(idx.size) < p_a_wins_round
        if a_won_next is None:  # first pass: every playout is active
            a_won_next = a_wins_round

        # ults evolve every round whether or not they feed the outcome
        _, ready_a_arr[idx], age_a_arr[idx], post_a_arr[idx] = step_ults(
            rng, ready_a_arr[idx], age_a_arr[idx], post_a_arr[idx], params_a
        )
        _, ready_b_arr[idx], age_b_arr[idx], post_b_arr[idx] = step_ults(
            rng, ready_b_arr[idx], age_b_arr[idx], post_b_arr[idx], params_b
        )

        # a pistol loss hard-resets the streak to 1 (fresh economy),
        # regardless of whatever streak was carried in - same rule as Tier 2.
        streak_after_a = np.where(pistol, np.where(a_wins_round, 0, 1), np.where(a_wins_round, 0, np.minimum(streak_a_arr[idx] + 1, 3)))
        streak_after_b = np.where(pistol, np.where(~a_wins_round, 0, 1), np.where(~a_wins_round, 0, np.minimum(streak_b_arr[idx] + 1, 3)))

        bank_a_arr[idx] = apply_round_income(
            bank_a_arr[idx] - spend_a, a_wins_round, streak_after_a,
            rng,
        )
        bank_b_arr[idx] = apply_round_income(
            bank_b_arr[idx] - spend_b, ~a_wins_round, streak_after_b,
            rng,
        )

        streak_a_arr[idx] = streak_after_a
        streak_b_arr[idx] = streak_after_b
        survivors_a_arr[idx] = draw_survivors(rng, a_wins_round)
        survivors_b_arr[idx] = draw_survivors(rng, ~a_wins_round)

        sa[idx] += a_wins_round
        sb[idx] += ~a_wins_round

        both_in_ot = (sa[idx] >= ROUNDS_PER_HALF) & (sb[idx] >= ROUNDS_PER_HALF)
        margin = sa[idx] - sb[idx]
        decided_ot = both_in_ot & (np.abs(margin) >= 2)
        decided_regulation = (~both_in_ot) & ((sa[idx] == WIN_SCORE) | (sb[idx] == WIN_SCORE))
        decided = decided_ot | decided_regulation

        decided_idx = idx[decided]
        a_wins[decided_idx] = np.where(decided_ot[decided], margin[decided] > 0, sa[decided_idx] == WIN_SCORE)
        active[decided_idx] = False

    p_hat = float(a_wins.mean())
    ci_low, ci_high = wilson_interval(p_hat, n)
    if with_next_round:
        return p_hat, ci_low, ci_high, split_playouts(a_wins, a_won_next)
    return p_hat, ci_low, ci_high
