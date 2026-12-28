"""Every tier's simulator reports a 95% Wilson interval. Checked against the
Wilson definition itself, not the shared helper."""

import numpy as np
import pytest

from winprob.tier1.monte_carlo import simulate_win_probability as tier1_mc
from winprob.tier2.monte_carlo import simulate_win_probability as tier2_mc
from winprob.tier3.monte_carlo import simulate_win_probability as tier3_mc

Z = 1.959963984540054
N = 50


def _tier1(score_a, score_b):
    return tier1_mc(0.5, "atk", score_a, score_b, N, np.random.default_rng(0))


def _tier2(score_a, score_b):
    return tier2_mc(score_a, score_b, "Full buy", "Full buy", 0, 0, N, np.random.default_rng(0))


def _tier3(score_a, score_b):
    # coin-flip rounds, so that 0-12 and 12-0 are as lopsided as in Tier 1
    return tier3_mc(
        score_a, score_b, 20_000, 20_000, 0, 0, 0, 0, N, np.random.default_rng(0),
        economy_and_ults_affect_outcome=False,
    )


all_tiers = pytest.mark.parametrize("simulate", [_tier1, _tier2, _tier3])


@all_tiers
def test_zero_simulated_wins_does_not_claim_certainty(simulate):
    p_hat, ci_low, ci_high = simulate(0, 12)
    assert p_hat == 0.0
    assert ci_low == 0.0
    assert ci_high == pytest.approx(Z**2 / (N + Z**2))


@all_tiers
def test_all_simulated_wins_does_not_claim_certainty(simulate):
    p_hat, ci_low, ci_high = simulate(12, 0)
    assert p_hat == 1.0
    assert ci_low == pytest.approx(N / (N + Z**2))
    assert ci_high == 1.0


@all_tiers
def test_bounds_solve_the_wilson_score_equation(simulate):
    p_hat, ci_low, ci_high = simulate(8, 10)
    assert 0.0 < ci_low < p_hat < ci_high < 1.0
    for bound in (ci_low, ci_high):
        assert (p_hat - bound) ** 2 == pytest.approx(Z**2 * bound * (1.0 - bound) / N)


@all_tiers
@pytest.mark.parametrize("score_a,score_b,winner", [(13, 5, 1.0), (5, 13, 0.0)])
def test_decided_map_is_still_exact(simulate, score_a, score_b, winner):
    assert simulate(score_a, score_b) == (winner, winner, winner)
