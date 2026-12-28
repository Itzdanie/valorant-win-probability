"""What the next round is worth: P(team A wins the map) if it wins the next
round vs. if it loses it, for every tier and method, plus how the UI shows it."""

from pathlib import Path

import numpy as np
import pytest

from winprob import predict as P
from winprob.next_round import split_playouts
from winprob.tier1.lookup import exact_win_probability
from winprob.tier1.monte_carlo import simulate_win_probability as tier1_mc
from winprob.tier2.economy_data import ROUND_WIN_RATE
from winprob.tier2.monte_carlo import simulate_win_probability as tier2_mc
from winprob.tier3 import simulate_win_probability as tier3_mc

FULL = "Full buy"
APP = Path(__file__).resolve().parents[1] / "src" / "winprob" / "ui" / "app.py"


def _mixed(nr) -> float:
    return nr.p_round * nr.p_if_win + (1.0 - nr.p_round) * nr.p_if_lose


# --- exact -----------------------------------------------------------------------------

def test_tier2_reference_numbers_at_3_5_full_buys():
    est = P.predict_tier2(3, 5, FULL, FULL).exact
    nr = est.next_round
    assert f"{100 * est.p_a:.2f}" == "34.21"
    assert f"{100 * nr.p_if_win:.2f}" == "43.57"
    assert f"{100 * nr.p_if_lose:.2f}" == "24.82"
    assert f"{100 * nr.swing:+.2f}" == "+18.75"
    assert nr.p_round == pytest.approx(ROUND_WIN_RATE[(FULL, FULL)])
    assert nr.swing_ci is None  # exact: no sampling error


@pytest.mark.parametrize("score", [(0, 0), (1, 0), (3, 5), (6, 6), (12, 0), (0, 12), (11, 11), (12, 11), (11, 12), (12, 12)])
@pytest.mark.parametrize("buys", [(FULL, FULL), (FULL, "Eco"), ("Semi-eco", "Semi-buy")])
def test_tier2_win_probability_is_the_mix_of_the_two_branches(score, buys):
    est = P.predict_tier2(*score, *buys, streak_a=1, streak_b=2).exact
    assert _mixed(est.next_round) == pytest.approx(est.p_a, abs=1e-6)
    assert est.next_round.swing > 0


@pytest.mark.parametrize("score", [(0, 0), (3, 5), (11, 0), (6, 6), (12, 0), (0, 12), (12, 11), (12, 12), (13, 12), (12, 13), (14, 14)])
@pytest.mark.parametrize("a_started", ["atk", "def"])
def test_tier1_branches_are_the_next_scores_and_mix_back(score, a_started):
    a, b = score
    est = P.predict_tier1(a, b, a_started, p_atk=0.55).exact
    nr = est.next_round
    assert nr.p_if_win == pytest.approx(exact_win_probability(a + 1, b, 0.55, a_started))
    assert nr.p_if_lose == pytest.approx(exact_win_probability(a, b + 1, 0.55, a_started))
    assert _mixed(nr) == pytest.approx(est.p_a, abs=1e-9)


@pytest.mark.parametrize("score", [(0, 0), (6, 6), (5, 7)])
def test_tier2_pistol_is_a_coin_flip_whatever_the_buys(score):
    full = P.predict_tier2(*score, FULL, FULL).exact.next_round
    eco = P.predict_tier2(*score, FULL, "Eco", streak_b=3).exact.next_round
    assert full.p_round == eco.p_round == 0.5
    assert (full.p_if_win, full.p_if_lose) == pytest.approx((eco.p_if_win, eco.p_if_lose))


def test_tier2_overtime_entry_is_coin_flip_rounds_win_by_two():
    nr = P.predict_tier2(12, 12, FULL, FULL).exact.next_round
    assert (nr.p_round, nr.p_if_win, nr.p_if_lose) == pytest.approx((0.5, 0.75, 0.25))
    # 12-11: win the map, or fall into that 50/50 overtime
    nr = P.predict_tier2(12, 11, FULL, FULL).exact.next_round
    assert (nr.p_if_win, nr.p_if_lose) == pytest.approx((1.0, 0.5))


# --- every tier and method -------------------------------------------------------------

def _estimates(a, b, n=20_000):
    return [
        *P.predict_tier1(a, b, method="both", n=n).estimates,
        *P.predict_tier2(a, b, FULL, FULL, method="both", n=n).estimates,
        *P.predict_tier3(a, b, 19000, 19000, n=n).estimates,
    ]


def test_match_point_branches_that_end_the_map_are_certain():
    for est in _estimates(12, 0, n=2000):
        assert est.next_round.p_if_win == 1.0
    for est in _estimates(0, 12, n=2000):
        assert est.next_round.p_if_lose == 0.0


@pytest.mark.parametrize("score", [(13, 0), (13, 4), (4, 13)])
def test_a_decided_map_has_no_next_round(score):
    assert all(est.next_round is None for est in _estimates(*score, n=100))


@pytest.mark.parametrize("score", [(14, 12), (13, 15)])
def test_a_map_decided_in_overtime_has_no_next_round(score):
    assert P.predict_tier1(*score).exact.next_round is None
    assert P.predict_tier3(*score, 19000, 19000, n=100).monte_carlo.next_round is None


@pytest.mark.parametrize("score", [(0, 0), (3, 5), (6, 6), (12, 12)])
def test_monte_carlo_agrees_with_exact_and_mixes_back(score):
    for pred in (P.predict_tier1(*score, method="both"), P.predict_tier2(*score, FULL, FULL, method="both")):
        exact, mc = pred.exact.next_round, pred.monte_carlo.next_round
        assert _mixed(mc) == pytest.approx(pred.monte_carlo.p_a, abs=1e-12)
        # 100k playouts: every standard error is under 0.35 points
        assert mc.p_round == pytest.approx(exact.p_round, abs=0.015)
        assert mc.p_if_win == pytest.approx(exact.p_if_win, abs=0.015)
        assert mc.p_if_lose == pytest.approx(exact.p_if_lose, abs=0.015)
        assert mc.swing_ci[0] < mc.swing < mc.swing_ci[1]


def test_swing_interval_keeps_a_width_when_the_branches_are_one_sided():
    won_next = np.array([True] * 30 + [False] * 20)
    nr = split_playouts(won_next, won_next)  # every playout ends the way its first round went
    assert nr.swing == 1.0
    # Newcombe: 1 - sqrt((z^2 / (30 + z^2))^2 + (z^2 / (20 + z^2))^2)
    assert nr.swing_ci == pytest.approx((0.80290, 1.0), abs=1e-5)


def test_tier3_splits_its_own_playouts():
    est = P.predict_tier3(3, 5, 19000, 19000, n=20_000).monte_carlo
    nr = est.next_round
    assert _mixed(nr) == pytest.approx(est.p_a, abs=1e-12)
    assert nr.p_if_lose < est.p_a < nr.p_if_win
    assert nr.swing_ci[0] < nr.swing < nr.swing_ci[1]


@pytest.mark.parametrize("simulate, args", [
    (tier1_mc, (0.52, "atk", 3, 5)),
    (tier2_mc, (3, 5, FULL, FULL, 0, 0)),
    (tier3_mc, (3, 5, 19000, 19000, 0, 0, 0, 0)),
])
def test_splitting_the_playouts_never_changes_the_estimate(simulate, args):
    plain = simulate(*args, 2000, np.random.default_rng(7))
    split = simulate(*args, 2000, np.random.default_rng(7), with_next_round=True)
    assert len(plain) == 3 and split[:3] == plain


def test_monte_carlo_without_playouts_on_both_sides_reports_nothing():
    # the attacker always wins, so no playout shows what losing the round does
    result = tier1_mc(1.0, "atk", 3, 5, 100, np.random.default_rng(0), with_next_round=True)
    assert result[3] is None


# --- UI --------------------------------------------------------------------------------

def _app(tier=2, score=(3, 5), method=None):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["score_a"], at.session_state["score_b"] = score
    at.run()
    if tier != 2:
        at.segmented_control(key="tier").set_value(tier).run()
    if method:
        at.segmented_control(key="method").set_value(method).run()
    if tier == 3 or method:
        at.segmented_control(key="n").set_value(1000).run()
        at.button(key="run").click().run()
    assert not at.exception and not at.error
    return at


def _values(at, label):
    return [m.value for m in at.metric if m.label == label]


WIN, LOSE = "If you win this round", "If you lose this round"


def _swing_lines(at):
    return [m.value for m in at.markdown if "Round swing" in m.value]


def test_ui_shows_the_next_round_next_to_the_prediction():
    at = _app()
    assert _values(at, "Your team") == ["34.21%"]
    assert _values(at, WIN) == ["43.57%"] and _values(at, LOSE) == ["24.82%"]
    assert len(_swing_lines(at)) == 1 and "+18.75 pp" in _swing_lines(at)[0]
    assert not any("swing" in c.value for c in at.caption)  # exact: no interval


@pytest.mark.parametrize("score, win, lose", [((12, 0), "100.00%", None), ((0, 12), None, "0.00%")])
def test_ui_match_point(score, win, lose):
    at = _app(score=score)
    assert win is None or _values(at, WIN) == [win]
    assert lose is None or _values(at, LOSE) == [lose]


@pytest.mark.parametrize("tier", [1, 2])
def test_ui_shows_no_next_round_once_the_map_is_decided(tier):
    at = _app(tier=tier, score=(13, 4))
    assert _values(at, "Your team") == ["100.00%"]
    assert not _values(at, WIN) and not _values(at, LOSE) and not _swing_lines(at)


def test_ui_compare_mode_shows_it_under_each_estimate():
    at = _app(tier=1, method="both")
    assert len(_values(at, WIN)) == len(_values(at, LOSE)) == len(_swing_lines(at)) == 2
    assert sum("confidence interval for the swing" in c.value for c in at.caption) == 1  # MC only


def test_ui_tier_3_shows_it_with_an_interval():
    at = _app(tier=3)
    assert len(_values(at, WIN)) == len(_values(at, LOSE)) == len(_swing_lines(at)) == 1
    assert any("confidence interval for the swing" in c.value for c in at.caption)
