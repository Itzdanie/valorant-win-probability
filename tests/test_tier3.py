import numpy as np
import pytest

from winprob.economy.constants import (
    TEAM_CREDIT_CAP,
    TEAM_LOSS_BONUS_BY_STREAK,
    TEAM_PISTOL_ROUND_CREDITS,
    TEAM_ROUND_WIN_REWARD,
)
from winprob.tier1.exact import solve_linear_system
from winprob.tier1.states import side_for_team_a
from winprob.tier3 import simulate_win_probability
from winprob.tier3.buy_defaults import BUY_HABITS, LOADOUT_CURVE
from winprob.tier3.economy_sim import apply_round_income, buy_phase, draw_buy, draw_survivors, loadout_bands
from winprob.tier3.monte_carlo import _a_is_atk, _no_future_value_in_saving, _sigmoid
from winprob.tier3.regression_defaults import (
    BASE_INTERCEPT,
    HALF2_COEF,
    MAP_EFFECTS,
    POOL_AVERAGE_MAP_EFFECT,
)

INTERCEPT = BASE_INTERCEPT + POOL_AVERAGE_MAP_EFFECT  # pool-average, matching map_name=None
from winprob.tier3.ult_defaults import AGENT_PARAMS
from winprob.tier3.ult_model import GENERIC_BOOST, SLOTS, initial_ready, slot_params, step_ults

# 10+ states for Requirement 7, spanning scores, the overtime entry, and a pistol boundary.
SAMPLE_STATES = [
    (0, 0), (5, 5), (3, 8), (8, 3), (11, 5), (5, 11), (12, 12), (9, 9), (1, 0), (7, 7),
]


# --- Requirement 7: economy/ults off -> matches Tier 1 exactly -------------


@pytest.mark.parametrize("score_a,score_b", SAMPLE_STATES)
def test_economy_off_matches_tier1_exact(score_a, score_b):
    p_atk = 0.55
    a_started = "atk"
    exact = solve_linear_system(p_atk, a_started)[(score_a, score_b)]

    rng = np.random.default_rng(1)
    p_hat, ci_low, ci_high = simulate_win_probability(
        score_a=score_a,
        score_b=score_b,
        bank_a=4000,
        bank_b=4000,
        ults_a=0,
        ults_b=0,
        streak_a=0,
        streak_b=0,
        n=100_000,
        rng=rng,
        a_started=a_started,
        economy_and_ults_affect_outcome=False,
        p_atk=p_atk,
    )
    assert abs(p_hat - exact) < 0.02
    assert ci_low <= p_hat <= ci_high


def test_clinched_states_are_exact_without_simulating():
    rng = np.random.default_rng(0)
    p_hat, lo, hi = simulate_win_probability(
        score_a=13, score_b=5, bank_a=0, bank_b=0, ults_a=0, ults_b=0,
        streak_a=0, streak_b=0, n=100, rng=rng,
    )
    assert p_hat == lo == hi == 1.0


# --- economy effect, isolated from the multi-round attacker-swap confound --


def test_more_gear_always_helps_and_the_first_guns_help_most():
    # Checked on the curve itself, not a full map simulation, where the side
    # swap can hide it.
    worth = loadout_bands(np.array([0.0, 5000.0, 10000.0, 15000.0, 20000.0])) @ np.array(LOADOUT_CURVE)
    gains = np.diff(worth)
    assert (gains > 0).all()
    assert gains[0] > 3 * gains[-1]


def test_ult_boost_sensitivity_sweep_is_monotonic():
    # The project spec asks for a sensitivity analysis from 0 up to the
    # lift_pp-derived logit boost - checked in isolation (one round),
    # since over a full match the effect dilutes the same way the
    # economy's initial lump-sum advantage does (see memory/writeup).
    scales = [0.0, 0.25, 0.5, 0.75, 1.0]
    probs = [_sigmoid(INTERCEPT + scale * GENERIC_BOOST) for scale in scales]
    assert all(b > a for a, b in zip(probs, probs[1:]))


def _buys(bank, survivors, total, last=False, n=20_000):
    phase = buy_phase(np.full(n, total), np.full(n, last))
    return draw_buy(np.random.default_rng(0), np.array(BUY_HABITS, dtype=float),
                    np.full(n, float(bank)), np.full(n, survivors), phase)


def test_the_pistol_loser_saves_in_round_two():
    # real teams: over 90% hold under 5000 of gear and spend ~3000 of their ~10,400
    spent, loadout = _buys(10_400, 0, total=1)
    assert (loadout < 5000).mean() > 0.85
    assert spent.mean() < 4000


def test_a_wiped_team_saves_on_13k_but_not_when_saving_is_pointless():
    _, ordinary = _buys(13_500, 0, total=7)
    _, last_chance = _buys(13_500, 0, total=11, last=True)
    assert (ordinary < 5000).mean() > 0.6
    assert (last_chance < 5000).mean() < 0.05


def test_simulated_rounds_match_how_often_the_last_winner_really_wins_again():
    # Real 2026 rounds: 87.6% in round 2, 49.8% in round 3.
    # P(win map) can't show this, so play single rounds from the simulator's own parts.
    curve = np.array(LOADOUT_CURVE)
    rng = np.random.default_rng(0)
    n = 40_000
    won = np.ones(n, dtype=bool)
    winner_bank = apply_round_income(np.zeros(n), won, np.zeros(n, dtype=np.int64), rng)
    loser_bank = apply_round_income(np.zeros(n), ~won, np.ones(n, dtype=np.int64), rng)
    habits = np.array(BUY_HABITS, dtype=float)
    phase = buy_phase(np.full(n, 1), np.zeros(n, dtype=bool))
    _, winner_gear = draw_buy(rng, habits, winner_bank, draw_survivors(rng, won), phase)
    _, loser_gear = draw_buy(rng, habits, loser_bank, draw_survivors(rng, ~won), phase)
    again = _sigmoid((loadout_bands(winner_gear) - loadout_bands(loser_gear)) @ curve).mean()
    assert again == pytest.approx(0.876, abs=0.03)


def test_a_is_atk_matches_tier1_side_rule():
    # one swap after round 12, a_started="atk"
    assert _a_is_atk(np.array([0, 11]), True).tolist() == [True, True]
    assert _a_is_atk(np.array([12, 20]), True).tolist() == [False, False]
    # overtime starts on the starting side, then swaps every round
    assert _a_is_atk(np.array([24, 25, 26]), True).tolist() == [True, False, True]
    # and agrees with Tier 1's scalar rule everywhere, both starting sides
    played = np.arange(40)
    for started in ("atk", "def"):
        expected = [side_for_team_a(int(n), started) == "atk" for n in played]
        assert _a_is_atk(played, started == "atk").tolist() == expected


# --- economy constants (checked against real data - see constants.py) -----


def test_loss_bonus_increases_with_streak_and_caps_at_three():
    assert TEAM_LOSS_BONUS_BY_STREAK[1] < TEAM_LOSS_BONUS_BY_STREAK[2] < TEAM_LOSS_BONUS_BY_STREAK[3]
    assert TEAM_LOSS_BONUS_BY_STREAK[3] < TEAM_ROUND_WIN_REWARD  # winning always pays more than any loss bonus


def test_map_name_none_matches_pool_average():
    rng1 = np.random.default_rng(9)
    p_default, _, _ = simulate_win_probability(
        score_a=5, score_b=5, bank_a=19000, bank_b=19000, ults_a=0, ults_b=0,
        streak_a=0, streak_b=0, n=20_000, rng=rng1, ult_boost_scale=0.0,
    )
    rng2 = np.random.default_rng(9)
    p_explicit_none, _, _ = simulate_win_probability(
        score_a=5, score_b=5, bank_a=19000, bank_b=19000, ults_a=0, ults_b=0,
        streak_a=0, streak_b=0, n=20_000, rng=rng2, ult_boost_scale=0.0, map_name=None,
    )
    assert p_default == p_explicit_none


def test_map_name_changes_the_single_round_attacker_edge_correctly():
    # Checked as one round's logit, not a full map simulation: over a whole
    # map, a bigger attacker edge can actually hurt the team that holds it
    # only briefly before switching to defense for a longer stretch (the
    # same effect confirmed in Tier 1 at 5-5 with p_atk > 0.5) - so this
    # has to be isolated from that confound to test cleanly.
    # abyss has the single highest real attacker win rate of the 12 maps;
    # ascent the most negative.
    from winprob.tier3.regression_defaults import BASE_INTERCEPT, MAP_EFFECTS

    logit_abyss = BASE_INTERCEPT + MAP_EFFECTS["abyss"]
    logit_ascent = BASE_INTERCEPT + MAP_EFFECTS["ascent"]
    assert _sigmoid(logit_abyss) > _sigmoid(logit_ascent)


def test_unknown_map_name_raises_a_clear_error():
    with pytest.raises(ValueError, match="isn't one of the maps"):
        simulate_win_probability(
            score_a=5, score_b=5, bank_a=19000, bank_b=19000, ults_a=0, ults_b=0,
            streak_a=0, streak_b=0, n=100, rng=np.random.default_rng(0), map_name="not_a_real_map",
        )


def test_all_12_maps_are_present_in_map_effects():
    expected = {
        "abyss", "ascent", "bind", "breeze", "corrode", "fracture",
        "haven", "lotus", "pearl", "split", "summit", "sunset",
    }
    assert set(MAP_EFFECTS) == expected


def test_no_future_value_in_saving_round_12_always_forces():
    # whoever's playing it, round 12 (total == 11) always forces - round 13
    # resets the economy regardless of outcome
    assert _no_future_value_in_saving(np.array([6]), np.array([5]), np.array([11]))[0]
    assert _no_future_value_in_saving(np.array([0]), np.array([11]), np.array([11]))[0]


def test_no_future_value_in_saving_match_point_forces():
    # my loss would let the opponent clinch at 13 - no future to save for
    assert _no_future_value_in_saving(np.array([9]), np.array([12]), np.array([21]))[0]
    # opponent isn't close enough yet - normal round, no reason to force
    assert not _no_future_value_in_saving(np.array([12]), np.array([9]), np.array([21]))[0]


def test_no_future_value_in_saving_tie_into_overtime_forces():
    # I'm at 12, opponent at 11: winning clinches, but losing just ties
    # 12-12 and overtime resets credits anyway - force either way
    assert _no_future_value_in_saving(np.array([12]), np.array([11]), np.array([23]))[0]


def test_no_future_value_in_saving_is_false_for_an_ordinary_round():
    assert not _no_future_value_in_saving(np.array([6]), np.array([4]), np.array([10]))[0]


def test_a_team_never_spends_more_than_it_has():
    for bank in (0, 3000, 9000, 14_000, 22_000, 45_000):
        for survivors in range(6):
            for total in (1, 2, 7, 11):
                spent, _ = _buys(bank, survivors, total, n=500)
                assert (spent <= bank).all() and (spent >= 0).all()


def test_draw_survivors_matches_real_win_loss_distributions():
    rng = np.random.default_rng(0)
    n = 50_000
    won_survivors = draw_survivors(rng, np.ones(n, dtype=bool))
    lost_survivors = draw_survivors(rng, np.zeros(n, dtype=bool))
    assert abs(won_survivors.mean() - 2.85) < 0.05
    assert abs(lost_survivors.mean() - 0.17) < 0.05
    assert (won_survivors >= 0).all() and (won_survivors <= 5).all()


def test_apply_round_income_respects_the_credit_cap():
    rng = np.random.default_rng(0)
    bank = np.full(1000, TEAM_CREDIT_CAP - 100.0)
    won = np.ones(1000, dtype=bool)
    new_bank = apply_round_income(
        bank, won, np.zeros(1000, dtype=np.int64), rng
    )
    assert (new_bank <= TEAM_CREDIT_CAP).all()


# --- ult model ---------------------------------------------------------------


def _fresh_state(n, ready_first=0):
    ready = np.zeros((n, SLOTS), dtype=bool)
    ready[:, :ready_first] = True
    return ready, np.zeros((n, SLOTS), dtype=np.int64), np.zeros((n, SLOTS), dtype=bool)


def test_a_ready_unused_ult_stays_ready_and_a_used_one_is_empty_next_round():
    # the two real-data facts the step relies on (37k and 53k observed transitions)
    rng = np.random.default_rng(0)
    params = slot_params(["omen"] * SLOTS)
    ready, age, post = _fresh_state(5000, ready_first=SLOTS)
    used, next_ready, _, next_post = step_ults(rng, ready, age, post, params)
    assert not next_ready[used].any()  # spent -> never ready next round
    assert next_ready[~used].all()  # ready and unused -> stays ready
    assert next_post[used].all()


def test_nothing_is_used_from_a_team_with_no_ready_ults():
    rng = np.random.default_rng(0)
    used, _, _, _ = step_ults(rng, *_fresh_state(500), slot_params(None))
    assert not used.any()


def test_use_rate_differs_by_agent_as_in_the_real_data():
    rng = np.random.default_rng(0)
    ready, age, post = _fresh_state(20_000, ready_first=SLOTS)
    omen_used, *_ = step_ults(rng, ready, age, post, slot_params(["omen"] * SLOTS))
    raze_used, *_ = step_ults(rng, ready, age, post, slot_params(["raze"] * SLOTS))
    assert abs(omen_used.mean() - AGENT_PARAMS["omen"][1]) < 0.01
    assert abs(raze_used.mean() - AGENT_PARAMS["raze"][1]) < 0.01
    assert raze_used.mean() > omen_used.mean() + 0.2  # Omen's is held far more often


def test_slot_params_validation_errors_are_descriptive():
    with pytest.raises(ValueError, match="unknown agents"):
        slot_params(["omen", "raze", "jett", "sova", "not_an_agent"])
    with pytest.raises(ValueError, match="5 agents"):
        slot_params(["omen", "raze"])
    with pytest.raises(ValueError, match="between 0 and 5"):
        initial_ready(6, None)
    with pytest.raises(ValueError, match="disagrees"):
        initial_ready(2, [True, False, False, False, False])


def test_ready_ults_cannot_be_given_at_a_pistol_round():
    for score in [(0, 0), (6, 6)]:
        with pytest.raises(ValueError, match="pistol and overtime"):
            simulate_win_probability(
                score_a=score[0], score_b=score[1], bank_a=800, bank_b=800, ults_a=1, ults_b=0,
                streak_a=0, streak_b=0, n=10, rng=np.random.default_rng(0),
            )


def test_a_team_with_more_ready_ults_has_the_edge_when_all_else_is_equal():
    # whole-map effect is small, so use many playouts at a mid-half state (round 11)
    kw = dict(score_a=5, score_b=5, bank_a=19000, bank_b=19000, streak_a=0, streak_b=0,
              n=200_000, a_started="def", ults_b=0)
    p_more, _, _ = simulate_win_probability(**kw, ults_a=0, rng=np.random.default_rng(3))
    ready = [True] * SLOTS
    p_ult, _, _ = simulate_win_probability(
        **{**kw, "ults_a": SLOTS}, ready_a=ready, agents_a=["chamber", "cypher", "raze", "jett", "veto"],
        rng=np.random.default_rng(3),
    )
    assert p_ult > p_more


def test_ults_reset_to_not_ready_at_the_start_of_overtime():
    # in OT every round starts with nothing ready, so ult state can't matter:
    # a 12-12 start is the same with or without ult knobs on.
    kw = dict(score_a=12, score_b=12, bank_a=0, bank_b=0, ults_a=0, ults_b=0,
              streak_a=0, streak_b=0, n=20_000)
    p0, _, _ = simulate_win_probability(**kw, rng=np.random.default_rng(5), ult_boost_scale=0.0)
    p1, _, _ = simulate_win_probability(**kw, rng=np.random.default_rng(5), ult_boost_scale=1.0)
    assert p0 == p1


# --- team-level economy scale (constants.py: per-player values x 5) -------------


def test_a_won_round_pays_team_scale_income_not_a_single_players():
    rng = np.random.default_rng(0)
    n = 5000
    bank = apply_round_income(
        np.zeros(n), np.ones(n, dtype=bool), np.zeros(n, dtype=np.int64), rng,
    )
    # 5 x 3000 for the win + ~4 kills x 200
    assert bank.mean() == pytest.approx(TEAM_ROUND_WIN_REWARD + 4.0 * 200, abs=60)


def test_a_team_can_afford_a_full_buy_after_a_couple_of_wins():
    rng = np.random.default_rng(1)
    n = 2000
    bank = np.zeros(n)
    won = np.ones(n, dtype=bool)
    for _ in range(2):  # pistol credits spent, then two straight wins
        bank = apply_round_income(bank, won, np.zeros(n, dtype=np.int64), rng)
    phase = buy_phase(np.full(n, 7), np.zeros(n, dtype=bool))
    _, loadout = draw_buy(rng, np.array(BUY_HABITS, dtype=float), bank, np.zeros(n, dtype=np.int64), phase)
    assert (loadout > 15_000).mean() > 0.95  # a Full buy, not stuck on an eco


def test_pistol_round_starts_with_the_real_team_total():
    assert TEAM_PISTOL_ROUND_CREDITS == 4000  # real data: round-1 team credits are 5 x 800


def test_simulated_attacker_loadout_edge_matches_the_real_data_not_a_built_in_bias(monkeypatch):
    # Real VCT gun rounds: attacker minus defender loadout averages +0.13k (first
    # half) and +0.34k (second half) credits. With the spike-plant bonus in Tier 3's
    # income it came out ~+1.75k / +1.89k - on top of the attacker edge already in the
    # fitted intercept, a double count - so the plant bonus is left out of income.
    from winprob.tier3 import monte_carlo as mc

    seen, real = [], mc.loadout_bands
    sides, real_side = [], mc._a_is_atk

    def spy_bands(loadout):
        seen.append(loadout.copy())
        return real(loadout)

    def spy_side(total, started):
        sides.append((total.copy(), real_side(total, started)))
        return sides[-1][1]

    monkeypatch.setattr(mc, "loadout_bands", spy_bands)
    monkeypatch.setattr(mc, "_a_is_atk", spy_side)
    simulate_win_probability(
        score_a=0, score_b=0, bank_a=0, bank_b=0, ults_a=0, ults_b=0, streak_a=0, streak_b=0,
        n=6000, rng=np.random.default_rng(0), ult_boost_scale=0.0, map_name="haven",
    )
    gaps = []
    for (total, a_atk), a, b in zip(sides, seen[::2], seen[1::2]):  # team A's gear, then team B's
        keep = (total + 1 <= 24) & ~np.isin(total + 1, (1, 13))  # gun rounds, regulation
        gaps.append(np.where(a_atk, a - b, b - a)[keep] / 1000.0)
    mean_gap_thousands = np.concatenate(gaps).mean()
    assert abs(mean_gap_thousands) < 0.6  # real: 0.13-0.34; with the plant bonus: ~1.8


def test_survivors_gear_is_not_stacked_on_top_of_a_full_buy():
    # real loadouts almost never pass ~27k; stacking once made them 34k
    for survivors in range(6):
        spent, loadout = _buys(30_000, survivors, total=7)
        assert loadout.max() < 22_000
    assert spent.mean() < 12_000  # five players already armed only top up


def test_11_6_lead_is_not_undone_by_one_lost_round():
    # Just lost a round and low on money, but needs 2 of the next 7. An even
    # 50/50 team wins this 96% of the time; stacked gear made it 83%.
    p, _, _ = simulate_win_probability(
        11, 6, 16000, 20000, 0, 0, 1, 0, 20_000, np.random.default_rng(0), 0, 2, "atk"
    )
    assert p > 0.88


def test_buy_phase_is_the_same_in_both_halves():
    # indexes into PHASES: 0 after pistol, 1 third round, 2 last chance, 3 ordinary
    total = np.array([1, 2, 3, 10, 13, 14, 15, 22])
    assert buy_phase(total, np.zeros(8, dtype=bool)).tolist() == [0, 1, 3, 3, 0, 1, 3, 3]
    assert (buy_phase(total, np.ones(8, dtype=bool)) == 2).all()


def test_every_buy_in_the_fitted_table_holds_gear_of_its_own_type():
    # a buy type that can be drawn must have a mean loadout inside its band, or a
    # "Full buy" could come out holding nothing
    probability, _, loadout = np.moveaxis(np.array(BUY_HABITS, dtype=float), 3, 0)
    assert np.allclose(probability.sum(axis=-1), 1.0, atol=2e-4)
    bucket = np.searchsorted([5000, 10000, 15000], loadout, side="right")
    drawable = probability > 0
    assert (bucket == np.arange(4))[drawable].all()
    # draw_buy gives the last type whatever probability is left over by rounding
    assert (drawable[..., 3] | (probability[..., :3].sum(axis=-1) > 1 - 1e-9)).all()


def test_swapping_the_teams_mirrors_the_tier3_answer():
    # each team's credits, survivors, streak and score must reach its own buy, not the other's
    n = 100_000
    a = dict(score_a=9, bank_a=12_000, survivors_a=0, streak_a=2, ults_a=3)
    b = dict(score_b=11, bank_b=24_000, survivors_b=4, streak_b=0, ults_b=1)
    flip = {"a": "b", "b": "a"}
    swapped = {k[:-1] + flip[k[-1]]: v for k, v in {**a, **b}.items()}
    p, _, _ = simulate_win_probability(**a, **b, n=n, rng=np.random.default_rng(0), a_started="atk")
    q, _, _ = simulate_win_probability(**swapped, n=n, rng=np.random.default_rng(1), a_started="def")
    assert abs(p + q - 1.0) < 4 * np.sqrt(2 * p * (1 - p) / n)
