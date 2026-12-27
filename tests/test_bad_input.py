"""Bad input to the CLI and data loaders: a clear error and exit code 2,
never a traceback or a made-up number."""

from pathlib import Path

import numpy as np
import pytest

from winprob.cli import main
from winprob.predict import predict_tier1, predict_tier3
from winprob.tier1.monte_carlo import simulate_win_probability as tier1_mc
from winprob.validation import InvalidStateError

ROUNDS_CSV = str(Path(__file__).parent / "fixtures" / "rounds_fixture.csv")
BANKS = ["--bank-a", "19000", "--bank-b", "19000"]


def rejected(capsys, *argv) -> str:
    """Run the CLI, check it refused the input cleanly, and return the message."""
    code = main(list(argv))
    out, err = capsys.readouterr()
    assert code == 2 and out == "" and err.startswith("error:")
    return err


# --- attacker round-win rate ------------------------------------------------------


@pytest.mark.parametrize("p_atk", ["7", "-0.5", "nan"])
def test_tier3_and_match_reject_a_round_win_rate_that_is_not_a_probability(capsys, p_atk):
    argv = ["predict", "--tier", "3", "--score", "5-5", *BANKS, "--n", "50", "--no-economy", f"--p-atk={p_atk}"]
    assert "p_atk is a probability" in rejected(capsys, *argv)
    argv = ["match", "vlr-fx-1", "--rounds", ROUNDS_CSV, f"--p-atk={p_atk}"]
    assert "p_atk is a probability" in rejected(capsys, *argv)


@pytest.mark.parametrize("p_atk", ["0", "1"])
def test_a_round_win_rate_of_0_or_1_is_explained_when_overtime_could_never_end(capsys, p_atk):
    # sides swap every overtime round, so each pair splits 1-1 forever
    assert "overtime never ends" in rejected(capsys, "predict", "--tier", "1", "--score", "5-5", "--p-atk", p_atk)


def test_simulators_refuse_an_endless_overtime_but_still_answer_a_map_that_ends():
    with pytest.raises(ValueError, match="overtime never ends"):
        tier1_mc(1.0, "atk", 12, 12, 10, np.random.default_rng(0))
    with pytest.raises(ValueError, match="overtime never ends"):
        predict_tier3(12, 12, 0.0, 0.0, n=10, economy_and_ults_affect_outcome=False, p_atk=0.0)
    # 5-5 with attackers always winning: 7-5 at half, then B attacks and wins out
    assert predict_tier1(5, 5, p_atk=1.0, method="mc", n=10).monte_carlo.p_a == 0.0


# --- Monte Carlo playouts ---------------------------------------------------------


@pytest.mark.parametrize("n", ["0", "-5"])
@pytest.mark.parametrize(
    "state",
    [
        ["--tier", "1", "--score", "5-5", "--method", "mc"],
        ["--tier", "2", "--score", "12-12", "--compare"],
        ["--tier", "3", "--score", "5-5", *BANKS],
    ],
)
def test_monte_carlo_needs_at_least_one_playout(capsys, state, n):
    assert "n (Monte Carlo playouts) must be at least 1" in rejected(capsys, "predict", *state, "--n", n)


# --- Tier 3 credits and agents ----------------------------------------------------


@pytest.mark.parametrize("team", ["a", "b"])
def test_credits_that_are_not_a_number_are_rejected(capsys, team):
    banks = {"a": "19000", "b": "19000", team: "nan"}
    err = rejected(capsys, "predict", "--tier", "3", "--score", "5-5", "--bank-a", banks["a"], "--bank-b", banks["b"], "--n", "50")
    assert f"bank_{team} must be a number" in err


@pytest.mark.parametrize("team", ["a", "b"])
def test_a_team_with_the_same_agent_twice_is_rejected(capsys, team):
    # with jett listed twice, "--ready-a jett" also counted as two ready ults
    err = rejected(
        capsys, "predict", "--tier", "3", "--score", "5-5", *BANKS, "--n", "50",
        f"--agents-{team}", "jett,jett,omen,sova,cypher", f"--ready-{team}", "jett",
    )
    assert f"agents_{team}" in err and "more than once: ['jett']" in err


# --- solve / converge -------------------------------------------------------------


def test_a_stalled_secant_solve_points_to_bisection(capsys):
    # an ordinary question that has an answer (bisection finds it)
    argv = ["solve", "--score", "11-1", "--a-started", "def", "--target", "0.5"]
    assert "bisection" in rejected(capsys, *argv, "--method", "secant")
    assert main(argv) == 0


@pytest.mark.parametrize(
    "args,message",
    [
        (["--trials", "0"], "--trials must be at least 1"),
        (["--trials", "-1"], "--trials must be at least 1"),
        (["--max-n", "0"], "--max-n must be over 100"),
        (["--max-n", "100"], "--max-n must be over 100"),
        (["--score", "13-5"], "already over"),
        (["--score", "13-13"], "up to the 12-12 overtime entry"),
    ],
)
def test_converge_explains_settings_it_cannot_study(capsys, tmp_path, args, message):
    out = tmp_path / "c.png"
    assert message in rejected(capsys, "converge", "--trials", "2", "--max-n", "300", "--out", str(out), *args)
    assert not out.exists()
