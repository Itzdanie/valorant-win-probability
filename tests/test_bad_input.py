"""Bad input to the CLI and data loaders: a clear error and exit code 2,
never a traceback or a made-up number."""

from pathlib import Path

import numpy as np
import pytest

from winprob.cli import main
from winprob.data.loading import load_buys, load_rounds
from winprob.predict import predict_tier1, predict_tier3
from winprob.reporting.match import load_match_rounds, step_through
from winprob.tier1.monte_carlo import simulate_win_probability as tier1_mc
from winprob.validation import InvalidStateError

BUYS_CSV = str(Path(__file__).parent / "fixtures" / "buys_fixture.csv")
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
        (["--score", "14-12"], "already over"),
    ],
)
def test_converge_explains_settings_it_cannot_study(capsys, tmp_path, args, message):
    out = tmp_path / "c.png"
    assert message in rejected(capsys, "converge", "--trials", "2", "--max-n", "300", "--out", str(out), *args)
    assert not out.exists()


def test_solve_and_converge_answer_in_overtime(capsys, tmp_path):
    assert main(["solve", "--score", "13-12", "--target", "0.6"]) == 0
    out = capsys.readouterr().out
    assert "rate of 0.800000" in out and "at that rate = 0.600000" in out
    argv = ["converge", "--score", "13-12", "--p-atk", "0.5", "--trials", "2", "--max-n", "300"]
    assert main([*argv, "--out", str(tmp_path / "c.png")]) == 0
    assert "Exact answer: 0.750000" in capsys.readouterr().out


# --- CSV files --------------------------------------------------------------------


def _csv(path, header, *rows) -> str:
    path.write_text("\n".join([header, *rows]) + "\n")
    return str(path)


def test_a_csv_without_the_needed_columns_names_them(capsys, tmp_path):
    thin = _csv(tmp_path / "thin.csv", "match_id,date,round", "vlr-fx-1,2026-01-01,1")
    assert "rounds file is missing columns: ['atk_team', 'def_team', 'winner']" in rejected(
        capsys, "match", "vlr-fx-1", "--rounds", thin
    )
    no_map = tmp_path / "no_map.csv"
    load_rounds(ROUNDS_CSV).drop(columns="map").to_csv(no_map, index=False)
    assert "missing columns: ['map']" in rejected(capsys, "match", "vlr-fx-1", "--rounds", str(no_map))
    assert "rounds file is missing columns: ['atk_team'" in rejected(capsys, "fit", "--rounds", thin, "--buys", BUYS_CSV)
    assert "buys file is missing columns: ['armor', 'gun', 'team']" in rejected(
        capsys, "fit", "--rounds", ROUNDS_CSV, "--buys", thin
    )


def test_step_through_names_missing_columns():
    rounds = load_rounds(ROUNDS_CSV)
    match = load_match_rounds(rounds, "vlr-fx-1")
    with pytest.raises(ValueError, match=r"rounds file is missing columns: \['atk_bank'\]"):
        step_through(match.drop(columns="atk_bank"))
    with pytest.raises(ValueError, match=r"buys file is missing columns: \['gun'\]"):
        step_through(match, load_buys(BUYS_CSV).drop(columns="gun"))


def test_a_folder_given_as_a_csv_is_explained(capsys, tmp_path):
    error = rejected(capsys, "match", "vlr-fx-1", "--rounds", str(tmp_path))
    assert "Is a directory" in error or "Permission denied" in error  # Windows says the latter
    assert tmp_path.name in error


def test_match_rows_that_would_give_a_wrong_score_are_rejected():
    rounds = load_rounds(ROUNDS_CSV)
    good = load_match_rounds(rounds, "vlr-fx-1")
    # a winner that is neither team used to count as a round for team B
    typo = good.copy()
    typo.loc[4, "winner"] = "TeamZ"
    with pytest.raises(ValueError, match="round 5 was won by 'TeamZ'"):
        load_match_rounds(typo, "vlr-fx-1")
    with pytest.raises(ValueError, match="round 5 is where round 4 should be"):
        load_match_rounds(good.drop(index=3), "vlr-fx-1")
    with pytest.raises(ValueError, match="round 6 is where round 7 should be"):
        load_match_rounds(good.loc[[*range(7), *range(5, 20)]], "vlr-fx-1")


def test_fit_explains_when_there_are_too_few_rounds(capsys):
    files = ["--rounds", ROUNDS_CSV, "--buys", BUYS_CSV]
    assert "no rounds left to fit" in rejected(capsys, "fit", *files, "--tiers", "bogus")
    # one usable round: used to print a table of nan coefficients and exit 0
    assert "can't be fitted on 1 round" in rejected(capsys, "fit", *files)


def test_a_mistyped_buys_file_is_not_silently_ignored(capsys, tmp_path):
    argv = ["match", "vlr-fx-1", "--rounds", ROUNDS_CSV, "--step"]
    assert "nope.csv not found" in rejected(capsys, *argv, "--buys", str(tmp_path / "nope.csv"))
    assert main(argv) == 0  # the default Buys file stays optional
