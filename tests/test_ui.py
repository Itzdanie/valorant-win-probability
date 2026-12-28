"""The Streamlit UI, driven headlessly with Streamlit's own AppTest. The UI is
a thin layer over winprob.predict, so these check wiring and error display,
not the modeling (covered by the other test files)."""

import os
import functools
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from winprob.cli import main  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "src" / "winprob" / "ui" / "app.py"


def fresh() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.run()
    assert not at.exception
    return at


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def test_default_view_is_tier_2_exact_and_shows_both_teams():
    at = fresh()
    shown = metrics(at)
    assert shown["Your team"] == "41.26%" and shown["Enemy team"] == "58.74%"  # 5-6
    assert any(s.value == "Exact" for s in at.subheader)


def test_tier_1_shows_the_score_only_answer_and_the_economy_caveat():
    at = fresh()
    at.segmented_control(key="tier").set_value(1).run()
    assert metrics(at)["Your team"] == "37.75%"
    assert any("ignores the economy" in i.value for i in at.info)


def test_impossible_state_shows_an_explanatory_error_not_a_crash():
    at = fresh()
    at.number_input(key="score_a").set_value(14).run()
    at.number_input(key="score_b").set_value(5).run()
    assert not at.exception
    assert any("past the win condition" in e.value for e in at.error)


def test_a_decided_map_is_exact_one_and_zero():
    at = fresh()
    at.segmented_control(key="tier").set_value(1).run()
    at.number_input(key="score_a").set_value(13).run()
    at.number_input(key="score_b").set_value(4).run()
    shown = metrics(at)
    assert shown["Your team"] == "100.00%" and shown["Enemy team"] == "0.00%"


def test_compare_mode_waits_for_run_then_shows_exact_mc_and_the_difference():
    at = fresh()
    at.segmented_control(key="tier").set_value(1).run()
    at.segmented_control(key="method").set_value("both").run()
    at.segmented_control(key="n").set_value(1000).run()
    assert "Monte Carlo minus exact" not in metrics(at)  # nothing until Run is pressed
    at.button(key="run").click().run()
    assert not at.exception
    shown = metrics(at)
    assert "Monte Carlo minus exact" in shown
    assert any("95% confidence interval" in c.value for c in at.caption)


def test_tier_3_runs_monte_carlo_on_the_button_and_labels_it():
    at = fresh()
    at.segmented_control(key="tier").set_value(3).run()
    at.segmented_control(key="n").set_value(1000).run()
    at.button(key="run").click().run()
    assert not at.exception
    assert any(s.value.startswith("Monte Carlo (N=1,000") for s in at.subheader)
    assert metrics(at)["Your team"].endswith("%")


def test_tier_3_agent_picker_and_ready_ults_reach_the_model():
    at = fresh()
    at.segmented_control(key="tier").set_value(3).run()
    at.segmented_control(key="n").set_value(1000).run()
    at.checkbox(key="a_named").set_value(True).run()
    at.number_input(key="score_a").set_value(5).run()
    at.number_input(key="score_b").set_value(5).run()
    at.session_state["a_agents"] = {"lineup": {"picked": ["omen", "raze", "jett", "sova", "cypher"],
                                               "ready": ["omen", "raze"]}}  # right-clicked
    at.run()
    at.button(key="run").click().run()
    assert not at.exception and not at.error


def tier_3_at(score_a: int, score_b: int) -> AppTest:
    at = fresh()
    at.segmented_control(key="tier").set_value(3).run()
    at.segmented_control(key="n").set_value(1000).run()
    at.number_input(key="score_a").set_value(score_a).run()
    at.number_input(key="score_b").set_value(score_b).run()
    return at


def set_ults(at: AppTest, how: str, ready: int) -> None:
    """Set each team's ready ults, by count or by right-clicking named agents."""
    for team in ("a", "b"):
        if how == "count":
            at.segmented_control(key=f"ults_{team}").set_value(ready).run()
        else:
            at.checkbox(key=f"{team}_named").set_value(True).run()
            agents = ["omen", "raze", "jett", "sova", "cypher"]
            at.session_state[f"{team}_agents"] = {"lineup": {"picked": agents, "ready": agents[:ready]}}
            at.run()


def run_tier_3(at: AppTest) -> str:
    at.button(key="run").click().run()
    assert not at.exception
    assert [e.value for e in at.error] == []
    return metrics(at)["Your team"]


@pytest.mark.parametrize("how", ["count", "agents"])
def test_tier_3_ready_ults_are_ignored_after_plus_one_round_reaches_round_13(how):
    at = tier_3_at(5, 6)
    set_ults(at, how, ready=2)
    at.button(key="plus_a").click().run()  # 6-6
    assert any("inputs below are ignored" in c.value for c in at.caption)
    none_ready = tier_3_at(6, 6)
    set_ults(none_ready, how, ready=0)
    assert run_tier_3(at) == run_tier_3(none_ready)


@pytest.mark.parametrize("how", ["count", "agents"])
@pytest.mark.parametrize("score", [(0, 0), (12, 12), (13, 12)])
def test_tier_3_ready_ults_are_ignored_at_round_1_and_in_overtime(score, how):
    at = tier_3_at(*score)
    set_ults(at, how, ready=2)
    assert any("inputs below are ignored" in c.value for c in at.caption)
    none_ready = tier_3_at(*score)
    set_ults(none_ready, how, ready=0)
    assert run_tier_3(at) == run_tier_3(none_ready)


def test_tier_3_ready_ults_count_again_when_the_score_leaves_a_reset_round():
    at = tier_3_at(6, 6)
    at.segmented_control(key="ults_a").set_value(5).run()
    at.button(key="minus_a").click().run()  # back to 5-6
    assert not any("inputs below are ignored" in c.value for c in at.caption)
    assert run_tier_3(at) != run_tier_3(tier_3_at(5, 6))


def test_a_stale_result_is_flagged_when_inputs_change():
    at = fresh()
    at.segmented_control(key="tier").set_value(3).run()
    at.segmented_control(key="n").set_value(1000).run()
    at.button(key="run").click().run()
    at.number_input(key="score_a").set_value(6).run()
    assert any("inputs changed" in w.value for w in at.warning)


def test_scoreboard_plus_and_minus_buttons_change_the_score():
    at = fresh()
    at.button(key="plus_a").click().run()
    at.button(key="plus_b").click().run()
    at.button(key="minus_b").click().run()  # take back an accidental click
    assert (at.session_state["score_a"], at.session_state["score_b"]) == (6, 6)
    at.number_input(key="score_a").set_value(0).run()
    assert at.button(key="minus_a").disabled  # can't go below zero
    at.number_input(key="score_a").set_value(13).run()
    assert at.button(key="plus_a").disabled and not at.button(key="minus_a").disabled


def test_situation_line_names_the_round_side_and_pistol_and_overtime():
    at = fresh()
    assert any("Round 12 · you're on attack" in c.value for c in at.caption)
    at.button(key="plus_a").click().run()  # 6-6: round 13, sides swap
    assert any("Round 13 · you're on defense · pistol round" in c.value for c in at.caption)
    at.number_input(key="score_a").set_value(12).run()
    at.number_input(key="score_b").set_value(12).run()
    assert any("Round 25 · you're on attack · overtime" in c.value for c in at.caption)
    at.number_input(key="score_a").set_value(13).run()
    assert any("your match point" in c.value for c in at.caption)
    at.number_input(key="score_a").set_value(14).run()
    assert any("you won" in c.value for c in at.caption)
    assert at.button(key="plus_a").disabled


def test_map_and_side_are_greyed_out_in_tier_2_only():
    at = fresh()  # Tier 2 has no map or side in its model
    assert at.selectbox(key="map").disabled and at.segmented_control(key="a_started").disabled
    assert any("doesn't use the map" in c.value for c in at.caption)
    for tier in (1, 3):
        at.segmented_control(key="tier").set_value(tier).run()
        assert not at.selectbox(key="map").disabled
        assert not at.segmented_control(key="a_started").disabled


def test_tier_3_run_is_disabled_until_five_agents_are_picked():
    at = fresh()
    at.segmented_control(key="tier").set_value(3).run()
    at.checkbox(key="a_named").set_value(True).run()
    at.session_state["a_agents"] = {"lineup": {"picked": ["omen", "raze", "sova", "cypher"], "ready": []}}
    at.run()
    assert at.button(key="run").disabled
    assert any("pick exactly five" in w.value for w in at.warning)


# --- switching tiers -------------------------------------------------------------------

@pytest.fixture
def widget_warnings(monkeypatch) -> list[str]:
    """Streamlit logs (once per process, not on the page) when a widget has both a
    default and a session-state value. Collect those messages for this test."""
    from streamlit.elements.lib import policies

    seen: list[str] = []
    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    monkeypatch.setattr(policies._LOGGER, "warning", lambda msg, *args: seen.append(msg % args))
    return seen


def switch(at: AppTest, *tiers: int) -> None:
    """Click through the given tiers; every stop must render without an error."""
    for tier in tiers:
        at.segmented_control(key="tier").set_value(tier).run()
        assert not at.exception and not at.error


def set_inputs(at: AppTest, kind: str, values: dict) -> None:
    for key, value in values.items():
        getattr(at, kind)(key=key).set_value(value).run()


def shown_inputs(at: AppTest, kind: str, keys) -> dict:
    """What the rendered widgets show (not just what session state holds)."""
    return {key: getattr(at, kind)(key=key).value for key in keys}


@pytest.mark.parametrize("detour", [(2,), (1,), (2, 1, 2)])
def test_tier_3_inputs_survive_a_visit_to_another_tier(detour, widget_warnings):
    at = fresh()
    switch(at, 3)
    numbers = {"bank_a": 7500, "bank_b": 12000, "seed": 42}
    picks = {"surv_a": 2, "surv_b": 4, "t3_streak_a": 1, "t3_streak_b": 3,
             "ults_a": 2, "ults_b": 5, "n": 1000}
    set_inputs(at, "number_input", numbers)
    set_inputs(at, "segmented_control", picks)
    switch(at, *detour, 3)
    assert shown_inputs(at, "number_input", numbers) == numbers
    assert shown_inputs(at, "segmented_control", picks) == picks
    set_inputs(at, "number_input", {"bank_a": 9000})  # a second edit isn't undone either
    switch(at, *detour, 3)
    assert at.number_input(key="bank_a").value == 9000
    assert widget_warnings == []


def test_tier_3_agent_picker_survives_a_visit_to_another_tier(widget_warnings):
    at = fresh()
    switch(at, 3)
    set_inputs(at, "segmented_control", {"n": 1000, "ults_b": 3})
    at.checkbox(key="a_named").set_value(True).run()
    lineup = {"picked": ["viper", "raze", "jett", "sova", "cypher"], "ready": ["viper"]}
    at.session_state["a_agents"] = {"lineup": lineup}
    at.run()
    switch(at, 2, 1, 3)
    assert at.checkbox(key="a_named").value is True
    assert at.checkbox(key="b_named").value is False
    assert at.session_state["a_agents"]["lineup"] == lineup
    assert at.segmented_control(key="ults_b").value == 3
    at.button(key="run").click().run()
    assert not at.exception and not at.error
    assert widget_warnings == []


def test_tier_2_inputs_survive_a_visit_to_another_tier(widget_warnings):
    at = fresh()
    picks = {"buy_a": "Eco", "buy_b": "Semi-buy", "streak_a": 2, "streak_b": 1}
    set_inputs(at, "segmented_control", picks)
    before = metrics(at)
    for detour in (1, 3):
        switch(at, detour, 2)
        assert shown_inputs(at, "segmented_control", picks) == picks
        assert metrics(at) == before
    assert widget_warnings == []


def test_tier_1_inputs_and_method_survive_a_visit_to_another_tier(widget_warnings):
    at = fresh()
    switch(at, 1)
    at.checkbox(key="auto_p").set_value(False).run()
    at.slider(key="p_atk").set_value(0.6).run()
    before = metrics(at)
    for detour in (2, 3):
        switch(at, detour, 1)
        assert at.checkbox(key="auto_p").value is False
        assert at.slider(key="p_atk").value == 0.6
        assert metrics(at) == before
    picks = {"method": "both", "n": 1000}
    set_inputs(at, "segmented_control", picks)
    at.number_input(key="seed").set_value(7).run()
    for detour in (2, 3):
        switch(at, detour, 1)
        assert shown_inputs(at, "segmented_control", picks) == picks
        assert at.number_input(key="seed").value == 7
    assert widget_warnings == []


def test_switching_through_every_tier_raises_no_warnings(widget_warnings):
    at = fresh()
    for tier in (3, 2, 1, 3, 1, 2):
        switch(at, tier)
        assert not at.warning
    assert widget_warnings == []


def test_switching_tier_never_shows_the_other_tiers_result():
    at = fresh()
    exact = metrics(at)  # Tier 2 exact runs by itself
    assert exact
    switch(at, 3)
    assert metrics(at) == {} and len(at.subheader) == 0
    assert any("press Run" in i.value for i in at.info)
    assert not at.warning  # nothing was run in Tier 3, so nothing is stale

    at.segmented_control(key="n").set_value(1000).run()
    at.button(key="run").click().run()
    tier_3 = metrics(at)
    assert tier_3 and any(s.value.startswith("Monte Carlo") for s in at.subheader)

    switch(at, 2)
    assert metrics(at) == exact and [s.value for s in at.subheader] == ["Exact"]

    switch(at, 3)  # Tier 3's own answer is still current
    assert metrics(at) == tier_3 and not at.warning


def test_a_tiers_result_is_flagged_if_the_score_changed_while_it_was_hidden():
    at = fresh()
    at.segmented_control(key="tier").set_value(3).run()
    at.segmented_control(key="n").set_value(1000).run()
    at.button(key="run").click().run()
    tier_3 = metrics(at)
    at.segmented_control(key="tier").set_value(2).run()
    at.number_input(key="score_a").set_value(6).run()
    assert not at.warning
    at.segmented_control(key="tier").set_value(3).run()
    assert metrics(at) == tier_3
    assert any("inputs changed" in w.value for w in at.warning)


def _write_match(path: Path, winners=("Alpha", "Beta", "Alpha", "Alpha")) -> None:
    rows = []
    for i, w in enumerate(winners, start=1):
        rows.append(
            {"match_id": "m1", "date": "2026-01-01", "map": "bind", "round": i,
             "atk_team": "Alpha", "def_team": "Beta", "winner": w, "recorded": 1,
             "atk_spent": 3000.0, "def_spent": 1000.0, "atk_bank": 500.0, "def_bank": 200.0}
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_match_tab_graphs_a_match_and_explains_a_missing_file_or_id(tmp_path):
    csv = tmp_path / "rounds.csv"
    _write_match(csv)
    at = fresh()
    at.text_input(key="rounds_path").set_value(str(csv)).run()
    at.text_input(key="match_id").set_value("m1").run()
    assert not at.exception and not at.error
    assert not at.warning  # every round has a winner
    assert len(at.dataframe) == 1  # the round-by-round table
    # one win % per round, taken after that round (Alpha wins, loses, wins, wins)
    assert list(at.dataframe[0].value["Alpha win % after"]) == [57.6, 49.0, 56.9, 65.0]
    at.text_input(key="match_id").set_value("nope").run()
    assert any("isn't in the rounds file" in e.value for e in at.error)
    at.text_input(key="rounds_path").set_value(str(tmp_path / "missing.csv")).run()
    assert any("not found" in w.value for w in at.warning)


def test_match_tab_warns_when_a_missing_winner_cuts_the_match_short(tmp_path):
    csv = tmp_path / "rounds.csv"
    _write_match(csv, ["Alpha", "Beta", None, "Alpha", "Alpha"])
    at = fresh()
    at.text_input(key="rounds_path").set_value(str(csv)).run()
    at.text_input(key="match_id").set_value("m1").run()
    assert not at.exception and not at.error
    assert len(at.dataframe[0].value) == 2  # the rounds before the gap are still shown
    [warning] = at.warning
    assert "Round 3 has no recorded winner" in warning.value
    assert "2 rounds shown, 3 dropped" in warning.value
    at.button(key="plus_a").click().run()  # still there when the match comes from the cache
    assert [w.value for w in at.warning] == [warning.value]


def _write_buys(path: Path, gun: str) -> None:
    rows = [{"match_id": "m1", "date": "2026-01-01", "round": 2, "player": f"p{i}", "team": "Alpha",
             "gun": gun, "armor": "", "spent": 0.0, "bank": 0.0} for i in range(5)]
    pd.DataFrame(rows).to_csv(path, index=False)


def _open_match(rounds_csv: Path) -> AppTest:
    at = fresh()
    at.text_input(key="rounds_path").set_value(str(rounds_csv)).run()
    at.text_input(key="match_id").set_value("m1").run()
    assert not at.exception and not at.error
    return at


def test_match_tab_reloads_a_rounds_csv_replaced_at_the_same_path(tmp_path):
    csv = tmp_path / "rounds.csv"
    _write_match(csv, ["Alpha", "Beta", "Alpha", "Alpha"])
    at = _open_match(csv)
    assert list(at.dataframe[0].value["winner"]) == ["Alpha", "Beta", "Alpha", "Alpha"]

    # same size as before, so only the modification time gives the change away
    before = csv.stat()
    _write_match(csv, ["Beta", "Alpha", "Alpha", "Alpha"])
    os.utime(csv, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert csv.stat().st_size == before.st_size

    at.run()
    assert not at.exception and not at.error
    assert list(at.dataframe[0].value["winner"]) == ["Beta", "Alpha", "Alpha", "Alpha"]
    new_session = _open_match(csv)
    assert list(new_session.dataframe[0].value["winner"]) == ["Beta", "Alpha", "Alpha", "Alpha"]


def test_match_tab_reloads_a_buys_csv_replaced_at_the_same_path(tmp_path, monkeypatch):
    # app.py re-imports this name on every script run, so patching it at the source is enough
    monkeypatch.setattr("winprob.data.loading.RAW_DATA_DIR", tmp_path)
    rounds_csv, buys_csv = tmp_path / "rounds_combined.csv", tmp_path / "buys_combined.csv"
    _write_match(rounds_csv)
    _write_buys(buys_csv, "classic")
    at = _open_match(rounds_csv)
    at.checkbox(key="use_buys").check().run()
    assert not at.exception and not at.error and not at.warning
    assert at.dataframe[0].value["buy_a"][1] == "Eco"

    # different size but the same modification time, as when a copy keeps timestamps
    before = buys_csv.stat()
    _write_buys(buys_csv, "vandal")
    os.utime(buys_csv, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert buys_csv.stat().st_size != before.st_size

    at.run()
    assert not at.exception and not at.error
    assert at.dataframe[0].value["buy_a"][1] == "Semi-buy"


def test_match_tab_warns_about_missing_csvs_and_picks_them_up_once_they_appear(tmp_path, monkeypatch):
    monkeypatch.setattr("winprob.data.loading.RAW_DATA_DIR", tmp_path)
    rounds_csv, buys_csv = tmp_path / "rounds_combined.csv", tmp_path / "buys_combined.csv"
    at = _open_match(rounds_csv)
    assert [w.value for w in at.warning] == [f"{rounds_csv} not found."]
    assert not at.dataframe

    _write_match(rounds_csv)
    at.checkbox(key="use_buys").check().run()
    assert not at.exception and not at.error
    assert [w.value for w in at.warning] == [f"{buys_csv} not found, so buy types are left out."]
    assert at.dataframe[0].value["buy_a"][1] == "-"

    _write_buys(buys_csv, "vandal")
    at.run()
    assert not at.exception and not at.error and not at.warning
    assert at.dataframe[0].value["buy_a"][1] == "Semi-buy"


def _write_raw_data(folder: Path, monkeypatch) -> dict[str, int]:
    """Rounds and Buys files holding matches m1 to m7, used as the app's data
    folder. Returns a live count of how often each file is read."""
    from winprob.data import loading

    _write_match(folder / "rounds_combined.csv")
    m1 = pd.read_csv(folder / "rounds_combined.csv")
    ids = [f"m{i}" for i in range(7, 0, -1)]
    pd.concat([m1.assign(match_id=i) for i in ids]).to_csv(folder / "rounds_combined.csv", index=False)
    pd.DataFrame(
        [
            # Alpha is on rifles in m1 only, so another match's buys would show up as a wrong buy type
            {"match_id": i, "date": "2026-01-01", "round": rnd, "team": team, "player": f"{team}{n}",
             "gun": "vandal" if (i, team) == ("m1", "Alpha") else "classic",
             "armor": "heavy" if (i, team) == ("m1", "Alpha") else None}
            for i in ids for rnd in range(1, 5) for team in ("Alpha", "Beta") for n in range(5)
        ]
    ).to_csv(folder / "buys_combined.csv", index=False)

    reads = {"load_rounds": 0, "load_buys": 0}

    def counted(name):
        load = getattr(loading, name)

        def wrapper(path):
            reads[name] += 1
            return load(path)

        return wrapper

    for name in reads:
        monkeypatch.setattr(loading, name, counted(name))
    monkeypatch.setattr(loading, "RAW_DATA_DIR", folder)
    return reads


@pytest.fixture
def cached_frames(monkeypatch):
    """Every DataFrame the app hands to st.cache_data to keep."""
    import streamlit as st

    frames = []
    cache_data = st.cache_data

    def recording_cache_data(**options):
        def decorate(func):
            @functools.wraps(func)
            def recorded(*args, **kwargs):
                out = func(*args, **kwargs)
                frames.extend(v for v in (out if isinstance(out, tuple) else (out,)) if isinstance(v, pd.DataFrame))
                return out

            return cache_data(**options)(recorded)

        return decorate

    monkeypatch.setattr(st, "cache_data", recording_cache_data)
    return frames


def test_match_tab_caches_only_the_open_matchs_rounds_and_buys(tmp_path, monkeypatch, cached_frames):
    reads = _write_raw_data(tmp_path, monkeypatch)
    at = fresh()
    at.text_input(key="match_id").set_value("m1").run()
    at.checkbox(key="use_buys").set_value(True).run()
    assert not at.exception and not at.error and not at.warning
    assert [(set(f["match_id"]), len(f)) for f in cached_frames] == [({"m1"}, 4), ({"m1"}, 40)]
    steps = at.dataframe[0].value
    assert list(steps["buy_a"]) == ["Full buy"] * 4 and list(steps["buy_b"]) == ["Eco"] * 4

    at.button(key="plus_a").click().run()  # a click elsewhere doesn't read the files again
    assert reads == {"load_rounds": 1, "load_buys": 1}

    at.text_input(key="match_id").set_value("m2").run()  # another match gets its own rows
    assert list(at.dataframe[0].value["buy_a"]) == ["Eco"] * 4
    assert [set(f["match_id"]) for f in cached_frames[2:]] == [{"m2"}, {"m2"}]


def test_unknown_match_id_lists_the_first_ids_without_caching_or_rereading_the_file(
    tmp_path, monkeypatch, cached_frames
):
    reads = _write_raw_data(tmp_path, monkeypatch)
    at = fresh()
    at.text_input(key="match_id").set_value("nope").run()
    at.button(key="plus_a").click().run()
    assert [e.value for e in at.error] == [
        "match_id 'nope' isn't in the rounds file (first few: ['m1', 'm2', 'm3', 'm4', 'm5'])"
    ]
    assert cached_frames == []
    assert reads == {"load_rounds": 1, "load_buys": 0}


def test_missing_buys_file_warns_and_still_shows_the_match(tmp_path, monkeypatch):
    _write_raw_data(tmp_path, monkeypatch)
    (tmp_path / "buys_combined.csv").unlink()
    at = fresh()
    at.text_input(key="match_id").set_value("m1").run()
    at.checkbox(key="use_buys").set_value(True).run()
    assert not at.exception and not at.error
    assert [w.value for w in at.warning] == [
        f"{tmp_path / 'buys_combined.csv'} not found, so buy types are left out."
    ]
    assert list(at.dataframe[0].value["buy_a"]) == ["-"] * 4


def test_a_buys_file_without_match_ids_is_explained(tmp_path, monkeypatch):
    _write_raw_data(tmp_path, monkeypatch)
    buys_csv = tmp_path / "buys_combined.csv"
    pd.read_csv(buys_csv).drop(columns="match_id").to_csv(buys_csv, index=False)
    at = fresh()
    at.text_input(key="match_id").set_value("m1").run()
    at.checkbox(key="use_buys").set_value(True).run()
    assert not at.exception
    assert [e.value for e in at.error] == ["the buys file is missing columns: ['match_id']"]


def test_ui_command_launches_streamlit_on_the_app_file(monkeypatch):
    import subprocess

    seen = {}
    monkeypatch.setattr(subprocess, "call", lambda cmd: seen.setdefault("cmd", cmd) and 0)
    assert main(["ui", "--port", "8765"]) == 0
    cmd = seen["cmd"]
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("app.py")
    assert cmd[-2:] == ["--server.port", "8765"]


@pytest.mark.parametrize(
    "argv, address",
    [
        (["ui"], "localhost"),  # not reachable from other devices unless asked for
        (["ui", "--host", "0.0.0.0"], "0.0.0.0"),
    ],
)
def test_ui_command_binds_to_localhost_unless_given_a_host(monkeypatch, argv, address):
    import subprocess

    seen = {}
    monkeypatch.setattr(subprocess, "call", lambda cmd: seen.setdefault("cmd", cmd) and 0)
    assert main(argv) == 0
    cmd = seen["cmd"]
    assert cmd.count("--server.address") == 1
    assert cmd[cmd.index("--server.address") + 1] == address
