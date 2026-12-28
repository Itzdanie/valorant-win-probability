"""Streamlit demo UI over the same functions the CLI calls
(``winprob.predict`` and ``winprob.reporting.match``) - no modeling code
lives here.

"Your team" is team A in the model and "Enemy team" is team B.

Run with ``winprob ui`` (or ``streamlit run src/winprob/ui/app.py``).
"""

from __future__ import annotations

from pathlib import Path

import base64

import streamlit as st

from winprob import predict as P
from winprob.data.integrity import require_columns
from winprob.data.loading import RAW_DATA_DIR, load_buys, load_rounds
from winprob.economy.buy_type import BUY_TYPES, classify_buy_type
from winprob.next_round import NextRound
from winprob.reporting.match import (
    load_match_rounds,
    step_through,
    truncation_message,
    win_probability_figure,
    win_probability_series,
)
from winprob.tier1.states import ROUNDS_PER_HALF, map_winner, side_for_team_a
from winprob.tier3.regression_defaults import MAP_EFFECTS, default_p_atk
from winprob.ults.roles import AGENT_SUBROLE, AGENTS, ROLES, role_of
from winprob.validation import TEAM_CREDIT_CAP, InvalidStateError, is_reset_round

TIER_LABELS = {1: "Tier 1 · Score", 2: "Tier 2 · + Buys", 3: "Tier 3 · + Credits & ults"}
TIER_HELP = {
    1: "Score and side only.",
    2: "Adds each team's buy type and loss streak.",
    3: "Adds credits, ults and survivors. Monte Carlo only.",
}
METHOD_LABELS = {"exact": "Exact", "mc": "Monte Carlo", "both": "Compare"}
PLAYOUTS = {1_000: "1k (quick)", 10_000: "10k", 100_000: "100k", 1_000_000: "1M (slow)"}
SIDE_LABELS = {"atk": "Attack", "def": "Defense"}
ROLE_NAMES = {"ctrl": "Controllers", "duel": "Duelists", "init": "Initiators", "sent": "Sentinels"}
DEFAULT_AGENTS = ["omen", "raze", "jett", "sova", "cypher"]
BUY_RULE = "Eco under 5k, Semi-eco under 10k, Semi-buy under 15k, Full buy from 15k (team total)."
TEAMS = {"a": "Your team", "b": "Enemy team"}
# Starting values of the inputs that only some models or methods show. They live here, not in each
# widget's default=, because Streamlit warns when a widget has both a default and a stored value.
INPUT_DEFAULTS = {
    "method": "exact", "n": 100_000, "seed": 0,
    "auto_p": True, "p_atk": 0.50,
    **{f"{name}_{team}": value for team in TEAMS for name, value in {
        "buy": "Full buy", "streak": 0, "bank": 19000, "t3_streak": 0, "surv": 0, "ults": 0}.items()},
    **{f"{team}_named": False for team in TEAMS},
}
# Agent icons from valorant-api.com (unofficial community API); agent art (c) Riot Games.
AGENT_ICON_DIR = Path(__file__).parent / "assets" / "agents"

# Clickable agent icons, one row per role. Click toggles a pick; right-click toggles that agent's
# ult ready (and picks it). Comes back as state "lineup" = {"picked": [...], "ready": [...]}.
AGENT_PICKER = st.components.v2.component(
    "agent_picker",
    css="""
.row { display: flex; align-items: center; gap: 6px; margin: 4px 0; }
.row span { width: 92px; font: 14px sans-serif; color: var(--st-text-color); opacity: .7; }
img { width: 44px; height: 44px; border-radius: 8px; cursor: pointer; border: 2px solid transparent;
      filter: grayscale(1); opacity: .35; }
img.on { filter: none; opacity: 1; border-color: var(--st-primary-color); }
img.ult { border-color: #E8894A; box-shadow: 0 0 0 2px #E8894A, 0 0 14px #E8894A; }
""",
    js="""
export default function ({ data, parentElement, setStateValue }) {
  const picked = (parentElement.picked ??= new Set(data.picked));
  const ready = (parentElement.ready ??= new Set(data.ready));
  const send = () => setStateValue("lineup", { picked: [...picked], ready: [...ready] });
  parentElement.querySelector(".picker")?.remove();
  const root = parentElement.appendChild(document.createElement("div"));
  root.className = "picker";
  for (const [role, agents] of data.rows) {
    const row = root.appendChild(document.createElement("div"));
    row.className = "row";
    row.appendChild(document.createElement("span")).textContent = role;
    for (const [name, label, src] of agents) {
      const img = row.appendChild(document.createElement("img"));
      Object.assign(img, { src, alt: label, title: label });
      const paint = () => {
        img.classList.toggle("on", picked.has(name));
        img.classList.toggle("ult", ready.has(name));
      };
      paint();
      img.onclick = () => {
        if (picked.delete(name)) ready.delete(name); else picked.add(name);
        paint(); send();
      };
      img.oncontextmenu = (e) => {
        e.preventDefault();
        if (!ready.delete(name)) { ready.add(name); picked.add(name); }
        paint(); send();
      };
    }
  }
}
""",
)


def _pct(p: float) -> str:
    return f"{100 * p:.2f}%"


# --- scoreboard ------------------------------------------------------------------------

def _change_score(team: str, step: int) -> None:
    st.session_state[f"score_{team}"] += step


def _situation(score_a: int, score_b: int, a_started: str) -> str:
    """One line on what the next round is, e.g. "Round 13 · you're on defense · pistol round"."""
    winner = map_winner(score_a, score_b)
    if winner is not None:
        return "The map is over: " + ("you won." if winner == 1.0 else "the enemy won.")
    played = score_a + score_b
    parts = [f"Round {played + 1}", f"you're on {SIDE_LABELS[side_for_team_a(played, a_started)].lower()}"]
    if played in (0, ROUNDS_PER_HALF):
        parts.append("pistol round")
    if played >= 2 * ROUNDS_PER_HALF:
        parts.append("overtime")
    if map_winner(score_a + 1, score_b) == 1.0:
        parts.append("your match point")
    if map_winner(score_a, score_b + 1) == 0.0:
        parts.append("enemy match point")
    return " · ".join(parts)


def scoreboard(side_matters: bool) -> tuple[int, int, str]:
    st.session_state.setdefault("score_a", 5)
    st.session_state.setdefault("score_b", 6)
    score_a, score_b = st.session_state["score_a"], st.session_state["score_b"]
    over = map_winner(score_a, score_b) is not None

    you, mid, enemy = st.columns([1, 1.2, 1], vertical_alignment="center")
    mid.markdown(f"# {score_a} : {score_b}", text_alignment="center")
    for team, col in (("a", you), ("b", enemy)):
        col.markdown(f"**{TEAMS[team]}**", text_alignment="center")
        minus, plus = col.columns([1, 2])
        minus.button("−1", key=f"minus_{team}", on_click=_change_score, args=(team, -1),
                     disabled=st.session_state[f"score_{team}"] == 0, width="stretch")
        plus.button("+1 round", key=f"plus_{team}", on_click=_change_score, args=(team, 1),
                    disabled=over, width="stretch")

    a_started = st.segmented_control("You started on", list(SIDE_LABELS), format_func=SIDE_LABELS.get,
                                     default="atk", required=True, key="a_started", disabled=not side_matters)
    st.caption(_situation(score_a, score_b, a_started))
    with st.expander("Edit score"):
        c1, c2 = st.columns(2)
        c1.number_input("Your rounds", 0, 30, key="score_a")
        c2.number_input("Enemy rounds", 0, 30, key="score_b")
    return score_a, score_b, a_started


# --- inputs ----------------------------------------------------------------------------

def _keep_hidden_inputs() -> None:
    """Streamlit forgets a widget's value once a run doesn't show it. Writing every value back at
    the start of each run keeps the hidden ones, so switching models doesn't reset them."""
    for key, default in INPUT_DEFAULTS.items():
        st.session_state[key] = st.session_state.get(key, default)
    for key in (f"{team}_agents" for team in TEAMS):  # the picker has its own starting lineup
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def _count_picker(label: str, top: int, key: str) -> int:
    return st.segmented_control(label, list(range(top + 1)), required=True, key=key)


def _credits(team: str, key: str) -> float:
    bank = st.number_input(f"{TEAMS[team]} credits", 0, TEAM_CREDIT_CAP, step=500, key=key, help=BUY_RULE)
    st.caption(f"Enough for: **{classify_buy_type(bank)}**")
    return float(bank)


@st.cache_data(show_spinner=False)
def _icon_uri(agent: str) -> str:
    return "data:image/png;base64," + base64.b64encode((AGENT_ICON_DIR / f"{agent}.png").read_bytes()).decode()


def _agent_picker(team: str) -> tuple[list[str] | None, list[str] | None, bool]:
    """Optional five-agent picker (click the icons, grouped by role), then which
    of the five have their ult ready. Returns (agents, ready, complete)."""
    if not st.checkbox(f"Name {TEAMS[team].lower()}'s five agents", key=f"{team}_named"):
        return None, None, True
    rows = [(ROLE_NAMES[r], [(a, a.title(), _icon_uri(a)) for a in AGENTS if role_of(AGENT_SUBROLE[a]) == r])
            for r in ROLES]
    key = f"{team}_agents"
    start = {"picked": DEFAULT_AGENTS, "ready": []}
    current = st.session_state.get(key, {}).get("lineup", start)  # seeds a re-mounted picker
    st.caption("Click an agent to pick it. Right-click to mark its ult ready (orange glow).")
    lineup = AGENT_PICKER(key=key, data={"rows": rows, **current},
                          default={"lineup": start}, on_lineup_change=lambda: None).lineup
    picked = [a for a in AGENTS if a in lineup["picked"]]
    if len(picked) != 5:
        st.warning(f"{TEAMS[team]}: pick exactly five agents ({len(picked)} picked).")
        return None, None, False
    return picked, [a for a in picked if a in lineup["ready"]], True


def tier2_inputs() -> dict:
    args = {}
    for team in TEAMS:
        args[f"buy_{team}"] = st.segmented_control(f"{TEAMS[team]} buy", BUY_TYPES,
                                                   required=True, key=f"buy_{team}")
    s1, s2 = st.columns(2)
    with s1:
        args["streak_a"] = _count_picker("Your loss streak", 3, "streak_a")
    with s2:
        args["streak_b"] = _count_picker("Enemy loss streak", 3, "streak_b")
    return args


def tier3_inputs(a_started: str, map_name: str | None) -> tuple[dict, bool]:
    args = dict(a_started=a_started, map_name=map_name)
    columns = dict(zip(TEAMS, st.columns(2)))
    for team, col in columns.items():
        with col:
            args[f"bank_{team}"] = _credits(team, f"bank_{team}")
            args[f"streak_{team}"] = _count_picker("Loss streak", 3, f"t3_streak_{team}")
            args[f"survivors_{team}"] = _count_picker("Survivors", 5, f"surv_{team}")
    complete = True
    for team in TEAMS:
        agents, ready, ok = _agent_picker(team)
        complete = complete and ok
        args[f"agents_{team}"], args[f"ready_agents_{team}"] = agents, ready
    for team, col in columns.items():
        args[f"ults_{team}"] = 0
        if args[f"ready_agents_{team}"] is None:
            with col:
                args[f"ults_{team}"] = _count_picker("Ults ready", 5, f"ults_{team}")
    return args, complete


# --- results ---------------------------------------------------------------------------

def _show_next_round(nr: NextRound) -> None:
    st.markdown(f"**Round swing: {100 * nr.swing:+.2f} pp** (your map chance if you win this round vs. lose it)")
    win, lose = st.columns(2)
    win.metric("If you win this round", _pct(nr.p_if_win))
    lose.metric("If you lose this round", _pct(nr.p_if_lose))
    if nr.swing_ci:
        lo, hi = nr.swing_ci
        st.caption(f"95% confidence interval for the swing: {100 * lo:+.2f} to {100 * hi:+.2f} pp")


def _show_prediction(pred: P.Prediction, n: int, seed: int) -> None:
    for est in pred.estimates:
        label = "Exact" if est.method == "exact" else f"Monte Carlo (N={n:,}, seed={seed})"
        st.subheader(label)
        st.progress(est.p_a, text=f"Your chance to win the map: **{_pct(est.p_a)}**")
        a, b = st.columns(2)
        a.metric("Your team", _pct(est.p_a))
        b.metric("Enemy team", _pct(est.p_b))
        if est.ci:
            st.caption(f"95% confidence interval for your team: {_pct(est.ci[0])} to {_pct(est.ci[1])}")
        if est.next_round is not None:
            _show_next_round(est.next_round)
    if pred.difference is not None:
        st.metric("Monte Carlo minus exact", f"{100 * pred.difference:+.3f} percentage points")
    if pred.tier == 1:
        st.info("Tier 1 uses only the score and side. It ignores the economy (for example who won the "
                "pistol), so use Tier 2 or 3 for analysis.")


def game_state_tab() -> None:
    _keep_hidden_inputs()
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        tier = st.segmented_control("Model", list(TIER_LABELS), format_func=TIER_LABELS.get,
                                    default=2, required=True, key="tier")
        st.caption(TIER_HELP[tier])
        method = "exact"
        if tier < 3:
            method = st.segmented_control("Method", list(METHOD_LABELS), format_func=METHOD_LABELS.get,
                                          required=True, key="method")
        n = seed = 0
        if tier == 3 or method != "exact":
            m1, m2 = st.columns([3, 1], vertical_alignment="bottom")
            with m1:
                n = st.segmented_control("Monte Carlo playouts", list(PLAYOUTS), format_func=PLAYOUTS.get,
                                         required=True, key="n")
            seed = m2.number_input("Seed", 0, 10_000, key="seed")
        run_slot = st.container()
        st.divider()

        score_a, score_b, a_started = scoreboard(side_matters=tier != 2)
        map_name = st.selectbox("Map", [None, *sorted(MAP_EFFECTS)], disabled=tier == 2,
                                format_func=lambda m: m.title() if m else "(pool average)", key="map")
        if tier == 2:
            st.caption("Tier 2 doesn't use the map or starting side: its round-win rates come from "
                       "the two buy types alone. Tier 1 and Tier 3 use both.")

        played = score_a + score_b
        pistol_next = played in (0, ROUNDS_PER_HALF)
        complete = True
        if tier == 1:
            if st.checkbox("Use the fitted attacker round-win rate", key="auto_p"):
                p_atk = None
                st.caption(f"= {default_p_atk(map_name):.3f} for this map (even gear)")
            else:
                p_atk = st.slider("Attacker round-win rate", 0.30, 0.70, step=0.005, key="p_atk")
            args = dict(a_started=a_started, p_atk=p_atk, map_name=map_name)
        elif tier == 2:
            if pistol_next:
                st.caption("A pistol round is next, so buy type and streak don't matter.")
            args = tier2_inputs()
        else:
            reset_next = is_reset_round(score_a, score_b)
            if reset_next:
                st.caption("Credits and ults reset this round, so the inputs below are ignored.")
            args, complete = tier3_inputs(a_started, map_name)
            if reset_next:  # the model resets credits itself but rejects ready ults
                args.update(ults_a=0, ults_b=0, ready_agents_a=None, ready_agents_b=None)

        run_now = tier < 3 and method == "exact"
        if not run_now:
            with run_slot:
                run_now = st.button("Run", type="primary", key="run", disabled=not complete, width="stretch")

    with right:
        result_key = f"result_{tier}"  # one per model, so another model's answer is never shown as this one's
        signature = (tier, int(score_a), int(score_b), method, int(n), int(seed), repr(sorted(args.items(), key=str)))
        if run_now:
            try:
                with st.spinner("Calculating..."):
                    if tier == 1:
                        pred = P.predict_tier1(score_a, score_b, method=method, n=n, seed=seed, **args)
                    elif tier == 2:
                        pred = P.predict_tier2(score_a, score_b, method=method, n=n, seed=seed, **args)
                    else:
                        pred = P.predict_tier3(score_a, score_b, n=n, seed=seed, **args)
                st.session_state[result_key] = (signature, pred, n, seed)
            except InvalidStateError as err:
                st.session_state.pop(result_key, None)
                st.error(str(err))
        saved = st.session_state.get(result_key)
        if saved is not None:
            sig, pred, n_used, seed_used = saved
            if sig != signature:
                st.warning("The inputs changed since this was run. Press Run to update.")
            _show_prediction(pred, n_used, seed_used)
        elif not run_now:
            st.info("Set up a state and press Run.")


# --- match history ---------------------------------------------------------------------

def _file_signature(path: str) -> tuple[int, int] | None:
    """Modification time and size, or None if the file isn't there."""
    try:
        stat = Path(path).stat()
    except (OSError, ValueError):  # ValueError: not a valid path at all
        return None
    return stat.st_mtime_ns, stat.st_size


# Streamlit copies a cached value on every rerun, so these cache one match's rows, never the
# whole multi-million-row file. ``signature`` is only there to be part of the cache key, so a
# CSV replaced at the same path is read again. Don't give it a leading underscore: Streamlit
# leaves such arguments out of the key.

@st.cache_data(show_spinner="Reading the rounds file...")
def _match_rounds(path: str, match_id: str, signature: tuple[int, int]):
    """(rounds, None), or (None, message) if the match can't be shown. The message is returned
    because Streamlit doesn't cache exceptions: raising would re-read the file on every click."""
    rounds = load_rounds(path)
    try:
        return load_match_rounds(rounds, match_id), None
    except ValueError as err:
        return None, str(err)


@st.cache_data(show_spinner="Reading the (large) buys file...")
def _match_buys(path: str, match_id: str, signature: tuple[int, int]):
    buys = load_buys(path)
    require_columns(buys, {"match_id"}, "buys")
    return buys[buys["match_id"] == match_id]


def match_tab() -> None:
    st.caption("Win probability after each round for a real match, from your Rounds export. "
               "This uses Tier 1 (score and side), so it shows how the scoreline moved the odds, not the economy.")
    rounds_path = st.text_input("Rounds CSV", str(RAW_DATA_DIR / "rounds_combined.csv"), key="rounds_path")
    match_id = st.text_input("Match ID (the match_id column)", key="match_id")
    use_buys = st.checkbox("Show buy types (loads the large Buys file)", key="use_buys")
    if not match_id:
        return
    rounds_signature = _file_signature(rounds_path)
    if rounds_signature is None:
        st.warning(f"{rounds_path} not found.")
        return
    try:
        match, problem = _match_rounds(rounds_path, match_id, rounds_signature)
        if problem:
            st.error(problem)
            return
        series = win_probability_series(match)
        buys = None
        if use_buys:
            buys_path = str(RAW_DATA_DIR / "buys_combined.csv")
            buys_signature = _file_signature(buys_path)
            buys = _match_buys(buys_path, match_id, buys_signature) if buys_signature is not None else None
            if buys is None:
                st.warning(f"{buys_path} not found, so buy types are left out.")
        steps = step_through(match, buys)
    except (ValueError, InvalidStateError) as err:
        st.error(str(err))
        return
    truncated = truncation_message(match)
    if truncated:
        st.warning(truncated[0].upper() + truncated[1:])
    team_a, team_b = series.attrs["team_a"], series.attrs["team_b"]
    st.pyplot(win_probability_figure(series), width=800)
    st.write(f"Team A is {team_a} (it attacked round 1); Team B is {team_b}.")
    st.subheader("Round by round")
    if len(steps) == len(series) - 1:  # series has one extra row: before round 1
        steps[f"{team_a} win % after"] = (100 * series["p_a"].iloc[1:]).round(1).to_numpy()
    st.dataframe(steps, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Valorant win probability", layout="wide")
    st.title("Valorant map win probability")
    state_tab, match_tab_ = st.tabs(["Game state", "Match history"])
    with state_tab:
        game_state_tab()
    with match_tab_:
        match_tab()


main()
