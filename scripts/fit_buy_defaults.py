"""Refit how real teams buy, and what gear is worth, and write
``src/winprob/tier3/buy_defaults.py`` (run from the repo root):

    python scripts/fit_buy_defaults.py [raw_data_dir]

Needs ``rounds_combined.csv`` and ``buys_combined.csv`` (gitignored).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from winprob.data.loading import RAW_DATA_DIR, load_buys, load_rounds
from winprob.economy.buy_type import BUY_TYPES, classify_buy_type, team_round_loadout
from winprob.numerics.logistic import fit_newton
from winprob.regression.dataset import DEFAULT_TIERS, build_training_table
from winprob.tier3.economy_sim import CREDIT_CUTS, LOADOUT_KNOTS, MAX_SURVIVOR_BIN, PHASES, buy_phase, loadout_bands
from winprob.tier3.monte_carlo import _no_future_value_in_saving

MIN_ROWS = 30  # thinner cells borrow the most similar well-filled cell of the same phase
OUT = Path(__file__).resolve().parents[1] / "src" / "winprob" / "tier3" / "buy_defaults.py"


def team_rounds(rounds: pd.DataFrame, buys: pd.DataFrame) -> pd.DataFrame:
    """One row per team per regulation gun round: credits before buying,
    survivors from the round before, and what it then spent and held."""
    sides = []
    for s, o in (("atk", "def"), ("def", "atk")):
        sides.append(pd.DataFrame({
            "match_id": rounds["match_id"], "round": rounds["round"], "team": rounds[f"{s}_team"],
            "won": (rounds["winner"] == rounds[f"{s}_team"]).astype(int),
            "deaths": rounds[f"{o}_kills"],
            "spent": rounds[f"{s}_spent"], "left": rounds[f"{s}_bank"],
        }))
    t = pd.concat(sides).merge(team_round_loadout(buys), on=["match_id", "round", "team"], how="left")
    t = t.sort_values(["match_id", "team", "round"])
    g = t.groupby(["match_id", "team"])
    t["survivors"] = (5 - g["deaths"].shift(1)).clip(0, 5)
    t["score"] = g["won"].cumsum() - t["won"]
    t["opp_score"] = t["round"] - 1 - t["score"]
    follows = g["round"].shift(1) == t["round"] - 1
    t = t[follows & (t["round"] <= 24) & (t["round"] != 13)]
    return t.dropna(subset=["loadout", "spent", "left", "survivors"])


def buy_table(t: pd.DataFrame) -> np.ndarray:
    """``[phase, credit bin, survivors, (probability, spent, loadout), buy type]``."""
    total = (t["round"] - 1).to_numpy(dtype=int)
    last = _no_future_value_in_saving(t["score"].to_numpy(dtype=int), t["opp_score"].to_numpy(dtype=int), total)
    phase = buy_phase(total, last)
    credit = np.searchsorted(CREDIT_CUTS, (t["spent"] + t["left"]).to_numpy(dtype=float), side="right")
    surv = np.minimum(t["survivors"].to_numpy(dtype=int), MAX_SURVIVOR_BIN)
    kind = t["loadout"].map(classify_buy_type).map(BUY_TYPES.index).to_numpy(dtype=int)
    spent, loadout = t["spent"].to_numpy(dtype=float), t["loadout"].to_numpy(dtype=float)

    n_credit = len(CREDIT_CUTS) + 1
    out = np.zeros((len(PHASES), n_credit, MAX_SURVIVOR_BIN + 1, 3, len(BUY_TYPES)))
    for p in range(len(PHASES)):
        here = phase == p
        counts = np.zeros((n_credit, MAX_SURVIVOR_BIN + 1), dtype=int)
        np.add.at(counts, (credit[here], surv[here]), 1)
        solid = np.argwhere(counts >= MIN_ROWS)
        for s in range(MAX_SURVIVOR_BIN + 1):
            for c in range(n_credit):
                far = np.abs(solid[:, 0] - c) + 0.75 * np.abs(solid[:, 1] - s)
                near_c, near_s = solid[far.argmin()]
                q = here & (credit == near_c) & (surv == near_s)
                for k in range(len(BUY_TYPES)):
                    m = q & (kind == k)
                    if m.any():
                        out[p, c, s, :, k] = m.sum() / q.sum(), spent[m].mean(), loadout[m].mean()
    return out


def loadout_curve(rounds: pd.DataFrame, buys: pd.DataFrame) -> np.ndarray:
    """Logit per 1000 credits of gear inside each buy-type band, with the
    round-win model's half and map terms alongside."""
    t = build_training_table(rounds, buys)
    gear = team_round_loadout(buys)
    r = t.merge(rounds[["match_id", "round", "atk_team", "def_team"]], on=["match_id", "round"])
    for s in ("atk", "def"):
        r = r.merge(gear.rename(columns={"team": f"{s}_team", "loadout": s}), on=["match_id", "round", f"{s}_team"])
    bands = loadout_bands(r["atk"].to_numpy(dtype=float)) - loadout_bands(r["def"].to_numpy(dtype=float))
    maps = [(r["map"] == m).to_numpy(dtype=float) for m in sorted(r["map"].unique())[1:]]
    X = np.column_stack([np.ones(len(r)), r["half2"].to_numpy(dtype=float), *maps, bands])
    beta, _, _ = fit_newton(X, r["atk_won"].to_numpy(dtype=float))
    print("intercept", beta[0].round(4), "half2", beta[1].round(4), "maps", beta[2:-bands.shape[1]].round(3))
    return beta[-bands.shape[1]:]


def main() -> None:
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_DATA_DIR
    buys = load_buys(raw / "buys_combined.csv")
    buys = buys[buys["tier"].isin(DEFAULT_TIERS)]
    rounds = load_rounds(raw / "rounds_combined.csv")
    rounds = rounds[rounds["match_id"].isin(buys["match_id"].unique())]
    t = team_rounds(rounds, buys)
    table, curve = buy_table(t), loadout_curve(rounds, buys)

    lines = [
        '"""How real teams buy and what their gear is worth, written by',
        f"``scripts/fit_buy_defaults.py`` from {len(t):,} team-rounds (league + international,",
        'patch 12.00+). Don\'t edit by hand."""',
        "",
        "# logit per 1000 credits of loadout inside each band (0-5k, 5-10k, 10-15k, 15k+)",
        f"LOADOUT_CURVE = {[round(float(x), 4) for x in curve]}",
        "",
        "# BUY_HABITS[phase][credit bin][survivors] = (probability, mean spent, mean loadout),",
        "# each listed for Eco, Semi-eco, Semi-buy, Full buy",
        "BUY_HABITS = [",
    ]
    for p, name in enumerate(PHASES):
        lines.append(f"    [  # {name}")
        for c in range(table.shape[1]):
            lines.append("        [")
            for s in range(table.shape[2]):
                prob, spent, load = table[p, c, s]
                lines.append(f"            ({[round(float(x), 4) for x in prob]}, {[int(x) for x in spent]}, {[int(x) for x in load]}),")
            lines.append("        ],")
        lines.append("    ],")
    lines.append("]")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT, "| loadout curve", curve.round(4))


if __name__ == "__main__":
    main()
