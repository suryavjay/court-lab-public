"""Rebuild a fixed, fictional season and three paper portfolios entirely offline.

Run with `python demo.py`. The generator never reads a prior snapshot or a
live feed. Edit the schedule or the illustrative coefficients below to explore
how a change propagates through the browser and simulated orders.
"""

import json
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from model import paper_trading, team_strength
from model.runtime import predict

DAY = date(2025, 2, 8)
AS_OF = datetime(2025, 2, 8, 22, 30, tzinfo=UTC)
# The final value is a fictional scoring offset for generating game logs.
CLUBS = {
    "ARE": ("Arbor Reach", 4),
    "BRC": ("Birch Crossing", 2),
    "COV": ("Copper Vale", -3),
    "DFL": ("Drift Falls", 5),
    "EMB": ("Ember Bay", -5),
    "FRG": ("Frost Ridge", 1),
    "GLS": ("Glassport", -4),
    "HRB": ("Harbor Point", 0),
}
# Hand-set for the example. These parameters have never been fit to league data.
COEFFICIENTS = {
    "intercept": 0.18,
    "weights": [0.002, 0.028, 0.075, 0.04, -0.09, 0.09],
    "labels": [
        "Elo",
        "Recent form",
        "Adjusted net",
        "Rest days",
        "Home back-to-back",
        "Away back-to-back",
    ],
}


def season_logs():
    """Play every matchup twice, switching home court for the second meeting."""
    rng = random.Random(4173)
    order = list(CLUBS)
    rows = []
    for round_no in range(14):
        # Stagger the last two games in each round to vary rest across the slate.
        for slot, (home, away) in enumerate(zip(order[:4], reversed(order))):
            if (slot + round_no) % 2:
                home, away = away, home
            day = DAY - timedelta(days=2 * (14 - round_no) - int(slot >= 2))
            pace = rng.randint(94, 106)
            h = pace + 12 + CLUBS[home][1] + rng.randint(-13, 13)
            a = pace + 9 + CLUBS[away][1] + rng.randint(-13, 13)
            if h == a:
                h += 1  # Resolve ties without adding a second log.
            for team, points in ((home, h), (away, a)):
                rows.append(
                    {
                        "game_id": f"002-demo-{round_no:02d}-{slot}",
                        "game_date": day,
                        "season": DAY.year,
                        "home": team == home,
                        "team_id": team,
                        "pts": points,
                        "poss": pace,
                        "fga": pace - 13,
                        "fta": 25,
                        "oreb": 10,
                        "tov": 12,
                    }
                )
        order = [order[0], order[-1], *order[1:-1]]
    return pd.DataFrame(rows)


def game(game_id, day, tip, home, away, hr, ar, features, status, home_score, away_score):
    """Use the same pregame inputs for every game, regardless of the result."""
    return {
        "id": game_id,
        "date": day,
        "start_time": f"{day}T{tip}:00+00:00",
        "home": home,
        "away": away,
        "home_rest": hr,
        "away_rest": ar,
        "x": features,
        "p": round(predict(features, COEFFICIENTS), 14),
        "status": status,
        "home_score": home_score,
        "away_score": away_score,
        "period": 3 if status == "live" else None,
        "clock": "5:32" if status == "live" else None,
    }


def slate(states):
    fixtures = [
        ("21:00", "ARE", "BRC", "live", 73, 69),
        ("23:00", "COV", "DFL", "scheduled", None, None),
        ("23:45", "EMB", "FRG", "scheduled", None, None),
        ("18:00", "GLS", "HRB", "final", 103, 111),
    ]
    games = []
    for tip, home, away, status, home_score, away_score in fixtures:
        h, a = states[home], states[away]
        hr, ar = team_strength.rest_days(h, DAY), team_strength.rest_days(a, DAY)
        x = team_strength.features(h, a, hr, ar)
        games.append(
            game(
                f"sample-{home}",
                DAY.isoformat(),
                tip,
                home,
                away,
                hr,
                ar,
                x,
                status,
                home_score,
                away_score,
            )
        )
    return games


def replay(games, teams):
    """Pair each forecast with a fictional two-cent spread, then settle finals."""
    forecasts, quotes = [], []
    prices = random.Random(3)
    for g in games:
        start = datetime.fromisoformat(g["start_time"])
        recorded = start - timedelta(minutes=90)
        observed = (recorded + timedelta(minutes=1)).isoformat()
        key = {
            "game_id": g["id"],
            "home": g["home"],
            "away": g["away"],
            "start_time": g["start_time"],
        }
        forecasts.append(
            dict(
                **key,
                model_id="example",
                model_version="demo",
                game_date=g["date"],
                recorded_at=recorded.isoformat(),
                p=g["p"],
            )
        )
        # Quote prices are generated independently of forecasts and results.
        home_cents = prices.randint(32, 68)
        book = {"status": "verified", "observed_at": observed}
        for side, cents in (("home", home_cents), ("away", 100 - home_cents)):
            book[side] = {
                "bid": (cents - 1) / 100,
                "ask": (cents + 1) / 100,
                "updated_at": observed,
                "tick": 0.01,
                "min_size": 1,
                "ask_size": 100,
            }
        quotes.append(
            dict(
                **key,
                date=g["date"],
                observed_at=observed,
                updated_at=observed,
                kind="polymarket",
                market_id=f"demo-{g['id']}",
                taker_fee_rate=0.05,
                paper_rule_version=1,
                paper_book=book,
            )
        )

    # Exercise the normal JSONL reader with temporary sample observations.
    with TemporaryDirectory() as root:
        path = Path(root, "data", "market_snapshots.jsonl")
        path.parent.mkdir()
        path.write_text("".join(json.dumps(q) + "\n" for q in quotes), encoding="utf-8")
        report = paper_trading.summarize(root, forecasts, games, {}, teams, now=AS_OF)
    return {"synthetic": True, **report}


def build():
    rows, states, excluded = team_strength.make_rows(season_logs(), DAY)
    if excluded:
        raise ValueError("Incomplete example season")
    teams = [
        {
            "id": abbr,
            "abbr": abbr,
            "name": CLUBS[abbr][0],
            "elo": s["elo"],
            "wins": s["wins"],
            "losses": s["losses"],
            "history": s["history"],
            "season_net": team_strength.season_net(s),
            "recent_net": team_strength.recent_net(s),
        }
        for abbr, s in sorted(states.items())
    ]
    history = [
        game(
            r["id"],
            r["date"],
            "20:00",
            r["home"],
            r["away"],
            r["home_rest"],
            r["away_rest"],
            r["x"],
            "final",
            r["home_score"],
            r["away_score"],
        )
        for r in rows
    ]
    games = slate(states)
    data = {
        "synthetic": True,
        "date": DAY.isoformat(),
        "as_of": AS_OF.isoformat(),
        "coefficients": COEFFICIENTS,
        "teams": teams,
        "games": games,
        "history": history,
    }
    return data, replay(history[-12:] + games, teams)


def write_demo(directory):
    directory.mkdir(exist_ok=True, parents=True)
    data, paper = build()
    for name, obj in (("data.json", data), ("paper_trading.json", paper)):
        content = json.dumps(obj, indent=2, allow_nan=False)
        (directory / name).write_text(content + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_demo(Path(__file__).parent / "web")
