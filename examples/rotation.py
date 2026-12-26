"""See who takes on more possessions when one player misses a game.

Run from the repository root with python -m examples.rotation --out 1.
All box scores are invented. No model weights or player files are needed.
"""

import argparse
from datetime import date, timedelta

import pandas as pd

from model import possession_roles

# Role, typical minutes and fraction of possessions finished while playing.
ROTATION = [
    ("Lead guard", 36, 0.34),
    ("Scoring wing", 34, 0.26),
    ("Center", 34, 0.18),
    ("Forward", 32, 0.14),
    ("Wing", 30, 0.13),
    ("Reserve guard", 28, 0.21),
    ("Reserve big", 24, 0.13),
    ("Reserve wing", 22, 0.15),
]


def sample_history():
    """Prepare a prior season for fitting and ten games for current form."""
    games, logs, calendar = [], [], []
    for season, count in [(2024, 36), (2025, 10)]:
        for n in range(count):
            day = date(season, 1, 1) + timedelta(days=2 * n)
            game_id = f"002-example-{season}-{n}"
            if n >= 10:
                games.append(
                    {
                        "id": game_id,
                        "date": day.isoformat(),
                        "season": season,
                        "home": "A",
                        "away": "B",
                        "availability": {"players": []},
                    }
                )
            for team in ("A", "B"):
                game = {"game_id": game_id, "team_id": team, "game_date": day}
                calendar.append(game)
                for i, (_, minutes, usage) in enumerate(ROTATION):
                    # Shift a few minutes between pairs without changing the total.
                    shift = (n + i // 2) % 5 - 2
                    played = minutes + (shift if i % 2 else -shift)
                    possessions = round(100 * played / 48)
                    shots = round(0.8 * usage * possessions)
                    made = shots // 2
                    threes = made // 3
                    logs.append(
                        dict(
                            **game,
                            player_id=f"{team}{i + 1}",
                            min=played,
                            usg_pct=usage,
                            poss=possessions,
                            fga=shots,
                            fgm=made,
                            fg3a=shots // 3,
                            fg3m=threes,
                            fta=2,
                            ftm=2,
                            pts=2 * made + threes + 2,
                            oreb=1,
                            dreb=3,
                            ast=3,
                            stl=1,
                            blk=0,
                            pf=2,
                            tov=1,
                        )
                    )
    players = pd.DataFrame(logs)
    players.attrs["team_games"] = calendar
    return games, players


def compare(out=1):
    """Hold the fitted model and all game history fixed across both scenarios."""
    games, players = sample_history()
    tipoff = "2025-01-21"
    _, fitted = possession_roles.crossfit(games, players, tipoff)
    matchup = {"id": "002-next", "date": tipoff, "home": "A", "away": "B"}
    scratch = {"team_id": "A", "player_id": f"A{out}", "status": "Out"}
    scenarios = [
        dict(matchup, availability={"players": report}) for report in ([], [scratch])
    ]
    forecast = possession_roles.project(scenarios, players, fitted)
    home = forecast[(forecast.team == "A") & ~forecast.replacement]
    return home.pivot(index="player_id", columns="rid", values=["minutes", "poss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=int,
        default=1,
        choices=range(1, len(ROTATION) + 1),
        help="Number of the player to scratch (default 1, lead guard)",
    )
    out = parser.parse_args().out
    forecasts = compare(out)
    print(f"With and without the {ROTATION[out - 1][0].lower()} (synthetic game)")
    print("                       Minutes     Possessions per 100")
    print("                     In    Out       In    Out   Change")
    for i, (role, _, _) in enumerate(ROTATION, 1):
        row = forecasts.loc[f"A{i}"]
        before, after = row["poss"]
        print(
            f"{i} {role:<15} {row['minutes'][0]:5.1f}  {row['minutes'][1]:5.1f}"
            f"    {before:5.1f}  {after:5.1f}  {after - before:+6.1f}"
        )


if __name__ == "__main__":
    main()
