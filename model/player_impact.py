"""Pregame box-score production as a weight on recent rotation minutes.

The upstream injury join supplies validated team, status and rotation minutes.
These multipliers are a proxy for how difficult a player's role is to replace.
They are neither independent player win probabilities nor projected minutes.
"""

from bisect import bisect_left
from collections import defaultdict
from datetime import date
from math import isfinite

import pandas as pd

from .injury_model import STATUSES, canonical_name

WINDOW = 60
PRIOR_MINUTES = 180.0
PRIOR_SCORE_36 = 13.0
BOX = ("pts", "fgm", "fga", "fta", "ftm", "oreb", "dreb", "stl", "ast", "blk", "pf", "tov")


def _game_score(log):
    """Hollinger Game Score using only stats for this appearance."""
    return (
        log.pts
        + 0.4 * log.fgm
        - 0.7 * log.fga
        - 0.4 * (log.fta - log.ftm)
        + 0.7 * log.oreb
        + 0.3 * log.dreb
        + log.stl
        + 0.7 * log.ast
        + 0.7 * log.blk
        - 0.4 * log.pf
        - log.tov
    )


class PlayerImpact:
    """Index league-wide player production once for a whole set of forecasts."""

    def __init__(self, player_logs):
        self._canonical = canonical_name
        self._statuses = STATUSES
        self._names = defaultdict(set)
        self._first = {}
        self._history = defaultdict(list)
        for record in getattr(player_logs, "attrs", {}).get("player_names", []):
            name = record.get("name") or record.get("player_name")
            if name:
                self._names[canonical_name(name)].add(str(record["player_id"]))

        # Drop large calendar metadata before frame operations copy it.
        logs = pd.DataFrame(player_logs, copy=False)
        if logs.empty or not set(BOX).issubset(logs):
            # Minute-only histories carry no evidence to change a player's weight.
            return
        valid = logs.game_id.astype(str).str.startswith("002") & (logs["min"] > 0)
        logs = logs.loc[valid].dropna(subset=BOX).reset_index(drop=True)
        if logs.empty:
            return
        if logs.duplicated(["game_id", "player_id"]).any():
            raise ValueError("Duplicate player game in box-score inputs")
        for col in ("player_name", "name"):
            if col in logs:
                for pid, name in (
                    logs[["player_id", col]]
                    .dropna()
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                ):
                    self._names[canonical_name(name)].add(str(pid))
        logs["day"] = pd.to_datetime(logs.game_date).dt.strftime("%Y-%m-%d")
        logs = logs.sort_values(["day", "game_id"])
        logs["score"] = _game_score(logs)
        # Each row stores the rate *after* its game. The lookup below uses
        # bisect_left to exclude the entire forecast day, including early games.
        sums = logs.groupby("player_id")[["score", "min"]].rolling(WINDOW, min_periods=1).sum()
        sums.index = sums.index.droplevel(0)
        logs["rate"] = (36 * sums.score + PRIOR_MINUTES * PRIOR_SCORE_36) / (
            sums["min"] + PRIOR_MINUTES
        )
        for pid, team, day, rate in logs[["player_id", "team_id", "day", "rate"]].itertuples(
            index=False, name=None
        ):
            pid = str(pid)
            self._first.setdefault((str(team), pid), day)
            self._history[pid].append((day, rate))

    def resolve(self, day, player):
        """Return a unique ID only with a recorded appearance before this day."""
        day = date.fromisoformat(str(day)[:10]).isoformat()
        pid = player.get("player_id")
        if pid is None:
            ids = self._names.get(self._canonical(player.get("player_name")), ())
            # An appearance after the cutoff must never break a name tie.
            team = str(player["team_id"])
            ids = [p for p in ids if self._first.get((team, p), day) < day]
            if len(ids) != 1:
                return None
            pid = ids[0]
        history = self._history.get(str(pid), ())
        return str(pid) if history and history[0][0] < day else None

    def weight(self, day, player):
        """Multiplier as of midnight of the game date, before any games."""
        day = date.fromisoformat(str(day)[:10]).isoformat()
        pid = self.resolve(day, player)
        if pid is None:
            return 1.0
        history = self._history[pid]
        index = bisect_left(history, (day,))
        rate = history[index - 1][1]
        if not isfinite(rate):
            raise ValueError("Invalid pregame player rate")
        # 13 per 36 maps to a neutral weight. Four additional Game Score
        # units add one unit of weight. Even low-production minutes count.
        return max(0.25, (rate - 9.0) / 4.0)

    def annotate(self, day, players):
        """Preserve unweighted minutes and add separate production-weighted units."""
        output = []
        for player in players:
            weight = self.weight(day, player)
            output.append(
                dict(
                    player,
                    impact_weight=weight,
                    impact_minutes=weight * float(player["rotation_minutes"]),
                )
            )
        return output

    def features(self, day, home, away, players):
        """Return home minus away exposures in the existing four status slots."""
        totals = {
            str(home): [0.0] * len(self._statuses),
            str(away): [0.0] * len(self._statuses),
        }
        for player in self.annotate(day, players):
            totals[str(player["team_id"])][self._statuses.index(player["status"])] += player[
                "impact_minutes"
            ]
        return [h - a for h, a in zip(totals[str(home)], totals[str(away)])]
