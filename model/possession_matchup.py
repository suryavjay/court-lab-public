"""Pregame workload and matchup estimates in points per 100 possessions.

A player's scoring rate is estimated from a projected role. Defense is inferred
from shots allowed and the opposing rotation's box statistics. These are team
proxies, not individual defender tracking or assignments.
"""

import math
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd


def _clip(value, low, high):
    return min(high, max(low, value))


def _prior(history, day, default):
    index = bisect_left(history, (day,))
    return history[index - 1][1] if index else default


def _workload(logs):
    """Estimate how sustained changes in usage relate to subsequent efficiency.

    For each past appearance, compare the previous 8 appearances with the
    preceding 32. Predict next-game points per shooting/turnover event relative
    to that player's earlier rate. This avoids using same-game realized usage
    as a predictor, which would conflate workload with a hot shooting night.
    """
    rows = logs[["day", "player_id", "pts", "events", "poss", "usg_pct"]].copy()
    rows["used"] = rows.poss * rows.usg_pct
    ids = rows.player_id
    running = rows.groupby(ids, sort=False)[["pts", "events", "used", "poss"]].cumsum()

    def lag(k):
        return running.groupby(ids, sort=False).shift(k).fillna(0)

    before = lag(9)
    recent, base = lag(1) - before, before - lag(41)
    valid = (
        (recent.poss >= 200)
        & (base.poss >= 600)
        & (rows.events > 0)
        & (base.used > 0)
        & (recent.used > 0)
    )
    if not valid.any():
        return []
    rows, recent, base = rows[valid], recent[valid], base[valid]
    usage = base.used / base.poss
    delta = recent.used / recent.poss - usage
    # Stabilize the comparison rate with 120 neutral scoring events.
    residual = rows.pts - rows.events * (base.pts + 120) / (base.events + 120)
    stats = pd.DataFrame(
        dict(
            weight=rows.events,
            x=rows.events * delta,
            xx=rows.events * delta**2,
            y=residual,
            xy=delta * residual,
        )
    )
    # Estimate one slope per prior usage band, shrunk toward the league
    # slope. Each observation is weighted by actual event count as a target.
    bands = np.searchsorted([0.18, 0.25], usage, side="right")
    groups = stats.groupby([rows.day, bands], sort=True).sum().unstack(fill_value=0)
    groups = groups.reindex(
        columns=pd.MultiIndex.from_product([stats.columns, range(3)]), fill_value=0
    )
    sums = groups.cumsum().values.reshape(-1, 5, 3)
    league = sums.sum(axis=2, keepdims=True)
    w, x, xx, y, xy = np.concatenate([sums, league], axis=2).transpose(1, 0, 2)
    cov = xy - x * y / np.maximum(w, 1)
    var = np.maximum(0, xx - x * x / np.maximum(w, 1))
    # Ridge terms are in weighted squared-usage units. Early seasons start
    # close to a zero effect rather than extrapolating from a few players.
    pooled = cov[:, 3:] / (var[:, 3:] + 30)
    slopes = (cov[:, :3] + 100 * pooled) / (var[:, :3] + 100)
    return list(zip(groups.index, slopes.tolist()))


def _defense(logs):
    """Index the last 30 opposing box scores and a rolling league reference."""
    cols = [
        "two",
        "two_att",
        "fg3m",
        "fg3a",
        "fta",
        "fga",
        "tov",
        "events",
        "oreb",
        "plays",
    ]
    games = logs.groupby(["day", "game_id", "opp_team_id"], sort=True)[cols].sum().reset_index()
    games = games[(games.plays > 0) & (games.fga > 0)]
    history = defaultdict(list)
    if games.empty:
        return [], history
    league = games.groupby("day")[cols].sum().rolling(365, min_periods=1).sum()
    teams = games.groupby("opp_team_id")[cols].rolling(30, min_periods=1).sum()
    teams.index = teams.index.droplevel(0)
    teams = teams.reindex(games.index)

    def rates(frame):
        return frame.to_numpy().reshape(-1, 5, 2)

    # 2P%, 3P%, FTA/FGA, turnovers per event and offensive rebounds per
    # possession. Regress sparse observations toward trailing league rates.
    counts = rates(league)
    reference = counts[:, :, 0] / np.maximum(counts[:, :, 1], 1)
    counts = rates(teams)
    expected = reference[league.index.get_indexer(games.day)]
    prior = np.array([900.0, 1500.0, 1500.0, 1500.0, 1500.0])
    allowed = (counts[:, :, 0] + expected * prior) / (counts[:, :, 1] + prior)
    for team, day, values in zip(games.opp_team_id, games.day, (allowed - expected).tolist()):
        history[str(team)].append((day, values))
    return list(zip(league.index, reference.tolist())), history


class PossessionMatchup:
    def __init__(self, player_logs):
        self.slopes, self.league, self.allowed = [], [], {}
        cols = [
            "game_id",
            "game_date",
            "player_id",
            "opp_team_id",
            "pts",
            "poss",
            "usg_pct",
            "fgm",
            "fga",
            "fg3m",
            "fg3a",
            "fta",
            "tov",
            "oreb",
        ]
        if player_logs.empty or not set(cols).issubset(player_logs):
            return
        logs = pd.DataFrame(player_logs, copy=False)[cols]
        logs = logs.loc[logs.game_id.astype(str).str.startswith("002") & (logs.poss > 0)]
        logs = logs.replace([np.inf, -np.inf], np.nan).dropna()
        if logs.empty:
            return
        if logs.duplicated(["game_id", "player_id"]).any():
            raise ValueError("Duplicate player game in matchup history")
        logs = logs.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
        logs["day"] = pd.to_datetime(logs.game_date).dt.strftime("%Y-%m-%d")
        logs["two"] = logs.fgm - logs.fg3m
        logs["two_att"] = logs.fga - logs.fg3a
        logs["events"] = logs.fga + 0.44 * logs.fta + logs.tov
        logs["plays"] = logs.events - logs.oreb
        self.slopes = _workload(logs)
        self.league, self.allowed = _defense(logs)

    def project(self, day, team_id, opponent_id, roles, opposing_roles):
        """Score projected shares (sum 100), with auditable additive changes."""
        day = str(day)[:10]
        slopes = _prior(self.slopes, day, (0.0, 0.0, 0.0))
        league = _prior(self.league, day, (0.54, 0.36, 0.25, 0.125, 0.11))
        two, three, foul, turnovers, rebounds = _prior(
            self.allowed.get(str(opponent_id), ()), day, (0.0,) * 5
        )

        # Defensive box rates describe the whole five-man unit. Only move
        # the opposing team's history by the *change* in projected minutes.
        # Half-shrink these imperfect proxies for unobserved shot contests.
        def shift(key):
            return (
                0.5 * math.fsum((r["minutes"] - r["avg"]) * r[key] for r in opposing_roles) / 48
            )

        block, steal, board = shift("blk_rate"), shift("stl_rate"), shift("dreb_rate")
        two -= block / 0.55  # approximately 55 two-point attempts per 100 trips
        turnovers += steal / (1 + league[4])
        rebounds -= board
        # Extra attempts created by offensive boards belong to the team.
        # Regress projected rebounding toward the historical league rate.
        orb = math.fsum(r["minutes"] * r["oreb_rate"] for r in roles if r["poss"] > 0) / 48
        extra = _clip((orb + league[4]) / 2, 0.0, 0.25)
        adjusted_extra = _clip(extra + rebounds, 0.0, 0.25)
        players = []
        for role in roles:
            share = float(role["poss"])
            if share <= 0:
                continue
            usage = float(role["usage"])
            delta = _clip(role["projected_usage"] - usage, -0.15, 0.15)
            slope = slopes[int(usage >= 0.18) + int(usage >= 0.25)]
            ts, tov = role["ts"], role["tov_rate"]
            perimeter, ft = role["three_rate"], role["ft_rate"]
            # Match each player to the defense through his mix of twos,
            # threes and free throws. TS includes free throws already.
            efg_change = (1 - perimeter) * two + 1.5 * perimeter * three
            ft_change = foul * _clip(ft / max(0.05, league[2]), 0.0, 2.0)
            shooting = (2 * ts * (1 + 0.44 * ft) + 2 * efg_change + 0.78 * ft_change) / (
                1 + 0.44 * max(0.0, ft + ft_change)
            )
            loss_rate = _clip(
                tov + turnovers * _clip(tov / max(0.05, league[3]), 0.5, 1.5), 0.0, 0.6
            )
            rate = 2 * ts * (1 - tov)
            base = share * rate * (1 + extra)
            load = share * delta * slope * (1 + extra)
            points = share * (shooting * (1 - loss_rate) + delta * slope) * (1 + adjusted_extra)
            players.append(
                dict(
                    player_id=str(role["player_id"]),
                    name=role.get("name"),
                    poss=share,
                    usage_delta=delta,
                    workload_slope=slope,
                    base_points_per_100=base,
                    workload_adjustment=load,
                    matchup_adjustment=points - base - load,
                    points_per_100=points,
                )
            )
        totals = {
            key: math.fsum(p[key] for p in players)
            for key in (
                "base_points_per_100",
                "workload_adjustment",
                "matchup_adjustment",
                "points_per_100",
            )
        }
        return dict(
            team_id=str(team_id),
            opponent_id=str(opponent_id),
            players=players,
            **totals,
        )
