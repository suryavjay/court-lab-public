"""Pregame regulation minutes and offensive possession shares.

The candidate rotation comes from ten prior team games. Box-score rates use
the player's preceding 60 NBA appearances, including time on prior teams.
Only training labels touch the game being forecast. Seasonal fits never
include their target season. The production estimator is numeric JSON.
"""

from bisect import bisect_left
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import injury_model as im
from .player_impact import PlayerImpact

FEATURES = (
    "avg exp avg3 last count mean_active active3 max_m n3 n7 out_m prob ques doubt".split()
)
RATES = "usage efg ts three_rate ft_rate tov_rate ast_rate oreb_rate dreb_rate stl_rate blk_rate".split()
KEYS = "rid sign year team player_id name status replacement label weight".split()
OUTPUTS = "flat fixed minutes returning high_usage prior_poss poss projected_usage".split()
# Fixed weak priors. Box-score rates are fractions, not percentages.
NEUTRAL = (0.2, 0.54, 0.58, 0.4, 0.25, 0.13, 0.05, 0.02, 0.07, 0.015, 0.01)
RECENCY = np.exp2(-np.arange(10)[::-1] / 2.0)
RECENCY /= RECENCY.sum()
CHANCE = {
    "clear": 1.0,
    "Probable": 0.93,
    "Questionable": 0.5,
    "Doubtful": 0.1,
    "Out": 0.0,
}


def _season(day):
    stamp = date.fromisoformat(day)
    return stamp.year + int(stamp.month >= 7)


def _profiles(players):
    """Index postgame rates. Lookups always stop before the forecast day."""
    logs = pd.DataFrame(players, copy=False)
    mask = logs.game_id.astype(str).str.startswith("002") & (logs["min"] > 0)
    p = logs.loc[mask].copy().sort_values(["game_date", "game_id"]).reset_index(drop=True)
    p["usage"] = p["min"] * (p.usg_pct.fillna(0.2) if "usg_pct" in p else 0.2)
    fields = "min usage fga fgm fg3a fg3m fta pts tov poss ast oreb dreb stl blk".split()
    totals = (
        p.groupby("player_id")[[f for f in fields if f in p]].rolling(60, min_periods=1).sum()
    )
    totals.index = totals.index.droplevel(0)
    totals = totals.reindex(p.index, columns=fields)
    # 180 minutes at 20% usage, roughly 60 shot attempts or 375 possessions.
    fga, fta, tov, poss = totals.fga, totals.fta, totals.tov, totals.poss
    attempts = fga + 0.44 * fta
    ratios = [
        (totals.usage, totals["min"], 180),
        (totals.fgm + 0.5 * totals.fg3m, fga, 60),
        (totals.pts * 0.5, attempts, 70),
        (totals.fg3a, fga, 60),
        (fta, fga, 60),
        (tov, attempts + tov, 80),
    ]
    ratios.extend((totals[key], poss, 375) for key in ("ast", "oreb", "dreb", "stl", "blk"))
    rates = np.column_stack(
        [
            ((num + mean * prior) / (den + prior)).fillna(mean)
            for (num, den, prior), mean in zip(ratios, NEUTRAL)
        ]
    )
    dates = defaultdict(list)
    for k, (pid, day) in enumerate(zip(p.player_id, p.game_date)):
        dates[str(pid)].append((str(day)[:10], k))
    return dates, rates


def _build(rows, players, cutoff=None):
    """Build pregame features independently of actual minutes and team outcomes."""
    if not isinstance(players, pd.DataFrame):
        raise TypeError("Player game logs with a team calendar are required")
    # RotationHistory iterates dictionaries. Avoid copying 60+ unnecessary
    # columns and the attached calendar once per DataFrame operation.
    minutes = pd.DataFrame(players, copy=False)[
        ["game_id", "team_id", "player_id", "game_date", "min"]
    ]
    minutes.attrs["team_games"] = players.attrs.get("team_games")
    hist = im.RotationHistory(minutes)
    impact = PlayerImpact(players)
    names = {str(p["player_id"]): p["name"] for p in players.attrs.get("player_names", [])}
    dates, rates = _profiles(players)
    table = []
    for rid, row in enumerate(rows):
        day = row["date"]
        year = _season(day)
        if year != row.get("season", year):
            raise ValueError("Season does not match game date")
        training = cutoff is not None and day < cutoff and row.get("sample", "fit") == "fit"
        for side, sign in [("home", 1), ("away", -1)]:
            team = str(row[side])
            prev, err = hist.previous_ten(team, day)
            if err:
                raise ValueError(f"Incomplete rotation for {team}: {err}")
            played = defaultdict(lambda: np.zeros(10))
            for j, key in enumerate(prev):
                game = hist.games[team][key]
                scale = 240.0 / sum(game.values())
                for pid, m in game.items():
                    if m > 0:
                        played[pid][j] = m * scale
            statuses = {}
            for pl in row["availability"]["players"]:
                if str(pl["team_id"]) != team or pl["status"] in (
                    "Available",
                    "Not Injured",
                ):
                    continue
                if pl["status"] not in CHANCE:
                    raise ValueError("Unknown pregame report status")
                pid = str(pl["player_id"]) if pl.get("player_id") else impact.resolve(day, pl)
                if pid not in played and pl.get("rotation_minutes", 0) > 0:
                    raise ValueError("Unable to match active role to reported player")
                statuses[pid] = pl["status"]
            out_m = sum(m.mean() for pid, m in played.items() if statuses.get(pid) == "Out")
            actual = hist.games[team].get((day, str(row["id"])), {}) if training else {}
            total = (
                sum(actual.values()) if (team, str(row["id"])) not in hist.bad_games else 0.0
            )

            def label(m, denominator=total):
                return 240.0 * m / denominator if denominator >= 239 else np.nan

            for pid, m in played.items():
                k = bisect_left(dates[pid], (day,))
                if not k:
                    raise ValueError("Missing player history before game day")
                profile = rates[dates[pid][k - 1][1]]
                weight = impact.weight(day, {"player_id": pid})
                status = statuses.get(pid, "clear")
                active = m[m > 0]
                table.append(
                    (
                        rid,
                        sign,
                        year,
                        team,
                        pid,
                        names.get(pid, pid),
                        status,
                        False,
                        label(actual.get(pid, 0.0)),
                        weight,
                        *profile,
                        m.mean(),
                        RECENCY @ m,
                        m[-3:].mean(),
                        m[-1],
                        len(active),
                        active.mean(),
                        active[-3:].mean(),
                        active.max(),
                        sum(m[-3:] > 0),
                        sum(m[:7] > 0),
                        out_m,
                        int(status == "Probable"),
                        int(status == "Questionable"),
                        int(status == "Doubtful"),
                    )
                )
            # A pool, not an identified player. Counting its actual minutes
            # as a label exposes how much production the lookback missed.
            other = sum(m for pid, m in actual.items() if pid not in played)
            table.append(
                (
                    rid,
                    sign,
                    year,
                    team,
                    "replacement",
                    "Replacement pool",
                    "clear",
                    True,
                    label(other),
                    1.0,
                    *NEUTRAL,
                    *([0.0] * len(FEATURES)),
                )
            )
    return pd.DataFrame(table, columns=KEYS + RATES + FEATURES)


def _allocate(t, scores):
    """Rescale active roles to 240 under the 48-minute individual limit."""
    scores = np.maximum(0.0, np.asarray(scores, dtype=float))
    scores[(t.status == "Out") | t.replacement] = 0.0
    group = t.rid.to_numpy() * 2 + (t.sign.to_numpy() < 0)
    minutes = np.zeros_like(scores)
    for _ in range(6):  # at most five 48-minute players can saturate
        remaining = 240 - np.bincount(group, minutes)[group]
        mass = scores * (minutes < 48.0 - 1e-8)
        normalizer = np.bincount(group, mass)[group]
        minutes += np.minimum(
            48.0 - minutes,
            np.maximum(0.0, remaining) * mass / np.maximum(1e-12, normalizer),
        )
        if remaining.max() < 1e-7:
            break
    pool = t.replacement.to_numpy()
    minutes[pool] = np.maximum(0.0, 240 - np.bincount(group, minutes)[group[pool]])
    return minutes


def _finish(t, predicted):
    chance = t.status.map(CHANCE)
    fixed = t.exp.where(t.status == "clear", t.mean_active * chance)
    t["flat"] = _allocate(t, t.avg * chance)
    t["fixed"] = _allocate(t, fixed)
    t["minutes"] = _allocate(t, np.where(np.isnan(predicted), fixed, predicted))
    t["returning"] = (t.n3 == 3) & (t.n7 <= 2) & (t.avg3 >= 20) & (t.status == "clear")
    t["high_usage"] = t.minutes * np.maximum(t.usage - 0.25, 0.0) / 48.0
    # Allocate 100 team possessions in proportion to minutes x historical
    # usage. This measures exposure, not pace or points generated.
    group = t.rid.to_numpy() * 2 + (t.sign.to_numpy() < 0)
    for time, field in [("avg", "prior_poss"), ("minutes", "poss")]:
        raw = t[time].to_numpy() * t.usage.to_numpy()
        total = np.bincount(group, raw)
        if not np.isfinite(raw).all() or np.any(raw < 0) or np.any(total <= 0):
            raise ValueError("Missing or invalid offensive workload")
        t[field] = 100.0 * raw / total[group]
    t["projected_usage"] = 0.48 * t.poss / t.minutes.replace(0, np.inf)
    return t


def _export(model):
    """Export only prediction nodes from sklearn's numeric, additive trees."""
    trees = []
    for (tree,) in model._predictors:
        nodes = []
        for n in tree.nodes:
            if n["is_leaf"]:
                nodes.append([float(n["value"])])
            else:
                nodes.append(
                    [
                        int(n["feature_idx"]),
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                    ]
                )
        trees.append(nodes)
    return dict(intercept=float(model._baseline_prediction[0, 0]), trees=trees)


def _predict(model, x):
    """Evaluate the JSON trees on nonmissing pregame features."""
    if not np.isfinite(x).all():
        raise ValueError("Missing role features")
    pred = np.full(len(x), model["intercept"], dtype=float)
    for tree in model["trees"]:
        stack = [(0, np.arange(len(x)))]
        while stack:
            key, ix = stack.pop()
            node = tree[key]
            if len(node) == 1:
                pred[ix] += node[0]
            else:
                col, threshold, left, right = node
                mask = x[ix, col] <= threshold
                if mask.any():
                    stack.append((left, ix[mask]))
                if not mask.all():
                    stack.append((right, ix[~mask]))
    return pred


def crossfit(rows, player_logs, cutoff):
    """Predict each year from earlier seasons. Freeze the cutoff-season fit."""
    target = _season(cutoff)
    if not rows or any(r["date"] > cutoff for r in rows):
        raise ValueError("Expect nonempty rows through the requested date")
    t = _build(rows, player_logs, cutoff)
    eligible = (t.status != "Out") & ~t.replacement
    x = t[FEATURES].to_numpy(dtype=float)
    predicted = np.full(len(t), np.nan)
    artifact = dict(version=1, features=FEATURES, season=target, cutoff=cutoff, estimator=None)
    for year in sorted(set(t.year) | {target}):
        train = eligible & (t.year < year) & t.label.notna()
        test = eligible & (t.year == year)
        if not train.any():
            continue
        model = HistGradientBoostingRegressor(
            max_iter=80,
            max_leaf_nodes=12,
            learning_rate=0.08,
            min_samples_leaf=70,
            l2_regularization=5.0,
            random_state=80,
            early_stopping=False,
        )
        model.fit(x[train], t.label[train])
        if test.any():
            predicted[test] = model.predict(x[test])
        if year == target:
            artifact.update(
                estimator=_export(model),
                training_rows=int(train.sum()),
                trained_through_season=int(t.loc[train, "year"].max()),
            )
    return _finish(t, predicted), artifact


def project(rows, player_logs, artifact):
    """Forecast upcoming rotations without examining any target-game labels."""
    if artifact["version"] != 1 or artifact["features"] != FEATURES:
        raise ValueError("Unexpected minutes estimator format")
    if any(_season(r["date"]) < artifact["season"] for r in rows):
        raise ValueError("Cannot apply fitted minutes model to an earlier season")
    if not rows:
        return pd.DataFrame(columns=KEYS + RATES + FEATURES + OUTPUTS)
    t = _build(rows, player_logs)
    predicted = np.full(len(t), np.nan)
    if len(t) and artifact["estimator"]:
        predicted = _predict(artifact["estimator"], t[FEATURES].to_numpy(dtype=float))
    return _finish(t, predicted) if len(t) else t
