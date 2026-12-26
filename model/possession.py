"""Possession forecasts. The only data sources are lagged box scores, schedule
information and timestamped availability. Training is in possession_study.py.
"""

import math
from collections import defaultdict
from copy import deepcopy

import numpy as np

from . import possession_calibration as calibration
from . import possession_roles as roles
from . import possession_scores as scores
from .possession_matchup import PossessionMatchup

VERSION = "3.2.0-possession"
EXTRA = [
    "high_usage_diff",
    "return_diff",
    "lineup_rate_diff",
    "workload_diff",
    "matchup_diff",
]
LABELS = [
    "Shot creators",
    "Returning players",
    "Projected scoring",
    "Workload changes",
    "Defensive matchup",
]


def _grouped(table):
    # Actual participation is a separate evaluation target. No outcome labels
    # are exposed to the point projection, even for the historical training set.
    groups = defaultdict(list)
    for p in table.drop(columns=["label", "flat", "fixed"], errors="ignore").to_dict("records"):
        groups[(p["rid"], p["sign"])].append(p)
    return groups


def _lineup(side):
    for key, expected in [("poss", 100), ("minutes", 240)]:
        if not math.isclose(math.fsum(p[key] for p in side), expected, abs_tol=1e-6):
            raise ValueError(f"Incomplete team {key}")
    if any(p["status"] == "Out" and (p["minutes"] or p["poss"]) for p in side):
        raise ValueError("An unavailable player was assigned a possession")
    heavy = math.fsum(p["high_usage"] for p in side)
    returning = math.fsum(
        (p["minutes"] - p["avg"]) * (p["weight"] - 1) for p in side if p["returning"]
    )
    return heavy, returning


def features(rows, table, context, player_logs, *, details=False):
    """Construct separate, auditable components for a shared possession effect."""
    groups = _grouped(table)
    matchup = PossessionMatchup(player_logs)
    result = []
    for i, r in enumerate(rows):
        ctx = context[r["id"]]
        h, a = groups[(i, 1)], groups[(i, -1)]
        hh, hr = _lineup(h)
        ah, ar = _lineup(a)
        hm = matchup.project(r["date"], r["home"], r["away"], h, a)
        am = matchup.project(r["date"], r["away"], r["home"], a, h)
        # The same shrinkage applies to each part of a single per-game
        # scoring difference. This avoids letting noisy matchup coefficients
        # acquire different signs through a fit on few star-absence games.
        x = list(r["x"][:11])
        x[2] = ctx["rating_diff"]
        x.extend([hh - ah, hr - ar])
        for field in (
            "base_points_per_100",
            "workload_adjustment",
            "matchup_adjustment",
        ):
            x.append((hm[field] - am[field]) * ctx["possessions"] / 100)
        if not np.isfinite(x).all():
            raise ValueError("Invalid possession feature")
        # Convert player projections to departures from the team scoring rates.
        # A common league-wide offset cancels in a rate difference. Center it
        # for the total using the training sample only.
        home_delta = hm["points_per_100"] - (
            ctx["home_offense"] + ctx["away_defense"] - ctx["league_rating"]
        )
        away_delta = am["points_per_100"] - (
            ctx["away_offense"] + ctx["home_defense"] - ctx["league_rating"]
        )
        output = dict(x=x, home_delta=home_delta, away_delta=away_delta)
        if details:
            output["teams"] = {}
            for label, group, stats in [("home", h, hm), ("away", a, am)]:
                individual = {v["player_id"]: v for v in stats["players"]}
                output["teams"][label] = dict(
                    points_per_100=stats["points_per_100"],
                    workload=stats["workload_adjustment"],
                    defense=stats["matchup_adjustment"],
                    players=[
                        dict(
                            name=p["name"],
                            minutes=p["minutes"],
                            poss=p["poss"],
                            prior_poss=p["prior_poss"],
                            usage=p["projected_usage"],
                            points_per_100=individual[p["player_id"]]["points_per_100"],
                            workload=individual[p["player_id"]]["workload_adjustment"],
                            defense=individual[p["player_id"]]["matchup_adjustment"],
                        )
                        for p in sorted(group, key=lambda v: -v["minutes"])
                        if p["minutes"] > 1e-6
                    ],
                )
        result.append(output)
    return result


def distribution(ctx, row, p, fit):
    share = fit["share"]
    bias = fit["rate_center"]
    return scores.project(
        ctx, p, share * (row["home_delta"] - bias), share * (row["away_delta"] - bias)
    )


def serving_coefficients(fit):
    """Expose the final change in log odds to the ledger and browser."""
    base = fit["coefficients"]
    if "calibration" not in fit:
        return base
    return dict(
        base,
        features=base["features"] + ["calibration_logit_delta"],
        labels=base["labels"] + ["Close-game calibration"],
        weights=base["weights"] + [1.0],
    )


def _forecast(row, projection, fit, coefficients, predict):
    x = projection["x"]
    raw = predict(x, fit["coefficients"])
    if "calibration" not in fit:
        return raw
    active = calibration.eligible(row)
    target = calibration.adjust(raw, fit["calibration"]["delta"]) if active else raw
    # The extra term is the deterministic change after the fitted equation.
    # Archiving it preserves the original base features and exact browser math.
    shift = (
        math.log(target / (1 - target)) - math.log(raw / (1 - raw)) if target != raw else 0.0
    )
    x.append(shift)
    projected = predict(x, coefficients)
    if abs(projected - target) > 1e-12 or (projected >= 0.5) != (raw >= 0.5):
        raise ValueError("Calibration failed to preserve the underlying winner")
    projection["calibration"] = dict(eligible=active, raw_p=raw, change=projected - raw)
    return projected


def project(rows, calendar, logs, players, fit, predict):
    """Project upcoming matches and recompute the full rotation for each return.
    Only the archived pregame versions of these projections are displayed.
    """
    if not rows:
        return []
    if any(r["date"] < fit["cutoff"] for r in rows):
        raise ValueError("Cannot use a possession artifact from a later date")
    contexts = scores.build_context(calendar, logs, rows)
    scenarios = []
    for i, r in enumerate(rows):
        for player in r["availability"]["players"]:
            if player["status"] != "Out" or player.get("impact_units", 0) <= 0:
                continue
            alt = deepcopy(r)
            alt["x"][6] -= (1 if player["team_id"] == r["home"] else -1) * player[
                "impact_units"
            ]
            alt["availability"]["players"].remove(player)
            scenarios.append((i, player["player_name"], alt))
    combined = rows + [entry[2] for entry in scenarios]
    table = roles.project(combined, players, fit["roles"])
    projected = features(combined, table, contexts, players, details=True)
    coefficients = serving_coefficients(fit)
    probabilities = [
        _forecast(row, v, fit, coefficients, predict) for row, v in zip(combined, projected)
    ]
    alternatives = [{} for _ in rows]
    for (i, name, _), p in zip(scenarios, probabilities[len(rows) :]):
        alternatives[i][name] = p
    out = []
    for i, r in enumerate(rows):
        v = projected[i]
        score = distribution(contexts[r["id"]], v, probabilities[i], fit)
        meta = dict(
            score=score,
            teams=v["teams"],
            scenarios=alternatives[i],
            version=fit.get("calibration", fit).get("version", VERSION),
        )
        if "calibration" in v:
            meta["calibration"] = v["calibration"]
        out.append(dict(r, x=v["x"], availability=dict(r["availability"], possession=meta)))
    return out
