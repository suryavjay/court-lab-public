"""Evaluate production-weighted rotations without using future rosters or minutes."""

import math
from collections import defaultdict
from datetime import datetime, timezone

from . import injury_model as im
from . import validation
from .player_impact import PlayerImpact

VERSION = "3.1.0-availability"
FEATURES = [f"{s.lower()}_production_diff" for s in im.STATUSES] + ["rotation_production_diff"]
LABELS = [f"{s} player impact" for s in im.STATUSES] + ["Recent rotation strength"]


def enrich(rows, player_logs):
    """Transform only fully matched v3 rows. Keep raw minutes for the audit trail.

    Base rotation exposure averages over all 10 games. Injury exposure measures
    minutes when active, with one extra zero to shrink rarely observed roles.
    These are separate predictors with separately fitted coefficients.
    """
    if not rows:
        return []
    impact = PlayerImpact(player_logs)
    history = im.RotationHistory(player_logs)
    enriched = []
    for row in rows:
        day = row["date"]
        details = row["availability"]
        missed = [0.0] * len(im.STATUSES)
        full = 0.0
        players = []
        for side, sign in (("home", 1), ("away", -1)):
            team = str(row[side])
            previous, reason = history.previous_ten(team, day)
            if reason:
                raise ValueError(f"Incomplete rotation in matched game: {reason}")
            minutes, appearances = defaultdict(float), defaultdict(int)
            for key in previous:
                for pid, value in history.games[team][key].items():
                    if value > 0:
                        minutes[pid] += value
                        appearances[pid] += 1
            weights = {pid: impact.weight(day, {"player_id": pid}) for pid in minutes}
            full += (
                sign * math.fsum(value * weights[pid] for pid, value in minutes.items()) / 10
            )
            for player in details["players"]:
                if str(player["team_id"]) != team:
                    continue
                pid = impact.resolve(day, player)
                base = float(player["rotation_minutes"])
                if base > 0 and pid not in minutes:
                    # No player-specific extrapolation without a verified identity.
                    role, weight = base, 1.0
                else:
                    role = 10 * base / (1 + appearances[pid])
                    weight = weights.get(pid, 1.0)
                missed[im.STATUSES.index(player["status"])] += sign * role * weight
                players.append(
                    dict(
                        player,
                        impact_weight=weight,
                        role_minutes=role,
                        impact_units=role * weight,
                    )
                )
        enriched.append(
            dict(
                row,
                x=list(row["x"][:6]) + missed + [full],
                availability=dict(details, players=players, weighting="game_score_36"),
            )
        )
    return enriched


def export(fitted, indices, team):
    scale = fitted.named_steps["scale"]
    fit = fitted.named_steps["logistic"]
    active = fit.coef_[0] / scale.scale_
    weights = [0.0] * (6 + len(FEATURES))
    for idx, value in zip(indices, active):
        weights[idx] = float(value)
    return dict(
        features=team["features"][:6] + FEATURES,
        labels=team["labels"][:6] + LABELS,
        weights=weights,
        intercept=float(fit.intercept_[0] - math.fsum(active * scale.mean_)),
    )


def study(matched, player_logs, team, config, cutoff, repetitions=1000):
    """Rolling-origin comparison, using exactly the same game IDs on both sides."""
    indices = list(config["indices"])
    history = config["history"]
    years = history["training_years"]
    decay = (history["training_half_life"] or 0) * 365.25
    old = sorted([r for r in matched if r["date"] < cutoff], key=lambda r: (r["date"], r["id"]))
    new = enrich(old, player_logs)
    choices = dict(
        minutes=(old, indices + list(range(6, 10))),
        production=(new, indices + list(range(6, 11))),
    )

    def score(rows, predictions):
        return {
            name: validation.metrics([r["y"] for r in rows], p)
            for name, p in predictions.items()
        }

    def result(rows, predictions):
        return dict(
            metrics=score(rows, predictions),
            comparison=validation.paired_day_bootstrap(
                rows, predictions["production"], predictions["minutes"], repetitions
            ),
        )

    development = []
    pooled = {name: [] for name in choices}
    folds = []
    for season in (2024, 2025, 2026):
        predictions, regularization = {}, {}
        for name, (games, mask) in choices.items():
            train, val, test = im._split(games, season)
            train = [r for r in train if r["season"] >= season - 1 - years]
            fit_rows = [r for r in train + val if r["season"] >= season - years]
            c, grid = im._tune(train, val, mask, decay)
            fitted = im._fit(fit_rows, mask, c, decay)
            predictions[name] = im._predict(fitted, test)
            regularization[name] = dict(c=c, grid=grid)
        fold = dict(season=season, regularization=regularization, **result(test, predictions))
        if season < 2026:
            folds.append(fold)
            development.extend(test)
            for name in choices:
                pooled[name].extend(predictions[name])
        else:
            holdout = fold
    dev = result(development, pooled)
    accepted = dev["comparison"]["log_loss_difference"] <= -im.MINIMUM_DEVELOPMENT_IMPROVEMENT
    # The 2025-26 season was already examined. Its outcomes do not choose the upgrade.
    anchor = int(cutoff[:4]) + int(int(cutoff[5:7]) >= 7)
    training = [r for r in new if r["season"] >= anchor - years]
    mask = choices["production"][1]
    c = holdout["regularization"]["production"]["c"]
    fitted = im._fit(training, mask, c, decay)
    coefficients = export(fitted, mask, team)
    report = dict(
        accepted=accepted,
        version=VERSION,
        fitted_at=datetime.now(timezone.utc).isoformat(),
        cutoff=cutoff,
        production_training=validation._bounds(training),
        selected_c=c,
        development=dev,
        folds=folds,
        reused_holdout=holdout,
        minimum_improvement=im.MINIMUM_DEVELOPMENT_IMPROVEMENT,
        description="Recent rotation production and smoothed minutes per appearance weighted by prior Game Score. Development included feature exploration. Reused 2025-26 results are descriptive.",
    )
    return dict(coefficients=coefficients, report=report)


def promote(artifact, matched, player_logs, as_of):
    """Keep the standalone team fit and all original historical tests intact."""
    injury = artifact["injury"]
    if not injury["enabled"] or artifact["selected"] != "adjusted_team":
        return
    result = study(
        matched,
        player_logs,
        artifact["coefficients"],
        artifact["selected_config"],
        as_of.isoformat(),
    )
    injury["report"]["lineup"] = result["report"]
    if result["report"]["accepted"]:
        injury["coefficients"] = result["coefficients"]
        artifact["version"] = VERSION.split("-")[0]
