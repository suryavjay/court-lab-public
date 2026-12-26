"""Close-game calibration for the possession model.

The magnitude is frozen on predictions made using only prior seasons. The shape
was investigated retrospectively. No schedule refresh estimates parameters.
"""

import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from . import validation

VERSION = "3.2.1-possession"
PRIOR_GAMES = 400
LIMIT = 0.025
EASTERN = ZoneInfo("America/New_York")


def eligible(game):
    """Every training report is same-day, at or after 5 p.m. Eastern."""
    stamp = game["availability"].get("report_time")
    if not stamp:
        return False
    published = datetime.fromisoformat(stamp)
    if published.tzinfo is None:
        return False
    local = published.astimezone(EASTERN)
    return local.date().isoformat() == game["date"] and local.hour >= 17


def adjust(p, delta):
    """Piecewise linear on favorite probability, anchored at 50% and 60%."""
    if not (0 <= p <= 1 and -LIMIT <= delta <= LIMIT):
        raise ValueError("Invalid probability or close-game adjustment")
    if p <= 0.4 or p == 0.5 or p >= 0.6:
        return p
    distance = abs(p - 0.5)
    weight = min(distance, 0.1 - distance) / 0.05
    return p + (delta if p > 0.5 else -delta) * weight


def _close(y, p):
    q = np.maximum(p, 1 - p)
    close = (q > 0.5) & (q < 0.6)
    hits = (p >= 0.5) == y
    return close, q, hits


def estimate(y, p):
    """Shrink the observed favorite win gap towards zero, then cap it."""
    mask, q, hits = _close(y, p)
    n = int(mask.sum())
    gap = math.fsum(hits[mask] - q[mask])
    delta = max(-LIMIT, min(LIMIT, gap / (n + PRIOR_GAMES)))
    return dict(
        n=n,
        correct=int(hits[mask].sum()),
        expected_wins=math.fsum(q[mask]),
        prior_games=PRIOR_GAMES,
        limit=LIMIT,
        delta=delta,
    )


def _ece(y, p, count):
    groups = np.minimum((p * count).astype(int), count - 1)
    return float(np.abs(np.bincount(groups, weights=y - p)).sum() / len(y))


def _diagnose(y, old, raw):
    """Separate updated forecasts from reassignments across fixed bin edges.

    Average the two possible orders for changing forecast and group membership.
    The two components add to the observed change in 10-bin calibration error.
    """

    def error(forecast, bins):
        return float(np.abs(np.bincount(bins, weights=y - forecast)).sum() / len(y))

    a, b = [np.minimum((p * 10).astype(int), 9) for p in (old, raw)]
    old_error, new_error = error(old, a), error(raw, b)
    within = (error(raw, a) - old_error + new_error - error(old, b)) / 2
    return dict(
        changed_bins=int((a != b).sum()),
        before=old_error,
        after=new_error,
        within=within,
        regrouping=new_error - old_error - within,
    )


def _ece_interval(games, y, raw, calibrated):
    """Paired game-day resampling for the nonlinear ten-bin error change."""
    days, index = np.unique([g["date"] for g in games], return_inverse=True)
    totals = np.bincount(index)

    def residuals(p):
        bins = np.minimum((p * 10).astype(int), 9)
        return np.bincount(index * 10 + bins, weights=y - p, minlength=len(days) * 10).reshape(
            -1, 10
        )

    before, after = residuals(raw), residuals(calibrated)
    rng = np.random.default_rng(validation.BOOTSTRAP_SEED)
    samples = []
    for _ in range(20):
        ids = rng.integers(0, len(days), size=(100, len(days)))
        change = np.abs(after[ids].sum(axis=1)).sum(axis=1) - np.abs(
            before[ids].sum(axis=1)
        ).sum(axis=1)
        samples.extend(change / totals[ids].sum(axis=1))
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(
        low=float(low),
        high=float(high),
        confidence=0.95,
        repetitions=len(samples),
        seed=validation.BOOTSTRAP_SEED,
        block_unit="game date",
        direction="negative favors candidate",
    )


def compare(rows, indices, raw, delta, detailed=False, unrestricted=False):
    games = [rows[i] for i in indices]
    y = np.asarray([g["y"] for g in games])
    applicable = np.array([eligible(g) for g in games])
    calibrated = np.array(
        [adjust(v, delta) if unrestricted or ok else v for ok, v in zip(applicable, raw)]
    )
    mask, q, hits = _close(y, raw)
    report = dict(
        baseline=validation.metrics(y, raw),
        candidate=validation.metrics(y, calibrated),
        eligible=int(applicable.sum()),
        adjusted=int((raw != calibrated).sum()),
        changed_picks=int(np.sum((raw >= 0.5) != (calibrated >= 0.5))),
        sample=validation._bounds(games),
        comparison=validation.paired_day_bootstrap(games, calibrated, raw),
    )
    if mask.any():
        report["close"] = dict(
            n=int(mask.sum()),
            correct=int(hits[mask].sum()),
            before=float(q[mask].mean()),
            after=float(np.maximum(calibrated, 1 - calibrated)[mask].mean()),
        )
    if detailed:
        # Only winner metrics are displayed for always picking the home team.
        report["home"] = dict(n=len(y), correct=int(y.sum()), accuracy=float(y.mean()))
        report["elo"] = validation.metrics(y, [g["elo_p"] for g in games])
        report["ece_interval"] = _ece_interval(games, y, raw, calibrated)
        report["sensitivity"] = {
            str(k): dict(before=_ece(y, raw, k), after=_ece(y, calibrated, k))
            for k in (5, 10, 12, 15, 20)
        }
    else:
        for key in ("baseline", "candidate"):
            report[key].pop("calibration")
    return report


def passes(report):
    def improved(group, check_scores):
        a, b = group["baseline"], group["candidate"]
        return (
            group["changed_picks"] == 0
            and a["correct"] == b["correct"]
            and a["n"] == b["n"] > 0
            and b["calibration_ece"] < a["calibration_ece"]
            and (
                not check_scores or (b["log_loss"] < a["log_loss"] and b["brier"] < a["brier"])
            )
        )

    return (
        improved(report["development"], True)
        and improved(report["later"], True)
        and all(improved(report["folds"][s], False) for s in ("2026", "2027"))
    )


def study(rows, pairs):
    """Use raw possession predictions from identical chronological folds."""

    def pool(*years):
        return tuple(np.concatenate([pairs[year][k] for year in years]) for k in (0, 2))

    def fit(*years):
        ids, p = pool(*years)
        return estimate(np.asarray([rows[i]["y"] for i in ids]), p)

    warmup = fit(2024)
    params = fit(2024, 2025)
    dev_ids, _ = pool(2024, 2025)
    later_ids, p = pool(2026, 2027)
    bounds = validation._bounds([rows[i] for i in dev_ids])
    if not all(eligible(rows[i]) for i in np.r_[dev_ids, later_ids]):
        raise ValueError("Calibration study requires the afternoon report sample")
    if bounds["end"] >= min(rows[i]["date"] for i in later_ids):
        raise ValueError("Calibration dates overlap evaluation")
    delta = params["delta"]
    report = dict(
        version=VERSION,
        delta=delta,
        fit=params,
        training=bounds,
        report_hour_et=17,
        development_fit=warmup,
        development=compare(rows, *pool(2025), warmup["delta"]),
        later=compare(rows, later_ids, p, delta, detailed=True),
        folds={str(year): compare(rows, *pool(year), delta) for year in (2026, 2027)},
        note="The adjustment shape was investigated retrospectively. Only 2023–24 and 2024–25 predictions estimate the frozen magnitude. Replay and early games are separate checks.",
    )
    report["migration_31_to_32"] = _diagnose(
        np.asarray([rows[i]["y"] for i in later_ids]),
        np.r_[pairs[2026][1], pairs[2027][1]],
        p,
    )
    report["accepted"] = passes(report)
    return report


def validate(fit, report):
    """Prevent publishing an untested adjustment or silently losing one."""
    params = fit.get("calibration")
    study_report = report.get("calibration", {})
    if params is None and not study_report.get("accepted"):
        return
    if not (
        params
        and study_report.get("accepted")
        and study_report.get("report_hour_et") == 17
        and params["version"] == study_report["version"] == VERSION
        and params["delta"] == study_report["delta"] == study_report["fit"]["delta"]
        and abs(params["delta"]) <= LIMIT
        and passes(study_report)
    ):
        raise ValueError("Invalid possession calibration evidence")


def prospective(latest, results):
    """Pair the two archived probabilities for the last published pre-tip pick.

    This uses no reconstruction from later reports. A game can contribute once.
    """
    pairs = []
    for key, entry in latest.items():
        game = results.get(key)
        if entry["model_version"] != VERSION or not game or game["status"] != "final":
            continue
        if any(game[side] != entry[side] for side in ("home", "away")):
            continue
        meta = entry["availability"]["feature_context"]["possession"]["calibration"]
        pairs.append((game["y"], meta["raw_p"], entry["p"]))

    def summarize(group):
        if not group:
            return dict(n=0)
        y, raw, p = np.array(group).T
        return dict(
            n=len(group),
            baseline=validation.metrics(y, raw),
            candidate=validation.metrics(y, p),
            changed_picks=int(np.sum((raw >= 0.5) != (p >= 0.5))),
        )

    return dict(
        version=VERSION,
        horizon="latest_pregame",
        all_games=summarize(pairs),
        adjusted_games=summarize([pair for pair in pairs if pair[1] != pair[2]]),
    )
