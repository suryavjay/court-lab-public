"""Compare possession projections against the exact 3.1 design on matched dates.

2024 and 2025 are development folds. Select one specification using only those
two years, then evaluate on the next two seasons. All years are season-ending
years. Archived forecast replays have a different horizon and are never pooled.
"""

import math
from datetime import date

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import injury_model as im
from . import lineup, validation
from . import possession as po
from . import possession_calibration as cal

# Limited grid. The possession component replaces a fraction of the schedule-
# adjusted point margin, with the same scale in total and margin predictions.
SHARES = (0.05, 0.10, 0.20, 0.35, 0.50)
DESIGNS = ("creators", "returns", "both", "rates")
BASELINE = ("3.1", 0.0)
HALF_LIFE = 730.5


def _transform(x, spec):
    name, share = spec
    if spec == BASELINE:
        return x[:, 2:11]
    selected = list(range(2, 11))
    if name in ("creators", "both"):
        selected.append(11)
    if name in ("returns", "both"):
        selected.append(12)
    result = x[:, selected].copy()
    result[:, 0] = (1 - share) * x[:, 2] + share * x[:, 13:16].sum(axis=1)
    return result


def _fit(x, y, days, indices, c):
    """Same weighted, standardized L2 likelihood as Court Lab 3.1.

    Explicit sums avoid platform-specific BLAS issues on small matrices.
    """
    m = x[indices]
    target = y[indices]
    stamp = days[indices]
    w = np.exp2((stamp - stamp.max()) / HALF_LIFE)
    w /= w.mean()
    center = np.average(m, weights=w, axis=0)
    scale = np.sqrt(np.average((m - center) ** 2, weights=w, axis=0))
    scale[scale == 0] = 1
    a = np.column_stack(((m - center) / scale, np.ones(len(indices))))

    def objective(z):
        score = np.einsum("ij,j->i", a, z)
        penalty = z.copy()
        penalty[-1] = 0
        value = (
            np.sum(w * (np.logaddexp(0, score) - target * score)) + 0.5 * np.sum(penalty**2) / c
        )
        gradient = np.einsum("ij,i->j", a, w * (expit(score) - target)) + penalty / c
        return value / len(indices), gradient / len(indices)

    result = minimize(
        objective,
        np.zeros(a.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1.0e-4, ftol=64 * np.finfo(float).eps, maxiter=2000),
    )
    if not result.success:
        raise ValueError(result.message)
    weights = result.x[:-1] / scale
    return weights, float(result.x[-1] - math.fsum(weights * center))


def _predict(model, x):
    return expit(np.einsum("ij,j->i", x, model[0]) + model[1])


def _export(spec, model, team):
    name, share = spec
    features = list(team["features"][:6]) + lineup.FEATURES + po.EXTRA
    labels = list(team["labels"][:6]) + lineup.LABELS + po.LABELS
    features[2], labels[2] = "schedule_margin_diff", "Adjusted scoring margin"
    weights = [0.0] * len(features)
    w, intercept = model
    weights[2:11] = w[:9].tolist()
    weights[2] *= 1 - share
    if name in ("creators", "both"):
        weights[11] = float(w[9])
    if name in ("returns", "both"):
        weights[12] = float(w[-1])
    weights[13:16] = [float(w[0] * share)] * 3
    return dict(features=features, labels=labels, weights=weights, intercept=intercept)


def _short(y, p):
    m = validation.metrics(y, p)
    return {
        k: m[k] for k in ("n", "correct", "accuracy", "log_loss", "brier", "calibration_ece")
    }


def clears(reference, candidate, minimum=0.0):
    """Accuracy must improve with lower log loss and Brier score on equal samples."""
    return (
        reference["n"] == candidate["n"]
        and candidate["correct"] > reference["correct"]
        and reference["log_loss"] - candidate["log_loss"] > 0
        and reference["log_loss"] - candidate["log_loss"] >= minimum
        and candidate["brier"] < reference["brier"]
    )


def choose(baseline, options):
    """Rank on development only. Keep the strongest failed model for reporting."""
    eligible = [
        r for r in options if clears(baseline, r["metrics"], im.MINIMUM_DEVELOPMENT_IMPROVEMENT)
    ]
    return min(
        eligible or options,
        key=lambda r: (-r["metrics"]["correct"], r["metrics"]["log_loss"], r["share"]),
    )


def _scores(rows, indices, projections, probabilities, contexts, fit):
    actual = np.array([[rows[i]["home_score"], rows[i]["away_score"]] for i in indices])
    values = [
        po.distribution(contexts[rows[i]["id"]], projections[i], p, fit)
        for i, p in zip(indices, probabilities)
    ]
    result = {}
    for name, truth in zip(
        ("home", "away", "margin", "total"),
        (actual[:, 0], actual[:, 1], actual[:, 0] - actual[:, 1], actual.sum(axis=1)),
    ):
        key = name + "_score" if name in ("home", "away") else name
        pred = np.array([z[key] for z in values])
        intervals = np.array([z[name + "_interval"] for z in values])
        result[name] = dict(
            mae=float(np.mean(abs(truth - pred))),
            bias=float(np.mean(pred - truth)),
            coverage80=float(np.mean((truth >= intervals[:, 0]) & (truth <= intervals[:, 1]))),
        )
    return result


def accuracy_interval(y, days, ref, p):
    """Paired game-day resampling. No re-tuning inside these intervals."""
    diff = ((p >= 0.5) == y).astype(float) - ((ref >= 0.5) == y).astype(float)
    _, ids = np.unique(days, return_inverse=True)
    successes, totals = np.bincount(ids, weights=diff), np.bincount(ids)
    rng = np.random.default_rng(validation.BOOTSTRAP_SEED)
    samples = []
    for size in [100] * 20:
        draws = rng.integers(0, len(totals), size=(size, len(totals)))
        samples.extend(successes[draws].sum(axis=1) / totals[draws].sum(axis=1))
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(
        gain=float(diff.mean()),
        low=float(low),
        high=float(high),
        improved=int((diff > 0).sum()),
        worsened=int((diff < 0).sum()),
    )


def study(rows, projections, contexts, team, cutoff):
    if len(rows) != len(projections) or any(r["date"] >= cutoff for r in rows):
        raise ValueError("Expected strictly earlier matched data")
    years = np.array([r["season"] for r in rows])
    regular = np.array([r.get("sample", "fit") == "fit" for r in rows])
    ids = [r["id"] for r, b in zip(rows, regular) if b]
    if len(set(ids)) != len(ids):
        raise ValueError("A regular season game may only be counted once")
    y = np.asarray([r["y"] for r in rows], dtype=float)
    days = np.asarray([date.fromisoformat(r["date"]).toordinal() for r in rows])
    raw = np.asarray([p["x"] for p in projections])
    old = np.asarray([r["x"] for r in rows])
    centers = np.asarray([(f["home_delta"] + f["away_delta"]) / 2 for f in projections])
    if not all(np.isfinite(m).all() for m in (raw, old, centers, y)):
        raise ValueError("Nonfinite design")

    def design(spec):
        return _transform(old if spec == BASELINE else raw, spec)

    def fold(year, spec):
        x = design(spec)
        inner = np.flatnonzero(regular & (years < year - 1))
        validation_ids = np.flatnonzero(regular & (years == year - 1))
        train = np.r_[inner, validation_ids]
        test = np.flatnonzero(regular & (years == year))
        if not (
            max(days[inner]) < min(days[validation_ids]) and max(days[train]) < min(days[test])
        ):
            raise ValueError("Nonchronological season split")

        def loss(c):
            p = _predict(_fit(x, y, days, inner, c), x[validation_ids])
            return float(np.mean(validation._losses(y[validation_ids], p)))

        c = min(validation.C_VALUES, key=loss)
        pred = _predict(_fit(x, y, days, train, c), x[test])
        return test, pred, c, float(centers[train].mean())

    def development(spec):
        a, b = [fold(s, spec) for s in (2024, 2025)]
        idx = np.r_[a[0], b[0]]
        return dict(
            design=spec[0],
            share=spec[1],
            metrics=_short(y[idx], np.r_[a[1], b[1]]),
            c=[a[2], b[2]],
            by_season=[_short(y[g[0]], g[1]) for g in (a, b)],
        )

    baseline = development(BASELINE)
    grid = [development((name, share)) for name in DESIGNS for share in SHARES]
    selected = choose(baseline["metrics"], grid)
    spec = (selected["design"], selected["share"])
    print("Locked development choice", selected, flush=True)

    # Do not choose any design or feature using subsequent games.
    def compare(test, ref, p):
        return dict(
            baseline=_short(y[test], ref),
            candidate=_short(y[test], p),
            accuracy_interval=accuracy_interval(y[test], days[test], ref, p),
            comparison=validation.paired_day_bootstrap([rows[i] for i in test], p, ref),
        )

    folds = {}
    pairs = {}
    for year in (2024, 2025, 2026, 2027):
        old_idx, ref, old_c, _ = fold(year, BASELINE)
        test, p, c, center = fold(year, spec)
        if not np.array_equal(test, old_idx):
            raise ValueError("Unmatched samples")
        pairs[year] = test, ref, p
        item = compare(test, ref, p)
        item.update(
            c=c,
            baseline_c=old_c,
            score=_scores(
                rows,
                test,
                projections,
                p,
                contexts,
                dict(share=spec[1], rate_center=center),
            ),
        )
        folds[str(year)] = item

    def pool(years):
        return compare(*(np.concatenate([pairs[s][i] for s in years]) for i in range(3)))

    dev = pool((2024, 2025))
    later = pool((2026, 2027))
    dev_pass = clears(dev["baseline"], dev["candidate"], im.MINIMUM_DEVELOPMENT_IMPROVEMENT)
    later_pass = clears(later["baseline"], later["candidate"])
    replay = None
    calibration = cal.study(rows, pairs)
    test = np.flatnonzero([r.get("sample") == "replay" for r in rows])
    if len(test):
        older = np.flatnonzero(regular & (days < date(2026, 11, 13).toordinal()))
        if max(days[older]) >= min(days[test]):
            raise ValueError("Replay overlaps training")
        predicted = []
        for kind, k in [(BASELINE, "baseline_c"), (spec, "c")]:
            x = design(kind)
            predicted.append(_predict(_fit(x, y, days, older, folds["2027"][k]), x[test]))
        replay = compare(test, *predicted)
        calibration["replay"] = cal.compare(rows, test, predicted[1], calibration["delta"])

    # Supplemental early games cannot influence the player estimator, choice
    # of regularization, possession fit, or calibration magnitude.
    secondary = np.flatnonzero([r.get("sample") == "secondary" for r in rows])
    if len(secondary):
        observed = {r["id"] for r in rows if r.get("sample") != "secondary"}
        if len({rows[i]["id"] for i in secondary} - observed) != len(secondary):
            raise ValueError("Overlapping supplemental sample")
        probabilities = np.full(len(secondary), np.nan)
        x = design(spec)
        for year in (2026, 2027):
            mask = years[secondary] == year
            if not mask.any():
                continue
            train = np.flatnonzero(regular & (years < year))
            if max(days[train]) >= min(days[secondary[mask]]):
                raise ValueError("Overlapping early-game training dates")
            model = _fit(x, y, days, train, folds[str(year)]["c"])
            probabilities[mask] = _predict(model, x[secondary[mask]])
        calibration["early_unrestricted"] = cal.compare(
            rows, secondary, probabilities, calibration["delta"], unrestricted=True
        )
        calibration["early"] = cal.compare(rows, secondary, probabilities, calibration["delta"])
        calibration["all_matched"] = cal.compare(
            rows,
            np.r_[pairs[2026][0], pairs[2027][0], secondary],
            np.r_[pairs[2026][2], pairs[2027][2], probabilities],
            calibration["delta"],
        )

    production = np.flatnonzero(regular)
    model = _fit(design(spec), y, days, production, folds["2027"]["c"])
    coeffs = _export(spec, model, team)
    deployed = expit(np.einsum("ij,j->i", raw, coeffs["weights"]) + coeffs["intercept"])
    if not np.allclose(deployed, _predict(model, design(spec)), atol=1e-12, rtol=0):
        raise ValueError("Exported weights do not reproduce the selected equation")
    fit = dict(
        coefficients=coeffs,
        cutoff=cutoff,
        version=po.VERSION,
        share=spec[1],
        rate_center=float(centers[production].mean()),
        design=spec[0],
    )
    if calibration["accepted"]:
        fit["calibration"] = dict(version=cal.VERSION, delta=calibration["delta"])
    report = dict(
        calibration=calibration,
        version=po.VERSION,
        cutoff=cutoff,
        development=dev,
        later=later,
        folds=folds,
        replay=replay,
        accepted=dev_pass and later_pass,
        development_passed=dev_pass,
        later_passed=later_pass,
        required_development_log_loss_gain=im.MINIMUM_DEVELOPMENT_IMPROVEMENT,
        selection=selected,
        grid=grid,
        production_training=validation._bounds([rows[i] for i in production]),
        note="Archived replay overlaps the 2026–27 season. It is reported separately. Prior seasons have been reviewed. Later scores are retrospective.",
    )
    return fit, report
