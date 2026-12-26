"""Timestamped injury-status experiment using strictly lagged rotation minutes.

Status columns remain separate: no assumed probabilities for questionable or
doubtful players. Minutes describe recent team role, not player talent. Missing
reports, unknown identities, and late reports are excluded from the matched
comparison instead of being encoded as a healthy roster.
"""

import re
import unicodedata
from bisect import bisect_left
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import validation

STATUSES = ("Out", "Doubtful", "Questionable", "Probable")
FEATURES = validation.FEATURES + [
    f"{status.lower()}_rotation_minutes_diff" for status in STATUSES
]
LABELS = validation.LABELS + [
    f"{status} rotation minutes: home minus away" for status in STATUSES
]
MASKS = {"baseline": [2, 3, 4, 5], "injury": [2, 3, 4, 5, 6, 7, 8, 9]}
MINIMUM_DEVELOPMENT_IMPROVEMENT = 0.002


def canonical_name(name):
    """Normalize punctuation, accents, order, and suffix; never fuzzy-match."""
    name = str(name or "").strip()
    if "," in name:
        last, first = name.split(",", 1)
        name = first + " " + last
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    tokens = re.sub(r"[^a-z0-9 ]", " ", name).split()
    tokens = [token for token in tokens if token not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return "".join(tokens)


def _utc(value):
    if not value:
        return None
    timestamp = pd.Timestamp(value)
    # A naive timestamp has no defensible conversion to actual tipoff.
    if timestamp.tzinfo is None:
        return None
    return timestamp.tz_convert("UTC")


class RotationHistory:
    """Previous ten regular team games, including a zero for player DNPs."""

    def __init__(self, player_logs):
        records = (
            player_logs.to_dict("records")
            if hasattr(player_logs, "to_dict")
            else list(player_logs)
        )
        names = getattr(player_logs, "attrs", {}).get("player_names", [])
        expected = getattr(player_logs, "attrs", {}).get("team_games")
        self.names = defaultdict(set)
        for player in names:
            self.names[canonical_name(player.get("name") or player.get("player_name"))].add(
                str(player["player_id"])
            )
        self.games = defaultdict(dict)
        self.prior_memberships = defaultdict(list)
        self.known_ids = set()
        self.nba_regular_ids = set()
        self.bad_games = set()
        seen = set()
        for row in records:
            player = str(row["player_id"])
            self.known_ids.add(player)
            if row.get("player_name") or row.get("name"):
                self.names[canonical_name(row.get("player_name") or row.get("name"))].add(
                    player
                )
            game = str(row["game_id"])
            if not game.startswith("002"):
                continue
            self.nba_regular_ids.add(player)
            team = str(row["team_id"])
            day = pd.Timestamp(row["game_date"]).date().isoformat()
            key = (team, game, player)
            if key in seen:
                raise ValueError("Duplicate player/team/game rows")
            seen.add(key)
            game_data = self.games[team].setdefault((day, game), {})
            value = row.get("min", row.get("minutes"))
            if value is None or not np.isfinite(value) or value < 0:
                self.bad_games.add((team, game))
                continue
            game_data[player] = float(value)
            self.prior_memberships[(team, player)].append(day)
        self.known_ids.update(player for ids in self.names.values() for player in ids)
        for team, games in self.games.items():
            for (_, game), minutes in games.items():
                if len(minutes) < 5 or sum(minutes.values()) < 239:
                    self.bad_games.add((team, game))
        self.ordered = None
        if expected is not None:
            calendar = defaultdict(set)
            for row in expected:
                if str(row["game_id"]).startswith("002"):
                    calendar[str(row["team_id"])].add(
                        (pd.Timestamp(row["game_date"]).date().isoformat(), str(row["game_id"]))
                    )
            self.ordered = {team: sorted(games) for team, games in calendar.items()}

    def previous_ten(self, team, day):
        if self.ordered is None:
            return None, "missing_independent_team_calendar"
        games = self.ordered.get(team, [])
        position = bisect_left(games, (day, ""))
        previous = games[max(0, position - 10) : position]
        if len(previous) < 10:
            return None, "fewer_than_ten_prior_team_games"
        if any(key not in self.games.get(team, {}) for key in previous):
            return None, "missing_historical_player_game"
        if any((team, game) in self.bad_games for _, game in previous):
            return None, "invalid_historical_minutes"
        return previous, None

    def minutes(self, team, day, report_row, previous):
        supplied_id = report_row.get("player_id")
        ids = (
            {str(supplied_id)}
            if supplied_id
            else self.names.get(canonical_name(report_row.get("player_name")), set())
        )
        ids = {player for player in ids if player in self.known_ids}
        if len(ids) > 1 and len(ids & self.nba_regular_ids) == 1:
            # Some season name tables also contain foreign-league identities.
            # Stable ID disambiguation uses NBA membership, not performance.
            ids &= self.nba_regular_ids
        if len(ids) > 1:
            ids = {
                player
                for player in ids
                if any(d < day for d in self.prior_memberships.get((team, player), []))
            }
        if len(ids) != 1:
            return None, "unmatched_or_ambiguous_player"
        player = next(iter(ids))
        # Identified players absent from all ten complete team logs have zero
        # recent same-team exposure. This includes new additions: it does NOT
        # assert their expected future role is zero. Unknown names never get 0.
        total = sum(self.games[team][key].get(player, 0.0) for key in previous)
        return total / 10.0, None


def make_availability_rows(rows, reports, player_logs):
    """Append four status features to raw x and record exclusions.

    Match report rows by the game's explicit matchup or, by default,
    the away and home team IDs joined by an @ sign.
    """
    if isinstance(reports, dict):
        reports = reports.get("reports", [])
    history = RotationHistory(player_logs)
    by_day = defaultdict(list)
    for report in reports:
        report_time = _utc(report.get("report_time"))
        if report_time is None:
            continue
        # A single same-day report is the source snapshot for both teams.
        day = report_time.tz_convert("America/New_York").date().isoformat()
        by_day[day].append(
            (
                report_time,
                report.get("source_url"),
                report.get("rows", []),
                report.get("warnings", []),
            )
        )
    matched, excluded = [], []
    for row in rows:
        if row["season"] < 2022:
            continue
        home, away = str(row["home"]), str(row["away"])
        matchup = row.get("matchup") or f"{away}@{home}"
        start = _utc(row.get("start_time") or row.get("tipoff"))
        error = None
        details = []
        if start is None:
            error = "missing_verified_tipoff"
        candidates = by_day.get(row["date"], [])
        cutoff = _utc(row.get("forecast_cutoff"))
        candidates = [
            candidate
            for candidate in candidates
            if start is not None
            and candidate[0] < start
            and (cutoff is None or candidate[0] <= cutoff)
        ]
        if error is None and not candidates:
            error = "missing_same_day_pre_tipoff_report"
        status_minutes = {home: np.zeros(4), away: np.zeros(4)}
        snapshot = max(candidates, key=lambda candidate: candidate[0]) if candidates else None
        if error is None and snapshot[3]:
            error = "report_parse_warnings"
        if error is None:
            for team in (home, away):
                team_rows = [
                    entry
                    for entry in snapshot[2]
                    if str(entry.get("team_id")) == team
                    and entry.get("game_date") == row["date"]
                    and entry.get("matchup") == matchup
                ]
                if not team_rows or any(
                    entry.get("coverage") != "submitted" for entry in team_rows
                ):
                    error = "team_report_not_submitted_or_unavailable"
                    break
                previous, reason = history.previous_ten(team, row["date"])
                if reason:
                    error = reason
                    break
                identified = set()
                for entry in team_rows:
                    status = str(entry.get("status", "")).title()
                    if status in {"Available", "Not Injured", "None", ""}:
                        continue
                    if status not in STATUSES:
                        error = "unrecognized_status"
                        details.append(
                            dict(
                                team_id=team,
                                player_name=entry.get("player_name"),
                                status=status,
                            )
                        )
                        break
                    identity = canonical_name(entry.get("player_name"))
                    if identity in identified:
                        error = "duplicate_player_in_report"
                        break
                    identified.add(identity)
                    minutes, reason = history.minutes(team, row["date"], entry, previous)
                    if reason:
                        error = reason
                        details.append(
                            dict(
                                team_id=team,
                                player_name=entry.get("player_name"),
                                status=status,
                            )
                        )
                        break
                    status_minutes[team][STATUSES.index(status)] += minutes
                    details.append(
                        dict(
                            team_id=team,
                            player_name=entry.get("player_name"),
                            status=status,
                            rotation_minutes=minutes,
                        )
                    )
                if error:
                    break
        if error:
            excluded.append(
                dict(
                    id=row.get("id"),
                    season=row["season"],
                    date=row["date"],
                    reason=error,
                    details=details,
                )
            )
        else:
            extra = (status_minutes[home] - status_minutes[away]).tolist()
            matched.append(
                dict(
                    row,
                    x=list(row["x"][:6]) + extra,
                    availability=dict(
                        report_time=snapshot[0].isoformat(),
                        source_url=snapshot[1],
                        home=status_minutes[home].tolist(),
                        away=status_minutes[away].tolist(),
                        players=details,
                    ),
                )
            )
    eligible = [row for row in rows if 2022 <= row["season"] <= 2026]
    scored_matched = [row for row in matched if row["season"] <= 2026]
    coverage = dict(
        eligible_games=len(eligible),
        matched_games=len(scored_matched),
        matched_fraction=len(scored_matched) / len(eligible) if eligible else 0.0,
        excluded_reasons=dict(
            Counter(row["reason"] for row in excluded if row["season"] <= 2026)
        ),
        seasons={
            str(season): dict(
                eligible=sum(row["season"] == season for row in eligible),
                matched=sum(row["season"] == season for row in scored_matched),
            )
            for season in range(2022, 2027)
        },
        excluded=excluded,
        interpretation="Matched games only: both teams submitted a same-day report before verified scheduled start; all listed player identities and historical rotation minutes must resolve.",
    )
    return matched, coverage


def _fit(rows, mask, c, sample_half_life_days=None):
    model = Pipeline(
        [
            (
                "select",
                ColumnTransformer([("features", "passthrough", mask)], remainder="drop"),
            ),
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=c, penalty="l2", max_iter=2000, random_state=42)),
        ]
    )
    kwargs = {}
    if sample_half_life_days:
        days = pd.to_datetime([row["date"] for row in rows])
        weights = np.exp2(
            -np.asarray((days.max() - days).days, dtype=float) / sample_half_life_days
        )
        weights *= len(weights) / weights.sum()
        kwargs = {"scale__sample_weight": weights, "logistic__sample_weight": weights}
    model.fit(np.asarray([row["x"] for row in rows]), [row["y"] for row in rows], **kwargs)
    return model


def _predict(model, rows):
    return model.predict_proba(np.asarray([row["x"] for row in rows]))[:, 1]


def _tune(train, validation_rows, mask, sample_half_life_days=None):
    candidates = []
    for c in validation.C_VALUES:
        model = _fit(train, mask, c, sample_half_life_days)
        score = validation.metrics(
            [row["y"] for row in validation_rows], _predict(model, validation_rows)
        )["log_loss"]
        candidates.append(dict(c=c, log_loss=score))
    return min(candidates, key=lambda candidate: (candidate["log_loss"], candidate["c"]))[
        "c"
    ], candidates


def export_coefficients(model, mask):
    scaler, lr = model.named_steps["scale"], model.named_steps["logistic"]
    active = lr.coef_[0] / scaler.scale_
    weights = np.zeros(10)
    weights[mask] = active
    return dict(
        features=list(FEATURES),
        labels=list(LABELS),
        weights=weights.tolist(),
        intercept=float(lr.intercept_[0] - active @ scaler.mean_),
    )


def historical_afternoon_reports(reports):
    """Freeze the archive sampling rule independently of exploratory caches."""
    if isinstance(reports, dict):
        reports = reports.get("reports", [])
    return [
        report
        for report in reports
        if re.search(
            r"_05(?:_00)?PM\.pdf$",
            str(report.get("source_url", "")).split("?", 1)[0],
            flags=re.IGNORECASE,
        )
    ]


def run_injury_study(
    rows,
    reports,
    player_logs,
    bootstrap_repetitions=2000,
    baseline_indices=None,
    training_window=None,
    sample_half_life_days=None,
):
    """Compare identical matched samples; 2026 never selects features or C.

    Returned live models accept ten inputs. The injury model is adopted only
    when pooled chronological development log loss improves by at least .002
    versus both the matched-training baseline and the deployed all-game baseline.
    Otherwise the experiment is retained for inspection and baseline serving
    should continue. Missing live availability requires the all-game baseline,
    never zero-filled injury inputs.
    """
    masks = (
        MASKS
        if baseline_indices is None
        else {
            "baseline": list(baseline_indices),
            "injury": list(baseline_indices) + [6, 7, 8, 9],
        }
    )

    def window(training, anchor_season):
        return [
            r
            for r in training
            if not training_window or r["season"] >= anchor_season - training_window
        ]

    def split(training, season):
        inner, val, test = _split(training, season)
        return window(inner, season - 1), val, test

    def fit_model(training, mask, c):
        return _fit(training, mask, c, sample_half_life_days)

    def tune_model(training, val, mask):
        return _tune(training, val, mask, sample_half_life_days)

    reports = historical_afternoon_reports(reports)
    matched, coverage = make_availability_rows(rows, reports, player_logs)
    matched = sorted(matched, key=lambda row: (row["date"], str(row.get("id", ""))))
    all_game_rows = [
        dict(row, x=list(row["x"][:6]) + [0.0] * 4)
        for row in rows
        if 2018 <= row["season"] <= 2026
    ]
    protocol = dict(
        feature_names=FEATURES[6:],
        direction="home minus away",
        weight="Recent rotation minutes at risk: player minutes in the same team’s previous 10 regular-season games divided by 10; DNP contributes zero.",
        statuses=list(STATUSES),
        assumed_status_probabilities=False,
        development_seasons=[2024, 2025],
        minimum_development_log_loss_improvement=MINIMUM_DEVELOPMENT_IMPROVEMENT,
        c_candidates=list(validation.C_VALUES),
        penalty="L2",
        cutoff="Same-day published report strictly before independently verified scheduled tipoff.",
        report_selection="Historical daily 5PM/5_00PM archive filenames only; actual header timestamp controls cutoff, including 5:30PM releases.",
        limitation="Lagged minutes measure recent role, not talent. Long absences shrink toward zero because team performance already partly reflects them; trades and newly expanded roles are not modeled.",
        comparison="Matched baseline and injury candidates train on identical covered games. A third baseline trains on all available team games within the selected chronological history window (never earlier than 2018). All three are scored on the exact same covered test games; adoption must beat both baselines by at least 0.002 development log loss.",
    )
    base_result = dict(availability_rows=matched, coverage=coverage, protocol=protocol)
    for season in (2024, 2025, 2026):
        inner, val, test = split(matched, season)
        if not inner or not val or not test or len({row["y"] for row in inner}) < 2:
            return dict(
                base_result,
                status="insufficient_coverage",
                selected="baseline",
                models={},
                coefficients={},
                report=dict(
                    status="insufficient_coverage",
                    missing_split_season=season,
                    coverage=coverage,
                    protocol=protocol,
                ),
            )
    protocol.update(
        baseline_indices=list(masks["baseline"]),
        training_window=training_window,
        sample_half_life_days=sample_half_life_days,
    )
    pooled_rows, pooled = [], {name: [] for name in (*masks, "all_game_baseline")}
    folds = []
    for season in (2024, 2025):
        inner, val, test = split(matched, season)
        fold = dict(
            test_season=season,
            inner_training=validation._bounds(inner),
            inner_validation=validation._bounds(val),
            refit_training=validation._bounds(window(inner + val, season)),
            test=validation._bounds(test),
            candidates={},
        )
        predictions = {}
        for name, mask in masks.items():
            c, tuning = tune_model(inner, val, mask)
            model = fit_model(window(inner + val, season), mask, c)
            predictions[name] = _predict(model, test)
            fold["candidates"][name] = dict(
                selected_c=c,
                tuning=tuning,
                metrics=validation.metrics([row["y"] for row in test], predictions[name]),
            )
            pooled[name].extend(predictions[name].tolist())
        all_inner, all_val, _ = validation.chronological_split(all_game_rows, season)
        all_inner = window(all_inner, season - 1)
        all_c, all_tuning = tune_model(all_inner, all_val, masks["baseline"])
        all_model = fit_model(window(all_inner + all_val, season), masks["baseline"], all_c)
        predictions["all_game_baseline"] = _predict(all_model, test)
        pooled["all_game_baseline"].extend(predictions["all_game_baseline"].tolist())
        fold["candidates"]["all_game_baseline"] = dict(
            selected_c=all_c,
            tuning=all_tuning,
            inner_training=validation._bounds(all_inner),
            inner_validation=validation._bounds(all_val),
            refit_training=validation._bounds(window(all_inner + all_val, season)),
            metrics=validation.metrics(
                [row["y"] for row in test], predictions["all_game_baseline"]
            ),
        )
        fold["injury_vs_baseline"] = validation.paired_day_bootstrap(
            test, predictions["injury"], predictions["baseline"], bootstrap_repetitions
        )
        fold["injury_vs_all_game_baseline"] = validation.paired_day_bootstrap(
            test, predictions["injury"], predictions["all_game_baseline"], bootstrap_repetitions
        )
        folds.append(fold)
        pooled_rows.extend(test)
    development = {
        name: validation.metrics([row["y"] for row in pooled_rows], p)
        for name, p in pooled.items()
    }
    improvement = development["baseline"]["log_loss"] - development["injury"]["log_loss"]
    all_game_improvement = (
        development["all_game_baseline"]["log_loss"] - development["injury"]["log_loss"]
    )
    selected = (
        "injury"
        if min(improvement, all_game_improvement) >= MINIMUM_DEVELOPMENT_IMPROVEMENT
        else "baseline"
    )
    inner, val, test = split(matched, 2026)
    models, coefficients, predictions, final = {}, {}, {}, {}
    for name, mask in masks.items():
        c, tuning = tune_model(inner, val, mask)
        models[name] = fit_model(window(inner + val, 2026), mask, c)
        coefficients[name] = export_coefficients(models[name], mask)
        predictions[name] = _predict(models[name], test)
        final[name] = dict(
            selected_c=c,
            tuning=tuning,
            metrics=validation.metrics([row["y"] for row in test], predictions[name]),
        )
    all_inner, all_val, _ = validation.chronological_split(all_game_rows, 2026)
    all_inner = window(all_inner, 2025)
    all_c, all_tuning = tune_model(all_inner, all_val, masks["baseline"])
    models["all_game_baseline"] = fit_model(
        window(all_inner + all_val, 2026), masks["baseline"], all_c
    )
    coefficients["all_game_baseline"] = export_coefficients(
        models["all_game_baseline"], masks["baseline"]
    )
    predictions["all_game_baseline"] = _predict(models["all_game_baseline"], test)
    final["all_game_baseline"] = dict(
        selected_c=all_c,
        tuning=all_tuning,
        inner_training=validation._bounds(all_inner),
        inner_validation=validation._bounds(all_val),
        refit_training=validation._bounds(window(all_inner + all_val, 2026)),
        metrics=validation.metrics(
            [row["y"] for row in test], predictions["all_game_baseline"]
        ),
    )
    report = dict(
        status="completed",
        selected=selected,
        adoption_passed=selected == "injury",
        coverage=coverage,
        protocol=protocol,
        development=dict(
            folds=folds,
            candidates=development,
            n=len(pooled_rows),
            log_loss_improvement=improvement,
            all_game_log_loss_improvement=all_game_improvement,
            injury_vs_baseline=validation.paired_day_bootstrap(
                pooled_rows, pooled["injury"], pooled["baseline"], bootstrap_repetitions
            ),
            injury_vs_all_game_baseline=validation.paired_day_bootstrap(
                pooled_rows,
                pooled["injury"],
                pooled["all_game_baseline"],
                bootstrap_repetitions,
            ),
            interpretation="Chronological out-of-sample predictions used to select adoption; development scores are not an unbiased final estimate for the winner.",
        ),
        holdout=dict(
            status="Previously inspected/reused holdout",
            season=2026,
            inner_training=validation._bounds(inner),
            inner_validation=validation._bounds(val),
            refit_training=validation._bounds(window(inner + val, 2026)),
            test=validation._bounds(test),
            candidates=final,
            injury_vs_baseline=validation.paired_day_bootstrap(
                test, predictions["injury"], predictions["baseline"], bootstrap_repetitions
            ),
            injury_vs_all_game_baseline=validation.paired_day_bootstrap(
                test,
                predictions["injury"],
                predictions["all_game_baseline"],
                bootstrap_repetitions,
            ),
            interpretation="This reused season did not select adoption or regularization. A prospectively frozen forecast log is still needed.",
        ),
    )
    return dict(
        base_result,
        status="completed",
        selected=selected,
        models=models,
        coefficients=coefficients,
        report=report,
        test_rows=[
            dict(
                row,
                p=float(
                    predictions["injury" if selected == "injury" else "all_game_baseline"][i]
                ),
                baseline_p=float(predictions["baseline"][i]),
                all_game_baseline_p=float(predictions["all_game_baseline"][i]),
                injury_p=float(predictions["injury"][i]),
            )
            for i, row in enumerate(test)
        ],
    )


def _split(rows, season):
    inner = [row for row in rows if 2022 <= row["season"] < season - 1]
    val = [row for row in rows if row["season"] == season - 1]
    test = [row for row in rows if row["season"] == season]
    if inner and val and max(row["date"] for row in inner) >= min(row["date"] for row in val):
        raise ValueError("Injury inner training overlaps validation")
    if val and test and max(row["date"] for row in val) >= min(row["date"] for row in test):
        raise ValueError("Injury validation overlaps test")
    return inner, val, test
