"""Immutable, prospective pre-tipoff forecasts and separate result evaluation.

This is a single-writer JSONL archive. A capture validates the complete batch,
then atomically replaces the file with its original bytes plus new lines. It
never rewrites an existing prediction, and settlement never changes the file.
The independent ``recorded_at`` wall clock prevents backdating old forecasts.
"""

import copy
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


def _utcnow():
    return datetime.now(timezone.utc)


def _timestamp(value, name):
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        try:
            result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO 8601 timestamp") from exc
    else:
        raise ValueError(f"{name} must be a timezone-aware timestamp")
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError(f"{name} must include its timezone")
    return result.astimezone(timezone.utc)


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _coefficients(coefficients):
    if not isinstance(coefficients, dict):
        raise ValueError("coefficients must be a dictionary")
    weights = coefficients.get("weights")
    features = coefficients.get("features")
    if not isinstance(weights, (list, tuple)) or not weights:
        raise ValueError("coefficients.weights must be a non-empty list")
    if not isinstance(features, (list, tuple)) or len(features) != len(weights):
        raise ValueError("coefficients.features must match the weights")
    if not all(isinstance(f, str) and f for f in features):
        raise ValueError("feature names must be non-empty strings")
    if len(set(features)) != len(features):
        raise ValueError("feature names must be unique")
    result = dict(
        features=list(features),
        weights=[_number(w, "coefficient") for w in weights],
        intercept=_number(coefficients.get("intercept"), "intercept"),
    )
    fingerprint = hashlib.sha256(
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    labels = coefficients.get("labels")
    if labels is not None:
        if not isinstance(labels, (list, tuple)) or len(labels) != len(weights):
            raise ValueError("coefficient labels must match the weights")
        result["labels"] = [str(label) for label in labels]
    return result, fingerprint


def _probability(x, coefficients):
    z = coefficients["intercept"] + math.fsum(
        value * weight for value, weight in zip(x, coefficients["weights"])
    )
    if not math.isfinite(z):
        raise ValueError("non-finite model score")
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1 + exp_z)


def _read(path):
    if not path.exists():
        return b"", []
    raw = path.read_bytes()
    entries = []
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid ledger JSON on line {line_number}") from exc
        if (
            not isinstance(record, dict)
            or not record.get("game_id")
            or not record.get("model_id")
        ):
            raise ValueError(f"Invalid ledger record on line {line_number}")
        entries.append(record)
    return raw, entries


def load_ledger(path):
    """Read records without modifying the archive; return [] if absent."""
    return _read(Path(path))[1]


def _availability(availability, game_id, generated_at):
    """Retain source provenance and whether fitted availability inputs were used."""
    if availability is None:
        metadata = {}
    elif not isinstance(availability, dict):
        raise ValueError("availability must be a dictionary or None")
    else:
        metadata = availability.get(game_id, availability)
        if not isinstance(metadata, dict):
            raise ValueError("per-game availability must be a dictionary")
    report_time = next(
        (
            metadata.get(k)
            for k in (
                "report_timestamp",
                "report_time",
                "published_at",
                "timestamp",
                "generated_at",
            )
            if metadata.get(k) is not None
        ),
        None,
    )
    if report_time is not None:
        report_time = _timestamp(report_time, "injury report timestamp")
        if report_time > generated_at:
            raise ValueError("injury report timestamp cannot follow forecast generation")
        report_time = report_time.isoformat()
    source = metadata.get("source_url", metadata.get("source"))
    if source is not None and not isinstance(source, str):
        raise ValueError("injury report source must be a string")
    return dict(
        source=source,
        source_report_timestamp=report_time,
        probability_adjustment_enabled=metadata.get("probability_adjustment_enabled", False)
        is True,
        report_snapshot=copy.deepcopy(metadata.get("report_snapshot")),
        feature_context=copy.deepcopy(metadata.get("feature_context")),
    )


def capture_snapshot(
    path, games, coefficients, version, generated_at, availability=None, *, revision=False
):
    """Append the first pre-tipoff forecast for each game/model identity.

    ``games`` uses Court Lab's game dictionaries: id, home, away, start_time,
    x and p. ``coefficients`` is the exported raw-feature logistic model.
    Model identity combines the supplied version with a coefficient SHA-256,
    so changing fitted coefficients cannot silently reuse a model identity.

    Existing identities are ignored, even if a refresh supplies different
    inputs. Invalid *new* forecasts raise ValueError before any file change.
    No outcome fields are copied. Caller-supplied historical generated_at
    cannot bypass the independent wall-clock pre-tipoff check.

    Return {entries, appended, skipped_existing, model_id}.
    """
    path = Path(path)
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    coefficients, fingerprint = _coefficients(coefficients)
    model_id = f"{version}:{fingerprint}"
    generated = _timestamp(generated_at, "generated_at")
    recorded = _timestamp(_utcnow(), "recorded_at")
    if generated > recorded:
        raise ValueError("generated_at cannot be in the future")
    raw, existing = _read(path)

    def identity(record):
        base = (record["game_id"], record["model_id"])
        return base + (record.get("generated_at"),) if revision else base

    keys = {identity(r) for r in existing}
    added = []
    skipped = 0
    for game in games:
        if not isinstance(game, dict):
            raise ValueError("each game must be a dictionary")
        game_id = game.get("id", game.get("game_id"))
        if not isinstance(game_id, str) or not game_id:
            raise ValueError("game id must be a non-empty string")
        key = (game_id, model_id, generated.isoformat()) if revision else (game_id, model_id)
        if key in keys:
            if revision:
                prior = next(r for r in existing + added if identity(r) == key)
                if prior["x"] != list(game.get("x", [])) or prior["p"] != game.get("p"):
                    raise ValueError(f"{game_id}: conflicting forecast revision timestamp")
            skipped += 1
            continue
        home, away = game.get("home"), game.get("away")
        if (
            not isinstance(home, str)
            or not home
            or not isinstance(away, str)
            or not away
            or home == away
        ):
            raise ValueError(f"{game_id}: distinct home and away identifiers required")
        start = _timestamp(game.get("start_time"), "start_time")
        if generated >= start or recorded >= start:
            raise ValueError(
                f"{game_id}: forecasts must be generated and recorded before tip-off"
            )
        values = game.get("x")
        if not isinstance(values, (list, tuple)) or len(values) != len(coefficients["weights"]):
            raise ValueError(f"{game_id}: feature vector does not match the model")
        x = [_number(v, "feature") for v in values]
        p = _number(game.get("p"), "p")
        if not 0 <= p <= 1:
            raise ValueError(f"{game_id}: probability must be between 0 and 1")
        if not math.isclose(p, _probability(x, coefficients), rel_tol=0, abs_tol=1e-10):
            raise ValueError(
                f"{game_id}: saved probability does not match the features and coefficients"
            )
        record = dict(
            schema_version=2 if revision else 1,
            game_id=game_id,
            model_id=model_id,
            model_version=version,
            model_fingerprint=fingerprint,
            generated_at=generated.isoformat(),
            recorded_at=recorded.isoformat(),
            start_time=start.isoformat(),
            home=home,
            away=away,
            x=x,
            p=p,
            coefficients=coefficients,
            availability=_availability(availability, game_id, generated),
        )
        if revision:
            record["revision_id"] = hashlib.sha256(
                f"{game_id}|{model_id}|{generated.isoformat()}".encode()
            ).hexdigest()
            record["lead_minutes"] = (start - recorded).total_seconds() / 60
            record["game_date"] = (
                game.get("date")
                or start.astimezone(ZoneInfo("America/New_York")).date().isoformat()
            )
            record["model_kind"] = game.get("model_kind", "team_baseline")
        added.append(record)
        keys.add(key)
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = b"".join(
            (
                json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode()
            for r in added
        )
        payload = raw + (b"\n" if raw and not raw.endswith(b"\n") else b"") + lines
        fd, temporary = tempfile.mkstemp(
            prefix="." + path.name + ".", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return dict(
        entries=existing + added,
        appended=len(added),
        skipped_existing=skipped,
        model_id=model_id,
    )


def _outcome(row):
    status = row.get("status")
    if status is not None and status not in ("final", "Final", "finished", "completed"):
        return None
    home_score, away_score = row.get("home_score"), row.get("away_score")
    scored = None
    if home_score is not None and away_score is not None:
        home_score = _number(home_score, "home_score")
        away_score = _number(away_score, "away_score")
        if home_score == away_score:
            return None
        scored = int(home_score > away_score)
    y = row.get("y", scored)
    if y is None:
        return None
    if y not in (0, 1):
        raise ValueError("completed home-win outcome must be 0 or 1")
    if scored is not None and scored != int(y):
        raise ValueError("completed outcome conflicts with final scores")
    return int(y)


def _metrics(pairs):
    if not pairs:
        return None
    n = len(pairs)
    correct = sum((p >= 0.5) == bool(y) for p, y in pairs)
    eps = 1e-15
    return dict(
        n=n,
        correct=correct,
        accuracy=correct / n,
        brier=math.fsum((p - y) ** 2 for p, y in pairs) / n,
        log_loss=-math.fsum(
            y * math.log(max(eps, min(1 - eps, p)))
            + (1 - y) * math.log(max(eps, min(1 - eps, 1 - p)))
            for p, y in pairs
        )
        / n,
    )


def evaluate_ledger(entries, completed_rows, *, _selected=False, start_times=None):
    """Score immutable predictions against separate completed-game records.

    Return per-model reports under ``models``. Top-level n/pending/metrics
    mirror the single model when exactly one is present; with multiple models
    they are None to prohibit pooling overlapping game/model predictions.
    ``distinct_games`` and ``distinct_settled_games`` count unique games only.
    Duplicate copies of the same game/model forecast count once. Neither
    argument nor any on-disk forecast record is modified.
    """
    if not _selected and any(record.get("schema_version", 1) >= 2 for record in entries):
        horizons = {
            name: evaluate_ledger(
                select_horizon(entries, name, start_times=start_times),
                completed_rows,
                _selected=True,
            )
            for name in ("morning", "t_minus_60", "latest_pregame")
        }
        result = dict(horizons["latest_pregame"])
        result.update(
            horizons=horizons,
            display_horizon="latest_pregame",
            total_revisions=len(entries),
            horizon_note="Morning: latest recorded by 10 a.m. Central. T−60: latest available 60–240 minutes before tip-off. Latest pregame: final eligible saved revision. Each game counts once per model and horizon; horizons are not pooled.",
        )
        return result
    completed = {}
    for row in completed_rows:
        game_id = row.get("id", row.get("game_id"))
        if not game_id:
            raise ValueError("completed row is missing its game identifier")
        y = _outcome(row)
        if y is None:
            continue
        if game_id in completed and completed[game_id][0] != y:
            raise ValueError(f"{game_id}: conflicting completed outcomes")
        completed[game_id] = (y, row)
    groups = {}
    seen = {}
    all_games, settled_games = set(), set()
    for record in entries:
        game_id, model_id = record["game_id"], record["model_id"]
        key = (game_id, model_id)
        if key in seen:
            if seen[key] != record:
                raise ValueError(f"{game_id}: conflicting immutable forecasts for one model")
            continue
        seen[key] = record
        p = _number(record.get("p"), "p")
        if not 0 <= p <= 1:
            raise ValueError("ledger probability must be between 0 and 1")
        group = groups.setdefault(
            model_id,
            dict(
                model_id=model_id,
                model_version=record.get("model_version"),
                model_fingerprint=record.get("model_fingerprint"),
                pairs=[],
                pending=0,
                total_forecasts=0,
            ),
        )
        group["total_forecasts"] += 1
        all_games.add(game_id)
        if game_id not in completed:
            group["pending"] += 1
            continue
        y, outcome_row = completed[game_id]
        for side in ("home", "away"):
            if side in outcome_row and outcome_row[side] != record.get(side):
                raise ValueError(
                    f"{game_id}: completed team orientation does not match forecast"
                )
        group["pairs"].append((p, y))
        settled_games.add(game_id)
    reports = []
    for group in groups.values():
        pairs = group.pop("pairs")
        group["n"] = len(pairs)
        group["metrics"] = _metrics(pairs)
        reports.append(group)
    reports.sort(key=lambda item: item["model_id"])
    if len(reports) == 1:
        n, pending, metrics = reports[0]["n"], reports[0]["pending"], reports[0]["metrics"]
    elif not reports:
        n, pending, metrics = 0, 0, None
    else:
        n, pending, metrics = None, None, None
    return dict(
        kind="prospective",
        pooling_allowed=len(reports) <= 1,
        n=n,
        pending=pending,
        metrics=metrics,
        models=reports,
        distinct_games=len(all_games),
        distinct_settled_games=len(settled_games),
    )


def select_horizon(entries, horizon="latest_pregame", *, start_times=None):
    """Select one actual archived forecast per game/model, never interpolate.

    Missing timing coverage stays missing. Recorded time, rather than a caller's
    generated_at value, determines eligibility. Legacy first forecasts remain
    valid observations but are not relabeled as freshly generated revisions.
    """
    if horizon not in ("morning", "t_minus_60", "latest_pregame"):
        raise ValueError("Unknown forecast horizon")
    selected = {}
    for entry in entries:
        recorded = _timestamp(entry["recorded_at"], "recorded_at")
        start = _timestamp(entry["start_time"], "start_time")
        if start_times and entry["game_id"] in start_times:
            start = min(
                start, _timestamp(start_times[entry["game_id"]], "corrected start_time")
            )
        if recorded >= start:
            continue
        if horizon == "morning":
            day = (
                entry.get("game_date")
                or start.astimezone(ZoneInfo("America/New_York")).date().isoformat()
            )
            cutoff = datetime.fromisoformat(day).replace(
                hour=10, tzinfo=ZoneInfo("America/Chicago")
            )
            if (
                recorded > cutoff
                or recorded.astimezone(ZoneInfo("America/Chicago")).date().isoformat() != day
            ):
                continue
        if horizon == "t_minus_60" and not timedelta(
            minutes=60
        ) <= start - recorded <= timedelta(minutes=240):
            continue
        key = (entry["game_id"], entry["model_id"])
        previous = selected.get(key)
        if previous is None or recorded > _timestamp(previous["recorded_at"], "recorded_at"):
            selected[key] = entry
    return list(selected.values())


def latest_forecasts(entries, *, start_times=None):
    """Latest genuine pre-tipoff record per game, including its own equation."""
    result = {}
    for entry in select_horizon(entries, start_times=start_times):
        previous = result.get(entry["game_id"])
        if previous is None or _timestamp(entry["recorded_at"], "recorded_at") > _timestamp(
            previous["recorded_at"], "recorded_at"
        ):
            result[entry["game_id"]] = entry
    return result
