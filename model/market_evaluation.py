"""Prospective comparisons only. Never substitute these prices into a forecast.

The collector runs just after forecasts are recorded. A quote may follow the
matching prediction by at most five minutes. The experimental 50/50 average
is available at quote time, never at the earlier forecast time.
"""

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import forecast_ledger as ledger

WINDOW = timedelta(minutes=5)
INVALID = (AttributeError, KeyError, TypeError, ValueError, OverflowError)


def _now():
    return datetime.now(timezone.utc)


def _observations(path):
    try:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except OSError:
        return


def _key(row):
    key = (row.get("game_id", row.get("id")), row["home"], row["away"])
    if not all(isinstance(value, str) and value for value in key) or key[1] == key[2]:
        raise ValueError("Invalid team or game identifiers")
    return key


def _cutoff(row, start_times):
    start = ledger._timestamp(row["start_time"], "start_time")
    if row["game_id"] in start_times:
        start = min(start, ledger._timestamp(start_times[row["game_id"]], "corrected start"))
    return start


def _predictions(entries, start_times, now):
    by_game = defaultdict(list)
    for row in entries:
        try:
            game = _key(row)
            model = row["model_id"]
            if not isinstance(model, str) or not model:
                continue
            start = _cutoff(row, start_times)
            recorded = ledger._timestamp(row["recorded_at"], "recorded_at")
            generated = ledger._timestamp(row.get("generated_at", recorded), "generated_at")
            p = ledger._number(row["p"], "prediction")
            if generated <= recorded <= now and recorded < start and 0 <= p <= 1:
                by_game[game].append((recorded, start, row, p))
        except INVALID:
            continue
    return by_game


def _outcomes(results):
    settled = {}
    for row in results:
        try:
            game = _key(row)
            result = ledger._outcome(row)
            if result is not None:
                # Conflicting finals are not evidence for either side.
                settled[game] = result if settled.get(game, result) == result else None
        except INVALID:
            continue
    return settled


def summarize(root, entries, results, start_times):
    """Compare each model/source on exactly the same games, once per game.

    Keep the latest eligible pair, then the nearest preceding prediction for
    that quote. Gaps of 5, 10 and 15 percentage points are nested counts.
    """
    now = _now()
    forecasts = _predictions(entries, start_times, now)
    outcomes = _outcomes(results)
    pairs, ranges = {}, {}
    for quote in _observations(Path(root) / "data" / "market_snapshots.jsonl"):
        try:
            game = _key(quote)
            kind = quote["kind"]
            if kind not in ("polymarket", "sportsbook") or game not in forecasts:
                continue
            observed = ledger._timestamp(quote["observed_at"], "observed_at")
            start = _cutoff(quote, start_times)
            if observed > now or observed >= start:
                continue
            if (
                "updated_at" in quote
                and ledger._timestamp(quote["updated_at"], "updated_at") > observed
            ):
                continue
            p = ledger._number(quote["home_p"], "home_p")
            away = ledger._number(quote["away_p"], "away_p")
            if not 0 < p < 1 or not 0 < away < 1 or not math.isclose(p + away, 1):
                continue
        except INVALID:
            continue

        for recorded, scheduled, row, predicted in forecasts[game]:
            if row.get("game_date") and quote.get("date") != row["game_date"]:
                continue
            cutoff = min(scheduled, start)
            if observed >= cutoff:
                continue
            if now < cutoff:
                # First actually observed price, not necessarily the opener.
                key = (game[0], kind)
                point = (observed, p)
                first, last = ranges.get(key, (point, point))
                ranges[key] = min(point, first), max(point, last)
            if not timedelta() <= observed - recorded <= WINDOW:
                continue
            key = (row["model_id"], kind, game)
            order = (observed, recorded)
            if key not in pairs or order > pairs[key][0]:
                pairs[key] = (order, row.get("model_version"), predicted, p, cutoff)

    movement = {}
    for (game_id, kind), ((first, opening), (last, latest)) in ranges.items():
        if first < last:
            movement.setdefault(game_id, {})[kind] = dict(
                first_home_p=opening,
                first_observed_at=first.isoformat(),
                change_pp=round((latest - opening) * 100, 6),
            )

    groups = {}
    for (model, kind, game), (_, version, prediction, market, cutoff) in pairs.items():
        group = groups.setdefault(
            (model, kind),
            dict(model_id=model, model_version=version, kind=kind, pending=0, settled=[]),
        )
        y = outcomes.get(game)
        if y is None or now < cutoff:
            group["pending"] += 1
        else:
            group["settled"].append((prediction, market, y))

    reports = []
    for key in sorted(groups):
        group = groups[key]
        rows = group.pop("settled")
        group.update(
            n=len(rows),
            model=ledger._metrics([(p, y) for p, _, y in rows]),
            market=ledger._metrics([(q, y) for _, q, y in rows]),
            blend=ledger._metrics([((p + q) / 2, y) for p, q, y in rows]),
            disagreements={
                str(t): sum(abs(p - q) * 100 >= t - 1e-10 for p, q, _ in rows)
                for t in (5, 10, 15)
            },
        )
        reports.append(group)
    return dict(
        window_minutes=WINDOW // timedelta(minutes=1), models=reports, movement=movement
    )
