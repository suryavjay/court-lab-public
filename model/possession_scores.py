"""Pregame schedule-adjusted strength and a possession-based score distribution.

The margin rating estimates relative team quality from capped point differences.
Separate fits estimate possessions and scoring rates to forecast a game total.
A caller's fitted win probability determines the location of the final margin
distribution, so the scoreboard and the win forecast cannot disagree on the
favorite. Every update follows prediction for the entire day.
"""

import math
from datetime import date
from itertools import groupby
from statistics import NormalDist

import numpy as np

_STANDARD = NormalDist()
_INTERVAL = 0.80
_Z = _STANDARD.inv_cdf((1 + _INTERVAL) / 2)


class _PairedRatings:
    """Exponentially weighted ridge fit of an outcome to team i +/- team j."""

    def __init__(self, size, sign):
        self.sign = sign
        self.matrix = np.zeros((size, size))
        self.target = np.zeros(size)
        self.prior = np.zeros(size)
        self.penalty = 12 * np.eye(size)

    def observe(self, i, j, value):
        self.matrix[i, i] += 1
        self.matrix[j, j] += 1
        self.matrix[i, j] += self.sign
        self.matrix[j, i] += self.sign
        self.target[i] += value
        self.target[j] += self.sign * value

    def ratings(self, continuity):
        return np.linalg.solve(
            self.matrix + self.penalty, self.target + 12 * continuity * self.prior
        )

    def new_season(self, continuity):
        self.prior = self.ratings(continuity)
        self.matrix.fill(0)
        self.target.fill(0)

    def discount(self, weight):
        self.matrix *= weight
        self.target *= weight


def _schedule_edge(row):
    # Approximate home/rest contributions removed before estimating neutral strength.
    x = row.get("x")
    home_b2b, away_b2b = (
        x[4:6] if x is not None else (row.get("home_rest") == 0, row.get("away_rest") == 0)
    )
    return 3.0 - 1.5 * (float(home_b2b) - float(away_b2b))


def _observations(history, logs):
    """Index the two recorded possession counts and regulation pace by game."""
    ids = {str(row["id"]) for row in history}
    values = {}
    for game, team, possessions, pace in logs[
        ["game_id", "team_id", "poss", "pace"]
    ].itertuples(index=False, name=None):
        if str(game) not in ids:
            continue
        key = str(game), str(team)
        if key in values:
            raise ValueError("Duplicate team possession row")
        if not all(v is not None and math.isfinite(v) and v > 0 for v in (possessions, pace)):
            raise ValueError("Invalid historical possessions or pace")
        values[key] = float(possessions), float(pace)
    return values


def build_context(history, logs, upcoming=()):
    """Return pregame contexts keyed by game ID for the full home/away calendar.

    history comes from team_strength.make_rows, including games without injury
    coverage. An upcoming row is a query only, even if a score is present.
    The rate fields are points scored/allowed per 100 possessions. Higher
    defensive ratings indicate more points allowed.
    """
    history = list(history)
    calendar = history + list(upcoming)
    if not calendar:
        return {}
    played = {str(r["id"]) for r in history}
    if len({str(r["id"]) for r in calendar}) != len(calendar):
        raise ValueError("Duplicate game in score calendar")
    observations = _observations(history, logs)
    teams = sorted({str(r[s]) for r in calendar for s in ("home", "away")})
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    margin_fit = _PairedRatings(n, -1)
    pace_fit = _PairedRatings(n, 1)
    # Two coefficients per club, one for scoring and one for points allowed.
    rate_fit = _PairedRatings(2 * n, 1)
    strength = np.full(n, 0.6)
    # League prior equivalent to 50 games at 100 possessions and 110 points.
    league = np.array([50.0, 5000.0, 5000.0, 5500.0])  # games, pace, possessions, points
    # One-step forecast errors, starting with 50 games of modest prior weight.
    errors = np.array([50.0, 50.0 * 14**2, 50.0 * 19**2])
    sample_games = 0
    result = {}
    previous = season = None
    calendar.sort(key=lambda r: (r["date"], str(r["id"])))
    for stamp, group in groupby(calendar, key=lambda r: r["date"]):
        rows = list(group)
        day = date.fromisoformat(stamp)
        year = rows[0].get("season", day.year + int(day.month >= 7))
        if season is not None and year != season:
            for fit in (margin_fit, pace_fit):
                fit.new_season(strength)
            rate_fit.new_season(np.tile(strength, 2))
            league *= 50 / league[0]
            strength.fill(0.6)
        elif previous is not None:
            discount = 2 ** (-(day - previous).days / 65.0)
            for fit in (margin_fit, pace_fit, rate_fit):
                fit.discount(discount)
        previous, season = day, year

        for row in rows:
            for side in ("home", "away"):
                share = row.get(side + "_continuity")
                if share is not None:
                    if not 0 <= share <= 1:
                        raise ValueError("Invalid pregame roster continuity")
                    strength[index[str(row[side])]] = 0.2 + 0.6 * share
        ratings = margin_fit.ratings(strength)
        tempos = pace_fit.ratings(strength)
        rates = rate_fit.ratings(np.tile(strength, 2))
        league_pace = league[1] / league[0]
        # The league ratio brings expected possessions per 48 minutes to
        # expected possessions for a complete game, including overtime.
        overtime_factor = league[2] / league[1]
        environment = 100 * league[3] / league[2]
        margin_sd, total_sd = np.sqrt(errors[1:] / errors[0])
        for row in rows:
            h, a = index[str(row["home"])], index[str(row["away"])]
            if h == a:
                raise ValueError("A game must have two teams")
            pace = league_pace + tempos[h] + tempos[a]
            possessions = pace * overtime_factor
            total_rate = 2 * environment + rates[h] + rates[n + a] + rates[a] + rates[n + h]
            result[str(row["id"])] = dict(
                rating_diff=float(ratings[h] - ratings[a]),
                league_rating=float(environment),
                pace=float(pace),
                possessions=float(possessions),
                home_offense=float(environment + rates[h]),
                away_offense=float(environment + rates[a]),
                home_defense=float(environment + rates[n + h]),
                away_defense=float(environment + rates[n + a]),
                base_total=float(possessions * total_rate / 100),
                margin_sd=float(margin_sd),
                total_sd=float(total_sd),
                sample_games=sample_games,
            )

        # Even the league mean and residual scale stay frozen until all games
        # on this date have a forecast.
        for row in rows:
            key = str(row["id"])
            if key not in played:
                continue
            sides = [str(row[s]) for s in ("home", "away")]
            if any((key, team) not in observations for team in sides):
                raise ValueError(f"Missing team possession row for {key}")
            hp, ap = (observations[key, team] for team in sides)
            possessions, pace = (hp[0] + ap[0]) / 2, (hp[1] + ap[1]) / 2
            h, a = (index[team] for team in sides)
            home, away = float(row["home_score"]), float(row["away_score"])
            edge = _schedule_edge(row)
            if not all(math.isfinite(v) for v in (home, away, edge)):
                raise ValueError("Non-finite score or schedule input")
            margin = home - away - edge
            margin_fit.observe(h, a, min(20.0, max(-20.0, margin)))
            pace_fit.observe(h, a, pace - league_pace)
            rate_fit.observe(h, n + a, 100 * (home - edge / 2) / possessions - environment)
            rate_fit.observe(a, n + h, 100 * (away + edge / 2) / possessions - environment)
            league += (1, pace, possessions, (home + away) / 2)
            # Use uncapped realized margins, including blowouts, for uncertainty.
            errors *= 2 ** (-1 / 1200.0)
            errors += (
                1,
                (margin - result[key]["rating_diff"]) ** 2,
                (home + away - result[key]["base_total"]) ** 2,
            )
            sample_games += 1
    return result


def project(context, p, home_delta=0.0, away_delta=0.0):
    """Implied final scores and central 80% prediction intervals.

    Total and home margin are modeled as independent normal variables. Their
    scales come from errors on earlier games. A continuous margin avoids ties.
    Deltas are scoring adjustments per 100 possessions; they adjust only the
    total here because the supplied probability already includes player effects.
    """
    p = float(p)
    if not 0 < p < 1 or not all(math.isfinite(v) for v in (home_delta, away_delta)):
        raise ValueError("Expected an interior probability and finite player adjustments")
    total = context["base_total"] + context["possessions"] * (home_delta + away_delta) / 100
    margin_sd, total_sd = context["margin_sd"], context["total_sd"]
    margin = margin_sd * _STANDARD.inv_cdf(p)
    home, away = (total + margin) / 2, (total - margin) / 2
    if min(home, away, margin_sd, total_sd) <= 0 or not math.isfinite(home + away):
        raise ValueError("Invalid projected score distribution")
    team_sd = math.hypot(margin_sd, total_sd) / 2

    def interval(center, spread):
        return [center - _Z * spread, center + _Z * spread]

    return dict(
        home_score=home,
        away_score=away,
        margin=margin,
        total=total,
        p=p,
        pace=context["pace"],
        possessions=context["possessions"],
        margin_sd=margin_sd,
        total_sd=total_sd,
        interval_level=_INTERVAL,
        home_interval=interval(home, team_sd),
        away_interval=interval(away, team_sd),
        margin_interval=interval(margin, margin_sd),
        total_interval=interval(total, total_sd),
        sample_games=context["sample_games"],
    )
