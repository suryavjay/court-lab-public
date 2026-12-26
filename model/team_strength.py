"""Chronological, possession-weighted NBA team strength.

The model maintains separate offense and defense estimates relative to the
pregame league scoring environment. Each observation is adjusted by the
opponent's *pregame* estimate. No full-season opponent ratings are used.
Same-date games are evaluated before any same-date updates. This is an online
estimator, not a retrospective schedule-adjusted table or a player impact model.
"""

import math
from collections import defaultdict, deque

import pandas as pd

DEFAULT_CONFIG = dict(
    half_life=20.0,
    prior_games=10.0,
    residual_half_life=10.0,
    roster_carryover=True,
    venue_points=3.0,
)


def validate_config(config=None):
    result = dict(DEFAULT_CONFIG, **(config or {}))
    for name in ("half_life", "prior_games", "residual_half_life"):
        if not math.isfinite(float(result[name])) or float(result[name]) <= 0:
            raise ValueError(f"{name} must be positive and finite")
        result[name] = float(result[name])
    if not math.isfinite(float(result["venue_points"])):
        raise ValueError("venue_points must be finite")
    result["venue_points"] = float(result["venue_points"])
    return result


def _finite(value, fallback=0.0):
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else fallback


def blank_state(elo=1500.0, prior_off=0.0, prior_def=0.0, previous_players=None):
    return dict(
        elo=float(elo),
        prior_off=float(prior_off),
        prior_def=float(prior_def),
        off_sum=0.0,
        def_sum=0.0,
        strength_weight=0.0,
        prior_decay=1.0,
        residual_sum=0.0,
        residual_weight=0.0,
        prior_net=prior_off - prior_def,
        recent=deque(maxlen=10),
        nets=[],
        last=None,
        wins=0,
        losses=0,
        history=[],
        three_a=0.0,
        fga=0.0,
        fgm=0.0,
        three_m=0.0,
        tov=0.0,
        poss=0.0,
        pace=[],
        player_minutes={},
        previous_players=previous_players,
        roster_continuity=None,
        adjusted_offense=0.0,
        adjusted_defense=0.0,
        adjusted_net=0.0,
        recent_residual=0.0,
        current_season_weight=0.0,
    )


def strength(state, config=None):
    config = validate_config(config)
    continuity = state.get("roster_continuity")
    # Prior-season evidence is weaker after observed rotation turnover. At the
    # opener no future appearances are known: use the fixed .60 carryover.
    carry = (
        0.2 + 0.6 * continuity if config["roster_carryover"] and continuity is not None else 0.6
    )
    prior_weight = config["prior_games"] * state["prior_decay"]
    denominator = prior_weight + state["strength_weight"]
    off = (state["off_sum"] + prior_weight * carry * state["prior_off"]) / denominator
    defense = (state["def_sum"] + prior_weight * carry * state["prior_def"]) / denominator
    return off, defense


def season_net(state, config=None):
    offense, defense = strength(state, config)
    return offense - defense


def recent_net(state):
    # Five neutral games shrink noisy short-term residuals toward zero.
    return state["residual_sum"] / (state["residual_weight"] + 5.0)


def rest_days(state, day):
    return min(5, max(0, (day - state["last"]).days - 1)) if state["last"] else 3


def features(home, away, home_rest, away_rest, config=None):
    return [
        home["elo"] - away["elo"],
        recent_net(home) - recent_net(away),
        season_net(home, config) - season_net(away, config),
        home_rest - away_rest,
        int(home_rest == 0),
        int(away_rest == 0),
    ]


def prepare_games(logs, cutoff):
    """Validate once and create immutable day groups reusable across candidates."""
    frame = logs.copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"]).dt.date
    frame = frame[
        frame["game_id"].astype(str).str.startswith("002") & (frame.game_date < cutoff)
    ]
    if frame.duplicated(["game_id", "team_id"]).any():
        raise ValueError("Duplicate team-game rows")
    result = []
    excluded = 0
    for (season, day), day_logs in frame.groupby(["season", "game_date"], sort=True):
        games = []
        for gid, pair in day_logs.groupby("game_id", sort=True):
            if len(pair) != 2:
                excluded += 1
                continue
            h = pair[pair.home.eq(True)]
            a = pair[pair.home.eq(False)]
            neutral = len(h) != 1 or len(a) != 1
            if neutral:
                h, a = pair.iloc[0], pair.iloc[1]
                excluded += 1
            else:
                h, a = h.iloc[0], a.iloc[0]
            if pd.isna(h.pts) or pd.isna(a.pts) or h.pts == a.pts:
                if not neutral:
                    excluded += 1
                continue
            h, a = h.to_dict(), a.to_dict()
            games.append((str(gid), h, a, neutral))
        result.append((int(season), day, tuple(games)))
    return tuple(result), excluded


def prepare_rotations(player_logs, cutoff):
    """Only completed regular-season appearances; never infer the future roster."""
    if player_logs is None or player_logs.empty:
        return {}
    frame = player_logs.copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"]).dt.date
    frame = frame[frame.game_id.astype(str).str.startswith("002") & (frame.game_date < cutoff)]
    if frame.duplicated(["game_id", "team_id", "player_id"]).any():
        raise ValueError("Duplicate player-game rows")
    result = defaultdict(list)
    for row in frame[["season", "game_date", "team_id", "player_id", "min"]].itertuples(
        index=False
    ):
        minutes = _finite(row.min)
        if minutes > 0:
            result[(int(row.season), row.game_date, str(row.team_id))].append(
                (str(row.player_id), minutes)
            )
    return dict(result)


def make_rows(logs, cutoff, config=None, player_logs=None, prepared=None, rotations=None):
    """Return six-slot pregame rows, final states, and excluded-game count.

    ``prepared`` / ``rotations`` are optional caches from the helpers above.
    Slots 1 and 2 are recent *residual* form and opponent-adjusted net rating.
    Roster continuity is the share of minutes already played this season by
    players on this team last season; it is unknown before observed appearances.
    It cannot anticipate trades and does not substitute for next-game rotations.
    """
    config = validate_config(config)
    groups, excluded = prepared if prepared is not None else prepare_games(logs, cutoff)
    rotations = prepare_rotations(player_logs, cutoff) if rotations is None else rotations
    rows = []
    states = {}
    previous_season = None
    league_sum = 110.0 * 2000.0
    league_weight = 2000.0
    decay = 2 ** (-1 / config["half_life"])
    residual_decay = 2 ** (-1 / config["residual_half_life"])
    for season, day, games in groups:
        if day >= cutoff:
            continue
        if previous_season is not None and season != previous_season:
            next_states = {}
            for tid, s in states.items():
                offense, defense = strength(s, config)
                players = set(s["player_minutes"]) if s["player_minutes"] else None
                next_states[tid] = blank_state(
                    1500 + 0.75 * (s["elo"] - 1500), offense, defense, players
                )
            states = next_states
            league_sum = league_sum / league_weight * 2000.0
            league_weight = 2000.0
        previous_season = season
        updates = []
        league = league_sum / league_weight
        for gid, h, a, neutral in games:
            hs = states.setdefault(str(h["team_id"]), blank_state())
            ass = states.setdefault(str(a["team_id"]), blank_state())
            ho, hd = strength(hs, config)
            ao, ad = strength(ass, config)
            ep = 1 / (1 + 10 ** (-(hs["elo"] - ass["elo"] + (0 if neutral else 65)) / 400))
            if not neutral:
                hr, ar = rest_days(hs, day), rest_days(ass, day)
                rows.append(
                    dict(
                        id=gid,
                        season=season,
                        date=day.isoformat(),
                        home=str(h["team_id"]),
                        away=str(a["team_id"]),
                        x=features(hs, ass, hr, ar, config),
                        y=int(h["pts"] > a["pts"]),
                        home_score=int(h["pts"]),
                        away_score=int(a["pts"]),
                        elo_p=ep,
                        home_rest=hr,
                        away_rest=ar,
                        home_games=hs["wins"] + hs["losses"],
                        away_games=ass["wins"] + ass["losses"],
                        home_continuity=hs["roster_continuity"],
                        away_continuity=ass["roster_continuity"],
                    )
                )
            hp = _finite(
                h.get("poss"),
                _finite(h["fga"])
                + 0.44 * _finite(h["fta"])
                - _finite(h["oreb"])
                + _finite(h["tov"]),
            )
            ap = _finite(
                a.get("poss"),
                _finite(a["fga"])
                + 0.44 * _finite(a["fta"])
                - _finite(a["oreb"])
                + _finite(a["tov"]),
            )
            possessions = max((hp + ap) / 2, 1.0)
            observed_h = 100 * float(h["pts"]) / possessions
            observed_a = 100 * float(a["pts"]) / possessions
            venue = 0 if neutral else config["venue_points"] / 2
            weight = possessions / 100
            delta = 20 * (int(h["pts"] > a["pts"]) - ep)
            # Adjust both units using only the opposing pregame unit. Defense
            # is points allowed above league average (lower is better).
            updates.append(
                (
                    h,
                    a,
                    delta,
                    observed_h - league - ad - venue,
                    observed_a - league - ao + venue,
                    observed_h - observed_a - (ho - hd - ao + ad + 2 * venue),
                    weight,
                )
            )
            updates.append(
                (
                    a,
                    h,
                    -delta,
                    observed_a - league - hd + venue,
                    observed_h - league - ho - venue,
                    observed_a - observed_h - (ao - ad - ho + hd - 2 * venue),
                    weight,
                )
            )
            league_sum += float(h["pts"]) + float(a["pts"])
            league_weight += 2 * possessions / 100
        for line, other, change, off, defense, residual, weight in updates:
            tid = str(line["team_id"])
            s = states[tid]
            s["off_sum"] = decay * s["off_sum"] + weight * off
            s["def_sum"] = decay * s["def_sum"] + weight * defense
            s["strength_weight"] = decay * s["strength_weight"] + weight
            s["prior_decay"] *= decay
            s["residual_sum"] = residual_decay * s["residual_sum"] + weight * residual
            s["residual_weight"] = residual_decay * s["residual_weight"] + weight
            s["elo"] += change
            s["last"] = day
            s["wins"] += int(line["pts"] > other["pts"])
            s["losses"] += int(line["pts"] < other["pts"])
            net = 100 * (float(line["pts"]) - float(other["pts"])) / (100 * weight)
            s["nets"].append(net)
            s["recent"].append(residual)
            s["history"].append(round(s["elo"], 2))
            for target, column in [
                ("three_a", "fg3a"),
                ("fga", "fga"),
                ("fgm", "fgm"),
                ("three_m", "fg3m"),
                ("tov", "tov"),
                ("poss", "poss"),
            ]:
                s[target] += _finite(line.get(column))
            if pd.notna(line.get("pace")):
                s["pace"].append(float(line["pace"]))
            for player, minutes in rotations.get((season, day, tid), []):
                s["player_minutes"][player] = s["player_minutes"].get(player, 0.0) + minutes
            if s["previous_players"] and s["player_minutes"]:
                s["roster_continuity"] = sum(
                    m for p, m in s["player_minutes"].items() if p in s["previous_players"]
                ) / sum(s["player_minutes"].values())
    for s in states.values():
        s["adjusted_offense"], s["adjusted_defense"] = strength(s, config)
        s["adjusted_net"] = season_net(s, config)
        s["recent_residual"] = recent_net(s)
        s["current_season_weight"] = s["strength_weight"] / (
            s["strength_weight"] + config["prior_games"] * s["prior_decay"]
        )
        s["prior_net"] = s["prior_off"] - s["prior_def"]
    return rows, states, excluded
