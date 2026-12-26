"""Replay the immutable pregame forecast and quote logs as separate paper portfolios.

No browser writes, credentials, market calls or changes to predictions. An entry
depends only on records available by the quote time, never on the final score.
"""

from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from math import fsum
from pathlib import Path
from zoneinfo import ZoneInfo

from . import forecast_ledger as ledger
from . import market_evaluation as market

THRESHOLDS = (5, 10, 15)
STAKE = Decimal(10)
FEE_PRECISION = Decimal("0.00001")
ET = ZoneInfo("America/New_York")


def _price(quote, name):
    value = quote[name]
    if type(value) not in (int, float) or not 0 <= value < 1:
        raise ValueError(f"Invalid {name}")
    return Decimal(str(value))


def _book(quote):
    """Prefer a paired depth snapshot. Never fall back past evidence of a bad book."""
    rate = _price(quote, "taker_fee_rate")
    observed = ledger._timestamp(quote["observed_at"], "observed_at")
    updated = ledger._timestamp(quote["updated_at"], "updated_at")
    if updated > observed:
        raise ValueError("Future Gamma timestamp")
    if "paper_rule_version" in quote:
        if quote["paper_rule_version"] != 1:
            raise ValueError("Unknown simulation rules")
        depth = quote["paper_book"]
    else:
        depth = {"status": "unavailable"}
    if depth["status"] == "verified":
        received = ledger._timestamp(depth["observed_at"], "book observed_at")
        if not timedelta() <= received - observed <= market.WINDOW:
            raise ValueError("Unpaired order book")
        observed = received
        verified = True
    elif depth["status"] == "unavailable":
        verified = False
    else:
        raise ValueError("Invalid order book")

    sides = {}
    for side in ("home", "away"):
        if verified:
            row = depth[side]
            updated = ledger._timestamp(row["updated_at"], "book updated_at")
            bid, ask = _price(row, "bid"), _price(row, "ask")
        else:
            bid = _price(quote, f"{side}_bid")
            ask = _price(quote, f"{side}_ask")
        mid = (bid + ask) / 2
        if not (
            timedelta() <= observed - updated <= market.WINDOW
            and 0 < bid <= ask
            and ask - bid <= Decimal("0.10")
        ):
            raise ValueError("Stale or invalid book")
        if not verified and (
            ask - bid != _price(quote, "spread")
            or mid != _price(quote, f"{side}_p")
            or quote["inferred_book_side"] not in ("home", "away")
        ):
            raise ValueError("Invalid Gamma spread or midpoint")
        sides[side] = bid, ask, mid, updated
    if verified and (
        abs(sides["home"][3] - sides["away"][3]) > timedelta(seconds=1)
        or depth["home"]["tick"] != depth["away"]["tick"]
        or depth["home"]["min_size"] != depth["away"]["min_size"]
    ):
        raise ValueError("Unpaired depth")
    hb, ha, _, _ = sides["home"]
    ab, aa, _, _ = sides["away"]
    if (
        hb + aa != 1
        or ha + ab != 1
        or not isinstance(quote["market_id"], str)
        or not quote["market_id"]
    ):
        raise ValueError("Inconsistent binary market")
    return observed, sides, rate, depth if verified else None


def _entry(quote, forecasts, start_times, teams, now):
    game = market._key(quote)
    observed, sides, rate, depth = _book(quote)
    start = ledger._timestamp(quote["start_time"], "start_time")
    cutoff = market._cutoff(quote, start_times)
    if (
        observed > now
        or observed >= cutoff
        or start.astimezone(ET).date().isoformat() != quote["date"]
    ):
        raise ValueError("Late, stale or mismatched quote")
    candidates = [f for f in forecasts[game] if f[0] <= observed]
    latest = max(candidates, key=lambda f: f[0])
    recorded, scheduled, row, p = latest
    if any(f[0] == recorded and f != latest for f in candidates):
        raise ValueError("Ambiguous forecast revision")
    if (
        observed >= scheduled
        or observed - recorded > market.WINDOW
        or row.get("game_date") != quote["date"]
        or ledger._timestamp(row["start_time"], "start_time") != start
    ):
        raise ValueError("Quote does not match the pregame forecast")
    home_p = Decimal(str(p))
    side = "home" if home_p >= sides["home"][2] else "away"
    bid, ask, mid, updated = sides[side]
    probability = home_p if side == "home" else 1 - home_p
    gap = 100 * (probability - mid)
    shares = STAKE / ask
    ask_size = None
    if depth:
        ask_size = ledger._number(depth[side]["ask_size"], "shares available")
        minimum = ledger._number(depth[side]["min_size"], "minimum size")
        if not 0 < Decimal(str(minimum)) <= shares <= Decimal(str(ask_size)):
            raise ValueError("Insufficient shares or order below minimum")
    # https://docs.polymarket.com/trading/fees
    # shares * ask == STAKE. Apply fee rounding once per simulated purchase.
    fee = (STAKE * rate * (1 - ask)).quantize(FEE_PRECISION, rounding=ROUND_HALF_UP)
    cost = STAKE + fee
    trade = dict(
        game_id=game[0],
        date=quote["date"],
        home_id=game[1],
        away_id=game[2],
        home=teams[game[1]],
        away=teams[game[2]],
        team=teams[quote[side]],
        side=side,
        model_version=row["model_version"],
        model_id=row["model_id"],
        forecast_at=recorded.isoformat(),
        observed_at=observed.isoformat(),
        updated_at=updated.isoformat(),
        start_time=start.isoformat(),
        market_id=quote["market_id"],
        archived=quote.get("paper_rule_version") != 1,
        depth_checked=depth is not None,
        ask_size=ask_size,
        inferred=depth is None and quote["inferred_book_side"] == side,
        model_p=float(probability),
        bid=float(bid),
        ask=float(ask),
        midpoint=float(mid),
        gap_pp=float(gap),
        stake=float(STAKE),
        shares=float(shares),
        fee_rate=float(rate),
        fee=float(fee),
        spread_cost=float((ask - mid) * shares),
        cost=float(cost),
        breakeven=float(cost / shares),
    )
    return observed, gap, game, trade


def _finals(results, games):
    finals = {}
    for row in results:
        try:
            key = market._key(row)
            if key not in games or row.get("status") != "final":
                continue
            score = row["home_score"], row["away_score"]
            if (
                any(type(value) is not int or value < 0 for value in score)
                or ledger._outcome(row) is None
            ):
                continue
            # Reject conflicting scores even when the winner is the same.
            finals[key] = score if finals.get(key, score) == score else None
        except market.INVALID:
            continue
    return finals


def _settle(trade, score, start_times, now):
    result = dict(
        trade,
        status="open",
        home_score=None,
        away_score=None,
        payout=None,
        gross_pnl=None,
        net_pnl=None,
    )
    latest_tip = max(
        ledger._timestamp(t, "start_time")
        for t in (trade["start_time"], start_times.get(trade["game_id"], trade["start_time"]))
    )
    if not score or now <= latest_tip:
        return result
    won = (score[0] > score[1]) == (trade["side"] == "home")
    payout = trade["shares"] if won else 0.0
    # Compare the same quantity at midpoint. The actual simulated outlay
    # already includes crossing the spread, so only subtract the cost once.
    result.update(
        status="won" if won else "lost",
        home_score=score[0],
        away_score=score[1],
        payout=payout,
        gross_pnl=payout - trade["midpoint"] * trade["shares"],
        net_pnl=payout - trade["cost"],
    )
    return result


def _strategy(threshold, trades):
    closed = [t for t in trades if t["status"] in ("won", "lost")]
    pending = [t for t in trades if t["status"] == "open"]
    wins = sum(t["status"] == "won" for t in closed)
    cost = fsum(t["cost"] for t in closed)
    net = fsum(t["net_pnl"] for t in closed) if closed else None
    return dict(
        threshold=threshold,
        n=len(trades),
        settled=len(closed),
        open=len(pending),
        wins=wins,
        losses=len(closed) - wins,
        void=0,
        settled_cost=cost,
        open_cost=fsum(t["cost"] for t in pending),
        fees=fsum(t["fee"] for t in closed),
        spread_cost=fsum(t["spread_cost"] for t in closed),
        gross_pnl=fsum(t["gross_pnl"] for t in closed) if closed else None,
        net_pnl=net,
        roi=net / cost if closed else None,
        trades=trades,
    )


def summarize(root, entries, results, start_times, teams, *, now=None):
    """Earliest qualifying observation per game per rule, even if the model changes."""
    now = ledger._timestamp(now or datetime.now(timezone.utc), "now")
    forecasts = market._predictions(entries, start_times, now)
    abbreviations = {t["id"]: t["abbr"] for t in teams if t.get("abbr")}
    quotes = 0
    paired = {}
    path = Path(root) / "data" / "market_snapshots.jsonl"
    for q in market._observations(path):
        if not isinstance(q, dict) or q.get("kind") != "polymarket":
            continue
        quotes += 1
        try:
            item = _entry(q, forecasts, start_times, abbreviations, now)
            identity = (item[2], item[0])
            # Repeated identical snapshots are harmless. If the same instant
            # has conflicting terms, neither price is defensible.
            if paired.setdefault(identity, item) != item:
                paired[identity] = None
        except market.INVALID:
            continue
    eligible = sorted((item for item in paired.values() if item), key=lambda item: item[0])
    portfolios = {archived: {t: {} for t in THRESHOLDS} for archived in (False, True)}
    games = set()
    for _, gap, key, trade in eligible:
        games.add(key)
        for threshold, positions in portfolios[trade["archived"]].items():
            if gap >= threshold:
                positions.setdefault(key[0], (key, trade))

    # First consult outcomes only after every position has been selected.
    finals = _finals(results, games)

    def strategies(archived):
        output = []
        for threshold, positions in portfolios[archived].items():
            trades = [
                _settle(trade, finals.get(key), start_times, now)
                for key, trade in reversed(positions.values())
            ]
            output.append(_strategy(threshold, trades))
        return output

    coverage = dict(
        quotes=quotes,
        eligible_quotes=len(eligible),
        games=len(games),
        skipped=quotes - len(eligible),
        first_eligible_at=eligible[0][0].isoformat() if eligible else None,
    )
    return dict(
        version=1,
        as_of=now.isoformat(),
        stake=float(STAKE),
        thresholds=list(THRESHOLDS),
        window_minutes=market.WINDOW // timedelta(minutes=1),
        coverage=coverage,
        strategies=strategies(False),
        archived_strategies=strategies(True),
    )
