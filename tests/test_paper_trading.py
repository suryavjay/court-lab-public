"""Synthetic quote replay with fixed times and no network calls."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from model import paper_trading as paper

TEAMS = [dict(id="a", abbr="AWY"), dict(id="h", abbr="HOM")]
START = "2030-01-26T03:30:00Z"
DAY = "2030-01-25"
AFTER = "2030-01-26T08:00:00Z"


def stamp(minute, seconds=0):
    return f"{DAY}T20:{minute:02d}:{seconds:02d}Z"


def forecast(p=0.65, minute=0, game="one", **kwargs):
    row = dict(
        home="h",
        away="a",
        game_id=game,
        start_time=START,
        game_date=DAY,
        recorded_at=stamp(minute),
        model_version="1",
        model_id="v1",
        p=p,
    )
    return dict(row, **kwargs)


def quote(minute=0, game="one", **kwargs):
    row = dict(
        home="h",
        away="a",
        game_id=game,
        start_time=START,
        date=DAY,
        kind="polymarket",
        source="Polymarket",
        market_id="demo",
        paper_rule_version=1,
        paper_book={"status": "unavailable"},
        updated_at=stamp(minute),
        observed_at=stamp(minute, 2),
        home_bid=0.48,
        home_p=0.5,
        home_ask=0.52,
        away_bid=0.48,
        away_p=0.5,
        away_ask=0.52,
        inferred_book_side="away",
        taker_fee_rate=0.05,
        spread=0.04,
    )
    return dict(row, **kwargs)


def depth(**kwargs):
    home = dict(bid=0.39, ask=0.40, min_size=5, tick=0.01, ask_size=30, updated_at=stamp(0, 1))
    away = dict(home, bid=0.60, ask=0.61)
    return dict(
        status="verified", observed_at=stamp(0, 3), home=dict(home, **kwargs), away=away
    )


def final(game="one", **kwargs):
    row = dict(id=game, home="h", away="a", home_score=107, away_score=98, status="final")
    return dict(row, **kwargs)


class PaperTests(unittest.TestCase):
    def replay(self, quotes=None, forecasts=None, results=(), starts=None, now=AFTER):
        with TemporaryDirectory() as root:
            path = Path(root, "data", "market_snapshots.jsonl")
            path.parent.mkdir()
            if quotes is None:
                quotes = [quote()]
            raw = "broken json\n" + "".join(json.dumps(row) + "\n" for row in quotes)
            path.write_text(raw)
            report = paper.summarize(
                root,
                [forecast()] if forecasts is None else forecasts,
                results,
                starts or {},
                TEAMS,
                now=now,
            )
            self.assertEqual(path.read_text(), raw)
            json.dumps(report, allow_nan=False)
            return report

    def test_exact_nested_thresholds_both_sides(self):
        for p, expected in (
            (0.54999, [0, 0, 0]),
            (0.55, [1, 0, 0]),
            (0.4, [1, 1, 0]),
            (0.65, [1, 1, 1]),
            (0.35, [1, 1, 1]),
        ):
            with self.subTest(p=p):
                strategies = self.replay(forecasts=[forecast(p)])["strategies"]
                self.assertEqual([s["n"] for s in strategies], expected)
                for s in strategies:
                    self.assertIsNone(s["net_pnl"])
                    self.assertIsNone(s["roi"])
                    if s["n"]:
                        t = s["trades"][0]
                        self.assertEqual(t["team"], "HOM" if p > 0.5 else "AWY")
                        self.assertEqual(t["inferred"], p < 0.5)
                        self.assertFalse(t["archived"])
                        self.assertEqual(s["open_cost"], 10.24)
                        self.assertEqual(t["status"], "open")
                        self.assertIsNone(t["payout"])

    def test_first_per_threshold_despite_revisions_duplicates_and_reversal(self):
        quotes = [quote(5), quote(2), quote(2), quote(0), quote(4)]
        rows = [
            forecast(0.65, 5),
            forecast(0.49),
            forecast(0.555, 2),
            forecast(0.34, 4, model_id="v2", model_version="2"),
        ]
        strategies = self.replay(quotes, rows, [final()])["strategies"]
        self.assertEqual([s["n"] for s in strategies], [1, 1, 1])
        entries = [s["trades"][0] for s in strategies]
        self.assertEqual([t["model_version"] for t in entries], ["1", "2", "2"])
        self.assertEqual([t["status"] for t in entries], ["won", "lost", "lost"])
        self.assertEqual([t["gap_pp"] for t in entries], [5.5, 16, 16])
        self.assertEqual(
            strategies, self.replay(quotes[::-1], rows[::-1], [final()])["strategies"]
        )

    def test_gross_less_costs_is_net_including_away_win_and_loss(self):
        quotes = [quote(game=i) for i in ("one", "two", "three")]
        rows = [forecast(0.35, game=i) for i in ("one", "two", "three")]
        results = [final(), final("two", home_score=89)]
        for s in self.replay(quotes, rows, results)["strategies"]:
            self.assertEqual((s["wins"], s["losses"], s["open"]), (1, 1, 1))
            self.assertEqual(s["fees"], 0.48)
            self.assertEqual(s["settled_cost"], 20.48)
            self.assertAlmostEqual(s["spread_cost"], 0.04 * 10 / 0.52)
            net = 10 / 0.52 - 20.48
            self.assertAlmostEqual(s["net_pnl"], net)
            self.assertAlmostEqual(s["roi"], net / 20.48)
            self.assertAlmostEqual(s["gross_pnl"] - s["fees"] - s["spread_cost"], net)
            self.assertEqual(s["open_cost"], 10.24)
            trades = {t["game_id"]: t for t in s["trades"]}
            self.assertEqual(trades["one"]["net_pnl"], -10.24)
            self.assertAlmostEqual(trades["two"]["payout"], 10 / 0.52)
            self.assertAlmostEqual(trades["two"]["breakeven"], 0.52 + 0.05 * 0.52 * 0.48)

    def test_explicit_zero_fee_and_rounding(self):
        for rate, expected in [(0, 0), (0.010101, 0.04848), (0.051234, 0.24592)]:
            s = self.replay([quote(taker_fee_rate=rate)], results=[final()])["strategies"][0]
            self.assertEqual(s["fees"], expected)

    def test_future_forecasts_late_quotes_and_date_mismatch(self):
        for row in (
            forecast(minute=1),
            forecast(away="x"),
            forecast(game_date="2030-01-24"),
            forecast(start_time=stamp(10)),
            forecast(generated_at=stamp(3)),
        ):
            self.assertEqual(self.replay(forecasts=[row])["coverage"]["eligible_quotes"], 0)
        for q in (
            quote(5),
            quote(updated_at=stamp(1)),
            quote(6, updated_at=stamp(0)),
            quote(date="2030-01-26"),
            quote(observed_at=START),
            quote(observed_at="not a time"),
        ):
            self.assertEqual(self.replay([q])["coverage"]["eligible_quotes"], 0)
        self.assertEqual(
            self.replay(starts={"one": stamp(0, 2)})["coverage"]["eligible_quotes"], 0
        )
        self.assertEqual(self.replay(now=stamp(0, 1))["coverage"]["eligible_quotes"], 0)
        self.assertEqual(
            self.replay([quote(5, observed_at=stamp(5))])["coverage"]["eligible_quotes"], 1
        )

    def test_exclude_sportsbooks_and_unreliable_prices(self):
        old = quote()
        del old["home_ask"]
        quotes = [
            old,
            quote(kind="sportsbook"),
            quote(away_bid=0.52),
            quote(taker_fee_rate=None),
            quote(taker_fee_rate=True),
            quote(away_ask=float("nan")),
            quote(home_p=0.51),
            quote(home_ask=0),
            quote(away_p=None),
            quote(inferred_book_side="both"),
            quote(home_bid=0.44, home_ask=0.56, away_bid=0.44, away_ask=0.56, spread=0.12),
            None,
        ]
        report = self.replay(quotes)
        self.assertEqual(report["coverage"]["quotes"], len(quotes) - 2)
        self.assertEqual(report["coverage"]["eligible_quotes"], 0)
        self.assertEqual([s["n"] for s in report["strategies"]], [0, 0, 0])

    def test_only_confirmed_non_conflicting_finals(self):
        for results in (
            [final(status="live")],
            [final(home_score=None)],
            [final(away_score=107)],
            [final(home="x")],
            [final(home_score=-2)],
            [final(y=0)],
            [final(game="another")],
            [final(), final(home_score=104)],
        ):
            self.assertEqual(self.replay(results=results)["strategies"][0]["open"], 1)
        self.assertEqual(
            self.replay(results=[final()], now=stamp(5))["strategies"][0]["open"], 1
        )
        self.assertEqual(
            self.replay(results=[final()], starts={"one": "2030-01-27T00:00:00Z"})[
                "strategies"
            ][0]["open"],
            1,
        )

    def test_depth_supersedes_gamma_and_sets_snapshot_time(self):
        q = quote(paper_book=depth(), paper_rule_version=1, inferred_book_side="home")
        report = self.replay([q], [forecast(0.46)], [final()])
        self.assertEqual([s["n"] for s in report["strategies"]], [1, 0, 0])
        t = report["strategies"][0]["trades"][0]
        self.assertFalse(t["inferred"] or t["archived"])
        self.assertTrue(t["depth_checked"])
        self.assertEqual(t["ask_size"], 30)
        self.assertEqual(t["midpoint"], 0.395)
        self.assertEqual(t["ask"], 0.40)
        self.assertEqual(t["cost"], 10.30)
        self.assertAlmostEqual(t["spread_cost"], 0.005 * 10 / 0.40)
        self.assertEqual(t["observed_at"], stamp(0, 3).replace("Z", "+00:00"))
        self.assertEqual(self.replay([q], now=stamp(0, 2))["coverage"]["eligible_quotes"], 0)

    def test_no_synthetic_fill_past_bad_depth(self):
        for book in (
            dict(status="invalid"),
            depth(ask_size=24),
            depth(min_size=27),
            depth(ask=0.42),
            depth(updated_at=stamp(1)),
            depth(updated_at="2030-01-25T19:50:00Z"),
        ):
            self.assertEqual(
                self.replay([quote(paper_book=book)])["coverage"]["eligible_quotes"], 0
            )
        t = self.replay([quote(paper_book={"status": "unavailable"}, paper_rule_version=1)])[
            "strategies"
        ][0]["trades"][0]
        self.assertFalse(t["depth_checked"])
        self.assertFalse(t["archived"])
        self.assertEqual(t["ask"], 0.52)

    def test_archive_never_creates_or_blocks_forward_entry(self):
        old = quote()
        del old["paper_rule_version"], old["paper_book"]
        only = self.replay([old], results=[final()])
        self.assertEqual(only["strategies"][0]["n"], 0)
        self.assertEqual(only["archived_strategies"][0]["wins"], 1)
        report = self.replay([quote(1), old], [forecast(), forecast(0.4, 1)], [final()])
        self.assertEqual([s["losses"] for s in report["strategies"]], [1, 1, 0])
        self.assertEqual([s["wins"] for s in report["archived_strategies"]], [1, 1, 1])
        self.assertTrue(report["archived_strategies"][0]["trades"][0]["archived"])

    def test_conflicts_never_select_by_order(self):
        cases = [
            ([quote(), quote(taker_fee_rate=0.0)], [forecast()]),
            ([quote()], [forecast(), forecast(0.3)]),
        ]
        for quotes, rows in cases:
            for reverse in (1, -1):
                s = self.replay(quotes[::reverse], rows[::reverse])["strategies"]
                self.assertEqual([t["n"] for t in s], [0, 0, 0])
        self.assertEqual(
            self.replay([quote(), quote()], [forecast(), forecast()])["strategies"][0]["n"], 1
        )

    def test_versioned_or_partial_book_must_be_explicit(self):
        partial = quote()
        del partial["paper_book"]
        for q in [
            partial,
            quote(paper_rule_version=2),
            quote(paper_book=depth(tick=0.001)),
            quote(paper_book=depth(updated_at="2030-01-25T19:59:59Z")),
        ]:
            self.assertEqual(self.replay([q])["coverage"]["eligible_quotes"], 0)
