"""Pregame production weights must be recoverable from earlier appearances."""

import unittest
from datetime import date, timedelta

import pandas as pd

from model.player_impact import PlayerImpact


def appearance(index, **changes):
    row = dict(
        game_id=f"002-demo-{index:07}",
        player_id="10",
        team_id="HOM",
        game_date=date(2025, 1, 1) + timedelta(days=index),
        min=36.0,
        pts=32,
        fgm=12,
        fga=21,
        fta=8,
        ftm=7,
        oreb=1,
        dreb=8,
        ast=10,
        stl=2,
        blk=1,
        pf=2,
        tov=4,
    )
    return dict(row, **changes)


def report(**changes):
    return dict(
        dict(player_name="Arc, Test", team_id="HOM", status="Out", rotation_minutes=30.0),
        **changes,
    )


def build(rows, names=None):
    frame = pd.DataFrame(rows)
    frame.attrs["player_names"] = names or [dict(player_id="10", name="Test Árc")]
    return PlayerImpact(frame)


class PlayerImpactTests(unittest.TestCase):
    def test_exact_weight_and_opposing_sides(self):
        impact = build([appearance(0)])
        players = [
            report(),
            report(team_id="AWY", player_id="2", rotation_minutes=12.0),
            report(status="Questionable", rotation_minutes=0.0),
            report(status="Probable", team_id="AWY", player_id="3", rotation_minutes=15.0),
        ]
        # One game has Game Score 29.7. The prior has the weight of five 36-minute games.
        expected_rate = (29.7 + 5 * 13) / 6
        weighted = 30 * (expected_rate - 9) / 4
        vector = impact.features("2025-01-02", "HOM", "AWY", players)
        self.assertAlmostEqual(vector[0], weighted - 12.0)
        self.assertEqual(vector[1:], [0.0, 0.0, -15.0])
        self.assertNotIn("impact_minutes", players[0])
        self.assertAlmostEqual(
            impact.annotate("2025-01-02", players)[0]["impact_minutes"], weighted
        )
        self.assertEqual(
            impact.features("2025-01-02", "AWY", "HOM", players), [-v for v in vector]
        )

    def test_same_day_future_postseason_and_dnp_results_do_not_leak(self):
        day = date(2025, 1, 4)
        base = build([appearance(0)])
        added = build(
            [
                appearance(4, pts=80),
                appearance(3, pts=75),
                appearance(2, min=0.0),
                appearance(1, game_id="004-demo-1", pts=66),
                appearance(0),
            ]
        )
        self.assertEqual(base.annotate(day, [report()]), added.annotate(day, [report()]))
        self.assertEqual(added.annotate("2025-01-01", [report()])[0]["impact_weight"], 1.0)
        self.assertEqual(
            base.annotate(day, [report()])[0]["impact_weight"],
            base.annotate(day, [report(player_id="10")])[0]["impact_weight"],
        )

    def test_prior_membership_disambiguates_names_and_preserves_history_after_trade(self):
        names = [dict(player_id="10", name="Test Árc"), dict(player_id="11", name="Test Arc")]
        indexed = build(
            [appearance(0, team_id="OLD"), appearance(1), appearance(3, player_id="11")], names
        )
        self.assertIsNone(indexed.resolve("2025-01-01", report(player_id="10")))
        self.assertEqual(indexed.resolve("2025-01-02", report(player_id="10")), "10")
        self.assertIsNone(indexed.resolve("2025-01-02", report()))
        self.assertEqual(indexed.resolve("2025-01-03", report()), "10")
        self.assertIsNone(indexed.resolve("2025-01-05", report()))
        self.assertEqual(
            indexed.weight("2025-01-03", report()),
            indexed.weight("2025-01-03", {"player_id": "10"}),
        )
        before = indexed.annotate("2025-01-03", [report()])[0]["impact_weight"]
        self.assertGreater(
            before,
            build([appearance(1)]).annotate("2025-01-03", [report()])[0]["impact_weight"],
        )
        # A collision in the future cannot resolve, or invalidate, a past match.
        self.assertEqual(indexed.annotate("2025-01-05", [report()])[0]["impact_weight"], 1.0)

    def test_rolling_window_and_identical_minutes(self):
        recent = [appearance(k) for k in range(1, 61)]
        strong = build(recent + [appearance(0, pts=0)])
        weak = build([dict(r, pts=6, fgm=2, ast=0) for r in recent])
        day = "2025-03-05"
        self.assertEqual(
            strong.annotate(day, [report()]), build(recent).annotate(day, [report()])
        )
        self.assertGreater(
            strong.features(day, "HOM", "AWY", [report()])[0],
            weak.features(day, "HOM", "AWY", [report()])[0],
        )
        self.assertEqual(weak.annotate(day, [report()])[0]["impact_weight"], 0.25)

    def test_missing_box_score_and_duplicate_appearance(self):
        self.assertEqual(
            PlayerImpact([]).features("2025-01-02", "HOM", "AWY", [report()]),
            [30.0, 0.0, 0.0, 0.0],
        )
        with self.assertRaises(ValueError):
            build([appearance(0)]).weight(None, report())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build([appearance(0), appearance(0)])


if __name__ == "__main__":
    unittest.main()
