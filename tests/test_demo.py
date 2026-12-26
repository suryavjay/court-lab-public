"""Verify that the offline example is self-contained and repeatable."""

import json
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import demo
from model.runtime import predict


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.paper = demo.build()

    def test_committed_samples_match_generator(self):
        # Platform math libraries can differ by a few trailing decimal places.
        def load(path):
            return json.loads(
                path.read_text(encoding="utf-8"), parse_float=lambda value: round(float(value), 9)
            )

        with TemporaryDirectory() as directory:
            target = Path(directory)
            demo.write_demo(target)
            for name in ("data.json", "paper_trading.json"):
                generated = load(target / name)
                self.assertIs(generated["synthetic"], True)
                self.assertEqual(generated, load(Path(demo.__file__).parent / "web" / name))

    def test_complete_double_round_robin(self):
        teams = {t["id"] for t in self.data["teams"]}
        games = self.data["history"]
        all_games = games + self.data["games"]
        self.assertEqual(len({g["id"] for g in all_games}), len(all_games))
        self.assertEqual(len(games), len(teams) * (len(teams) - 1))
        self.assertEqual(
            {(g["home"], g["away"]) for g in games},
            {(h, a) for h in teams for a in teams if h != a},
        )
        self.assertCountEqual(
            [g[side] for g in self.data["games"] for side in ("home", "away")], teams
        )
        self.assertTrue(all(g["date"] < self.data["date"] for g in games))
        self.assertEqual(sum(t["wins"] for t in self.data["teams"]), len(games))

    def test_forecasts_and_score_states(self):
        for game in self.data["history"] + self.data["games"]:
            self.assertAlmostEqual(
                game["p"], predict(game["x"], self.data["coefficients"]), places=12
            )
            self.assertEqual(game["status"] == "live", bool(game["clock"]))
            self.assertEqual(game["status"] == "scheduled", game["home_score"] is None)
            self.assertEqual(game["status"] == "scheduled", game["away_score"] is None)

    def test_sample_entries_and_settlement(self):
        games = {g["id"]: g for g in self.data["history"] + self.data["games"]}
        previous = set(games)
        self.assertEqual(self.paper["thresholds"], [5, 10, 15])
        for strategy in self.paper["strategies"]:
            positions = {t["game_id"] for t in strategy["trades"]}
            self.assertTrue(positions)
            self.assertTrue(positions <= previous)
            self.assertEqual(len(positions), len(strategy["trades"]))
            previous = positions
            for t in strategy["trades"]:
                game = games[t["game_id"]]
                self.assertEqual((t["home"], t["away"]), (game["home"], game["away"]))
                self.assertEqual(t["team"], game[t["side"]])
                side_p = game["p"] if t["side"] == "home" else 1 - game["p"]
                self.assertAlmostEqual(t["model_p"], side_p)
                self.assertGreaterEqual(t["gap_pp"], strategy["threshold"])
                self.assertLess(
                    datetime.fromisoformat(t["forecast_at"]),
                    datetime.fromisoformat(t["observed_at"]),
                )
                self.assertLess(
                    datetime.fromisoformat(t["observed_at"]),
                    datetime.fromisoformat(t["start_time"]),
                )
                if game["status"] == "final":
                    won = (game["home_score"] > game["away_score"]) == (t["side"] == "home")
                    self.assertEqual(t["status"], "won" if won else "lost")
                    self.assertAlmostEqual(t["net_pnl"], t["payout"] - t["stake"] - t["fee"])
                else:
                    self.assertEqual(t["status"], "open")
                    self.assertIsNone(t["net_pnl"])
