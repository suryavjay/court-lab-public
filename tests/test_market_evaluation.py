import copy
import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from model import market_evaluation as evaluation


class MarketEvaluationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.path = self.root / "data" / "market_snapshots.jsonl"
        self.path.parent.mkdir()
        self.start = datetime(2030, 1, 25, 22, tzinfo=timezone.utc)
        clock = patch.object(evaluation, "_now", return_value=self.start + timedelta(hours=4))
        self.now = clock.start()
        self.addCleanup(clock.stop)
        self.entries = [self.forecast()]
        self.results = [dict(id="g", home="h", away="a", y=1, status="final")]

    def at(self, minutes):
        return (self.start + timedelta(minutes=minutes)).isoformat()

    def forecast(self, minute=-61, p=0.80, **kwargs):
        return {
            **dict(
                game_id="g",
                home="h",
                away="a",
                start_time=self.at(0),
                model_id="model-a",
                model_version="v1",
                generated_at=self.at(minute),
                recorded_at=self.at(minute),
                game_date="2030-01-25",
                p=p,
            ),
            **kwargs,
        }

    def quote(self, minute=-60, p=0.65, **kwargs):
        row = {
            **dict(
                game_id="g",
                home="h",
                away="a",
                start_time=self.at(0),
                date="2030-01-25",
                kind="polymarket",
                observed_at=self.at(minute),
                home_p=p,
                away_p=1 - p,
            ),
            **kwargs,
        }
        with self.path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def report(self, **start_times):
        return evaluation.summarize(self.root, self.entries, self.results, start_times)

    def test_metrics_using_latest_eligible_pair_and_nearest_prior_forecast(self):
        self.entries += [
            self.forecast(-62, 0.85),
            self.forecast(-9, 0.45),
            self.forecast(-10, 0.30),
            self.forecast(-7, 0.75),
        ]
        original = copy.deepcopy(self.entries)
        self.quote(-8, 0.60)
        self.quote(-60, 0.70)
        self.quote(-1, 0.20)  # Too far from the nearest forecast.
        self.quote(-8, 0.60)  # Duplicate observation.
        first = self.path.read_bytes()
        (group,) = self.report()["models"]
        self.assertEqual((group["n"], group["pending"]), (1, 0))
        for tag, p in [("model", 0.45), ("market", 0.60), ("blend", 0.525)]:
            self.assertAlmostEqual(group[tag]["brier"], (1 - p) ** 2)
            self.assertAlmostEqual(group[tag]["log_loss"], -math.log(p))
            self.assertEqual(group[tag]["accuracy"], int(p >= 0.5))
        self.assertEqual(group["disagreements"], {"5": 1, "10": 1, "15": 1})
        self.assertEqual(self.entries, original)
        self.assertEqual(self.path.read_bytes(), first)

    def test_versions_and_markets_are_never_pooled(self):
        self.entries += [self.forecast(p=0.56, model_id="model-b"), self.forecast(game_id="g2")]
        self.quote(p=0.70)
        self.quote(p=0.77, kind="sportsbook")
        self.quote(game_id="g2")
        grouped = {(r["model_id"], r["kind"]): r for r in self.report()["models"]}
        self.assertEqual(len(grouped), 4)
        self.assertEqual(grouped["model-a", "polymarket"]["pending"], 1)
        self.assertEqual(grouped["model-a", "sportsbook"]["pending"], 0)
        self.assertEqual(
            grouped["model-a", "polymarket"]["disagreements"], {"5": 1, "10": 1, "15": 0}
        )
        self.assertEqual(
            grouped["model-a", "sportsbook"]["disagreements"], {"5": 0, "10": 0, "15": 0}
        )
        self.assertEqual(grouped["model-b", "sportsbook"]["disagreements"]["15"], 1)

    def test_tipoff_schedule_and_order_are_strict(self):
        self.quote(-60)
        self.assertEqual(self.report(g=self.at(-60))["models"], [])
        for f in [
            self.forecast(-65.01),
            self.forecast(-59),
            self.forecast(-61, generated_at=self.at(-55)),
            self.forecast(-61, start_time=self.at(-60)),
            self.forecast(-61, home="a", away="h"),
            self.forecast(-61, game_date="2030-01-24"),
        ]:
            self.entries = [f]
            self.assertEqual(self.report()["models"], [])
        self.entries = [self.forecast(-65)]
        self.assertEqual(self.report()["models"][0]["n"], 1)
        self.entries = [self.forecast(-1)]
        self.quote(0)
        self.quote(1)
        self.assertEqual(self.report()["models"], [])

    def test_missing_malformed_and_future_data(self):
        self.assertEqual(self.report(), dict(window_minutes=5, models=[], movement={}))
        self.path.write_text("broken\nnull\n{}\n")
        self.entries += [None, {}, self.forecast(p=True), self.forecast(p=float("nan"))]
        self.quote(updated_at=self.at(-59))
        self.quote(kind="bad")
        self.quote(away_p=0.9)
        self.quote(home_p="nan")
        self.quote(observed_at="no date")
        self.quote(start_time=self.at(-60))
        self.assertEqual(self.report()["models"], [])
        self.now.return_value = self.start - timedelta(minutes=62)
        self.quote()
        self.assertEqual(self.report()["models"], [])

    def test_pending_and_first_observed_movement(self):
        self.now.return_value = self.start - timedelta(minutes=5)
        self.quote()
        self.quote(-58, 0.70)
        self.quote(-300, 0.72)
        self.quote(-1, 0.98)  # Later than evaluation time.
        self.quote(kind="sportsbook")
        report = self.report()
        for group in report["models"]:
            self.assertEqual((group["pending"], group["n"]), (1, 0))
            self.assertIsNone(group["model"])
            self.assertIsNone(group["blend"])
        self.assertEqual(
            report["movement"],
            {
                "g": {
                    "polymarket": dict(
                        first_home_p=0.72, first_observed_at=self.at(-300), change_pp=-2
                    )
                }
            },
        )

    def test_wrong_team_orientation_and_conflicting_results_never_settle(self):
        self.quote()
        self.results = [dict(id="g", home="a", away="h", y=1)]
        self.assertEqual(self.report()["models"][0]["n"], 0)
        self.results = [dict(id="g", home="h", away="a", y=y) for y in (0, 1)]
        self.assertEqual(self.report()["models"][0]["n"], 0)
