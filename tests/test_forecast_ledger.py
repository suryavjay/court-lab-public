import copy
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from model.forecast_ledger import capture_snapshot, evaluate_ledger, load_ledger


class ProspectiveLedgerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "forecast_ledger.jsonl"
        self.now = datetime(2030, 1, 1, 15, tzinfo=timezone.utc)
        self.clock = patch("model.forecast_ledger._utcnow", return_value=self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.c = dict(
            features=["strength", "rest"],
            labels=["Strength", "Rest"],
            weights=[0.01, 0.05],
            intercept=0.2,
        )
        self.game = dict(
            id="game-1",
            home="home-1",
            away="away-1",
            start_time=(self.now + timedelta(hours=1)).isoformat(),
            x=[30, 1],
            p=1 / (1 + math.exp(-0.55)),
        )

    def capture(self, games=None, **kwargs):
        args = dict(
            path=self.path,
            games=games if games is not None else [self.game],
            coefficients=self.c,
            version="v1",
            generated_at=self.now,
        )
        args.update(kwargs)
        return capture_snapshot(**args)

    def test_saved_injury_context_is_frozen_with_the_forecast(self):
        original = {
            "report_time": (self.now - timedelta(minutes=10)).isoformat(),
            "probability_adjustment_enabled": True,
            "report_snapshot": {
                "home": {"players": [{"player_name": "Player A", "status": "Out"}]}
            },
            "feature_context": {"home": [30, 0, 0, 0], "away": [0, 0, 0, 0]},
        }
        first = self.capture(availability=original)
        before = self.path.read_bytes()
        original["report_snapshot"]["home"]["players"][0]["status"] = "Available"
        original["feature_context"]["home"][0] = 0
        self.capture(availability=original)
        self.assertEqual(self.path.read_bytes(), before)
        saved = load_ledger(self.path)[0]["availability"]
        self.assertEqual(saved["report_snapshot"]["home"]["players"][0]["status"], "Out")
        self.assertEqual(saved["feature_context"]["home"][0], 30)
        self.assertTrue(saved["probability_adjustment_enabled"])
        self.assertEqual(first["entries"][0]["availability"]["feature_context"]["home"][0], 30)

    def test_pre_tipoff_capture_contains_provenance_but_never_outcome(self):
        game = dict(self.game, y=1, home_score=110, away_score=100)
        report_time = self.now - timedelta(hours=2)
        result = self.capture(
            [game],
            availability=dict(
                report_timestamp=report_time.isoformat(), source_url="sample-report"
            ),
        )
        self.assertEqual(result["appended"], 1)
        row = load_ledger(self.path)[0]
        self.assertEqual(row["recorded_at"], self.now.isoformat())
        self.assertEqual(row["coefficients"]["weights"], self.c["weights"])
        self.assertEqual(row["x"], self.game["x"])
        self.assertEqual(
            row["availability"]["source_report_timestamp"], report_time.isoformat()
        )
        self.assertFalse(row["availability"]["probability_adjustment_enabled"])
        for field in ("y", "home_score", "away_score"):
            self.assertNotIn(field, row)

    def test_actual_recording_time_prevents_backdating(self):
        game = dict(self.game, start_time=(self.now - timedelta(minutes=1)).isoformat())
        with self.assertRaisesRegex(ValueError, "before tip-off"):
            self.capture([game], generated_at=self.now - timedelta(hours=1))
        self.assertFalse(self.path.exists())

    def test_generated_at_tipoff_is_rejected(self):
        game = dict(self.game, start_time=self.now.isoformat())
        with self.assertRaisesRegex(ValueError, "before tip-off"):
            self.capture([game])
        self.assertFalse(self.path.exists())

    def test_invalid_probability_and_feature_parity_rejected_atomically(self):
        self.capture()
        before = self.path.read_bytes()
        for bad in (-0.1, 1.1, float("nan"), 0.5):
            with self.subTest(p=bad), self.assertRaises(ValueError):
                self.capture(
                    [
                        dict(self.game, id="valid-first"),
                        dict(self.game, id="invalid-second", p=bad),
                    ]
                )
            self.assertEqual(self.path.read_bytes(), before)

    def test_repeat_capture_never_rewrites_original_prediction(self):
        first = self.capture()
        before = self.path.read_bytes()
        changed = dict(self.game, x=[-30, 1], p=1 / (1 + math.exp(0.05)))
        second = self.capture([changed])
        self.assertEqual(second["appended"], 0)
        self.assertEqual(second["skipped_existing"], 1)
        self.assertEqual(second["entries"], first["entries"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_additional_capture_preserves_existing_byte_prefix(self):
        self.capture()
        before = self.path.read_bytes()
        result = self.capture([self.game, dict(self.game, id="game-2")])
        self.assertEqual(result["appended"], 1)
        self.assertEqual(result["skipped_existing"], 1)
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual(len(load_ledger(self.path)), 2)

    def test_settlement_scores_once_without_mutating_inputs_or_file(self):
        self.capture([self.game, dict(self.game, id="game-2")])
        entries = load_ledger(self.path)
        completed = [
            dict(id="game-1", home="home-1", away="away-1", y=1, home_score=110, away_score=100)
        ]
        original_entries, original_completed = copy.deepcopy(entries), copy.deepcopy(completed)
        before = self.path.read_bytes()
        result = evaluate_ledger(entries + [copy.deepcopy(entries[0])], completed)
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["pending"], 1)
        self.assertEqual(result["metrics"]["correct"], 1)
        self.assertAlmostEqual(result["metrics"]["brier"], (self.game["p"] - 1) ** 2)
        self.assertEqual(entries, original_entries)
        self.assertEqual(completed, original_completed)
        self.assertEqual(self.path.read_bytes(), before)

    def test_multiple_versions_never_pool_or_double_count_a_game(self):
        first = self.capture()
        second = self.capture(version="v2")
        self.assertNotEqual(first["model_id"], second["model_id"])
        result = evaluate_ledger(second["entries"], [dict(id="game-1", y=1)])
        self.assertFalse(result["pooling_allowed"])
        self.assertIsNone(result["n"])
        self.assertIsNone(result["metrics"])
        self.assertEqual(result["distinct_games"], 1)
        self.assertEqual(result["distinct_settled_games"], 1)
        self.assertEqual([m["n"] for m in result["models"]], [1, 1])

    def test_new_coefficients_are_distinct_even_when_version_is_unchanged(self):
        first = self.capture()
        coefficients = dict(self.c, intercept=0.3)
        result = self.capture(
            [dict(self.game, p=1 / (1 + math.exp(-0.65)))], coefficients=coefficients
        )
        self.assertNotEqual(first["model_id"], result["model_id"])
        self.assertEqual(len(result["entries"]), 2)

    def test_empty_or_unsettled_ledger_has_no_fake_metrics(self):
        result = evaluate_ledger([], [])
        self.assertEqual(result["n"], 0)
        self.assertIsNone(result["metrics"])
        entries = self.capture()["entries"]
        result = evaluate_ledger(entries, [])
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["pending"], 1)
        self.assertIsNone(result["metrics"])

    def test_settlement_rejects_wrong_orientation_and_conflicting_results(self):
        entries = self.capture()["entries"]
        with self.assertRaisesRegex(ValueError, "orientation"):
            evaluate_ledger(entries, [dict(id="game-1", y=1, home="away-1", away="home-1")])
        with self.assertRaisesRegex(ValueError, "conflicting completed"):
            evaluate_ledger(entries, [dict(id="game-1", y=1), dict(id="game-1", y=0)])


if __name__ == "__main__":
    unittest.main()
