import copy
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from model.forecast_ledger import (
    capture_snapshot,
    evaluate_ledger,
    latest_forecasts,
    load_ledger,
    select_horizon,
)


class ForecastRevisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.jsonl"
        self.start = datetime(2030, 1, 2, 1, tzinfo=timezone.utc)
        self.c = dict(features=["strength"], weights=[0.1], intercept=0.2)

    def capture(self, hours, strength):
        now = self.start - timedelta(hours=hours)
        game = dict(
            id="g",
            date="2030-01-01",
            home="h",
            away="a",
            start_time=self.start.isoformat(),
            x=[strength],
            p=1 / (1 + math.exp(-(0.2 + 0.1 * strength))),
        )
        with patch("model.forecast_ledger._utcnow", return_value=now):
            return capture_snapshot(self.path, [game], self.c, "v3", now, revision=True)

    def test_new_report_updates_latest_without_rewriting_morning(self):
        self.capture(10, 2)
        original = self.path.read_bytes()
        self.capture(3, -4)
        self.capture(0.5, -1)
        self.assertTrue(self.path.read_bytes().startswith(original))
        entries = load_ledger(self.path)
        self.assertEqual(len(entries), 3)
        self.assertEqual(latest_forecasts(entries)["g"]["x"], [-1.0])
        self.assertEqual(select_horizon(entries, "morning")[0]["x"], [2.0])
        self.assertEqual(select_horizon(entries, "t_minus_60")[0]["x"], [-4.0])
        result = evaluate_ledger(entries, [dict(id="g", y=0)])
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["total_revisions"], 3)
        self.assertTrue(all(r["n"] == 1 for r in result["horizons"].values()))

    def test_retry_idempotent_but_timestamp_conflict_rejected(self):
        self.capture(3, 2)
        before = self.path.read_bytes()
        self.assertEqual(self.capture(3, 2)["appended"], 0)
        with self.assertRaisesRegex(ValueError, "conflicting forecast"):
            self.capture(3, 4)
        self.assertEqual(self.path.read_bytes(), before)

    def test_no_backdated_or_post_tipoff_revision(self):
        with self.assertRaisesRegex(ValueError, "before tip-off"):
            self.capture(0, 2)

    def test_horizon_does_not_fill_gaps_with_late_information(self):
        self.capture(0.5, 2)
        entries = load_ledger(self.path)
        self.assertEqual(select_horizon(entries, "morning"), [])
        self.assertEqual(select_horizon(entries, "t_minus_60"), [])
        before = copy.deepcopy(entries)
        evaluate_ledger(entries, [dict(id="g", y=1)])
        self.assertEqual(entries, before)

    def test_schedule_correction_cannot_make_a_late_record_pregame(self):
        self.capture(0.5, 2)
        entries = load_ledger(self.path)
        corrected = {"g": (self.start - timedelta(hours=1)).isoformat()}
        self.assertEqual(latest_forecasts(entries, start_times=corrected), {})
        report = evaluate_ledger(entries, [dict(id="g", y=1)], start_times=corrected)
        self.assertEqual(report["distinct_settled_games"], 0)


if __name__ == "__main__":
    unittest.main()
