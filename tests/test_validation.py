"""Validation safeguards: chronology, holdout isolation, and serving parity."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from model import validation


def synthetic_rows():
    rng = np.random.default_rng(104)
    rows = []
    for season in range(2018, 2027):
        for game in range(32):
            elo = rng.normal(0, 100)
            x = [
                elo,
                elo / 20 + rng.normal(),
                elo / 15 + rng.normal(),
                int(rng.integers(-3, 4)),
                game % 3 == 0,
                game % 4 == 0,
            ]
            # Alternate outcomes guarantee both classes in every chronological
            # season even in this intentionally small deterministic fixture.
            rows.append(
                dict(
                    id=f"{season}-{game}",
                    season=season,
                    date=f"{season}-01-{game // 2 + 1:02}",
                    x=x,
                    y=game % 2,
                    elo_p=float(1 / (1 + np.exp(-(elo + 65) / 170))),
                )
            )
    return rows


class ChronologicalValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic_rows()
        cls.result = validation.run_validation(cls.rows, bootstrap_repetitions=64)

    def test_every_fit_precedes_its_prediction_season(self):
        report = self.result["report"]
        self.assertEqual(
            [f["test_season"] for f in report["development"]["folds"]], [2022, 2023, 2024, 2025]
        )
        for fold in report["development"]["folds"] + [report["holdout"]]:
            self.assertLess(fold["inner_training"]["end"], fold["inner_validation"]["start"])
            self.assertLess(fold["refit_training"]["end"], fold["test"]["start"])
            self.assertEqual(
                fold["inner_validation"]["seasons"], [fold["test"]["seasons"][0] - 1]
            )
            self.assertEqual(
                fold["refit_training"]["n"],
                fold["inner_training"]["n"] + fold["inner_validation"]["n"],
            )

    def test_invalid_date_overlap_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        next(r for r in rows if r["season"] == 2021)["date"] = "2022-02-01"
        with self.assertRaisesRegex(ValueError, "overlap outer test"):
            validation.chronological_split(rows, 2022)

    def test_changed_holdout_cannot_change_model_or_development(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row["season"] == 2026:
                row["y"] = 1 - row["y"]
                row["x"][0] += 1000
        actual_fit = validation._fit
        fit_seasons = []

        def recording_fit(training, indices, c):
            fit_seasons.append(max(r["season"] for r in training))
            return actual_fit(training, indices, c)

        with patch.object(validation, "_fit", side_effect=recording_fit):
            changed = validation.run_validation(rows, bootstrap_repetitions=64)
        self.assertLessEqual(max(fit_seasons), 2025)
        self.assertEqual(changed["coefficients"], self.result["coefficients"])
        self.assertEqual(changed["report"]["selected_c"], self.result["report"]["selected_c"])
        self.assertEqual(changed["report"]["development"], self.result["report"]["development"])
        self.assertEqual(changed["report"]["overlap"], self.result["report"]["overlap"])

    def test_serving_export_matches_each_mask(self):
        training = [r for r in self.rows if r["season"] <= 2025]
        x = np.asarray([r["x"] for r in self.rows if r["season"] == 2026], dtype=float)
        for name, indices in validation.FEATURE_GROUPS.items():
            with self.subTest(name=name):
                model = validation._fit(training, indices, 0.1)
                exported = validation.export_coefficients(model, indices)
                self.assertEqual(len(exported["weights"]), 6)
                omitted = set(range(6)) - set(indices)
                self.assertTrue(all(exported["weights"][i] == 0 for i in omitted))
                z = x @ np.asarray(exported["weights"]) + exported["intercept"]
                np.testing.assert_allclose(
                    1 / (1 + np.exp(-z)), model.predict_proba(x)[:, 1], atol=1e-12
                )

    def test_report_serializes_without_mutating_rows(self):
        self.assertTrue(all("p" not in row for row in self.rows))
        json.dumps(self.result["report"], allow_nan=False)
        self.assertIn("reused", self.result["report"]["holdout"]["status"].lower())
        self.assertEqual(len(self.result["test_rows"]), 32)
        for candidate in self.result["report"]["development"]["candidates"].values():
            self.assertEqual(sum(b["n"] for b in candidate["metrics"]["calibration"]), 128)

    def test_prespecified_simplicity_rule(self):
        scores = {name: 0.601 for name in validation.FEATURE_GROUPS}
        scores["full"] = 0.6
        scores["season+schedule"] = 0.6005
        self.assertEqual(validation.select_candidate(scores), "season+schedule")
        scores["full"] = 0.59
        self.assertEqual(validation.select_candidate(scores), "full")

    def test_calibration_boundaries_do_not_double_count(self):
        bins = validation.calibration([0, 1, 0, 1], [0.1, 0.2, 0.9, 1.0])
        self.assertEqual(sum(b["n"] for b in bins), 4)
        self.assertEqual([b["n"] for b in bins], [1, 1, 2])


class PairedBootstrapTests(unittest.TestCase):
    def test_seed_reproduces_interval_and_self_comparison_is_zero(self):
        rows = synthetic_rows()[:32]
        p = np.linspace(0.25, 0.8, len(rows))
        reference = np.repeat(0.6, len(rows))
        first = validation.paired_day_bootstrap(rows, p, reference, repetitions=256, seed=7)
        self.assertEqual(
            first, validation.paired_day_bootstrap(rows, p, reference, repetitions=256, seed=7)
        )
        identical = validation.paired_day_bootstrap(rows, p, p, repetitions=256, seed=7)
        self.assertEqual(
            (identical["log_loss_difference"], identical["low"], identical["high"]),
            (0.0, 0.0, 0.0),
        )
        self.assertEqual(first["blocks"], 16)

    def test_whole_day_blocks_preserve_a_single_days_game_average(self):
        rows = [dict(date="2026-01-01", y=1)] * 3
        result = validation.paired_day_bootstrap(
            rows, [0.9, 0.7, 0.2], [0.5, 0.5, 0.5], repetitions=32
        )
        self.assertAlmostEqual(result["low"], result["log_loss_difference"])
        self.assertAlmostEqual(result["high"], result["log_loss_difference"])


if __name__ == "__main__":
    unittest.main()
