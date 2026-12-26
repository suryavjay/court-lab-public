"""Confidence adjustments preserve the pick and the full saved equation."""

import math
import unittest

import numpy as np

from model import possession as po
from model import possession_calibration as cal
from model import runtime


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.fit = dict(
            coefficients=dict(
                features=["rating"], labels=["Rating"], weights=[0.1], intercept=0.0
            ),
            calibration=dict(delta=0.01),
        )

    def test_boundaries_symmetry_monotonicity_and_preserved_winners(self):
        grid = np.linspace(0, 1, 10001)
        for delta in (-cal.LIMIT, 0.0, self.fit["calibration"]["delta"], cal.LIMIT):
            q = np.array([cal.adjust(p, delta) for p in grid])
            self.assertTrue(np.all(np.diff(q) > 0))
            np.testing.assert_allclose(q + q[::-1], 1, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(q >= 0.5, grid >= 0.5)
            outside = (grid <= 0.4) | (grid == 0.5) | (grid >= 0.6)
            np.testing.assert_array_equal(q[outside], grid[outside])
            np.testing.assert_array_equal(np.floor(q * 10), np.floor(grid * 10))
            self.assertAlmostEqual(cal.adjust(0.55, delta), 0.55 + delta)
        for p, d in [(-1, 0.01), (math.nan, 0.01), (0.56, 0.04), (0.38, math.nan)]:
            with self.assertRaises(ValueError):
                cal.adjust(p, d)

    def test_timestamps_and_dst(self):
        def eligible(day, stamp):
            return cal.eligible(dict(date=day, availability=dict(report_time=stamp)))

        self.assertTrue(eligible("2026-12-25", "2026-12-25T22:00:00Z"))
        self.assertTrue(eligible("2026-07-01", "2026-07-01T21:00:00Z"))
        self.assertTrue(eligible("2026-12-25", "2026-12-26T01:00:00Z"))
        for stamp in (
            None,
            "2026-12-25T21:59:59Z",
            "2026-12-24T23:00:00Z",
            "2026-12-25T18:00:00",
        ):
            self.assertFalse(eligible("2026-12-25", stamp))

    def test_close_game_estimate_shrinks_and_clips(self):
        # Only the first and second observations qualify. Both favorites won.
        sample = cal.estimate(np.array([1, 0, 0, 1]), np.array([0.55, 0.45, 0.5, 0.7]))
        self.assertEqual(sample["n"], 2)
        self.assertEqual(sample["correct"], 2)
        self.assertAlmostEqual(sample["delta"], 0.90 / (2 + cal.PRIOR_GAMES))
        high = cal.estimate(np.ones(1000), np.full(1000, 0.55))
        self.assertEqual(high["delta"], cal.LIMIT)

    def test_live_equation_is_reproducible_and_independent_of_odds(self):
        fit = self.fit
        coef = po.serving_coefficients(fit)
        self.assertEqual(coef["features"][-1], "calibration_logit_delta")
        for p in (0.0001, 0.40, 0.45, 0.5, 0.55, 0.60, 0.75, 0.9999):
            intercept = math.log(p / (1 - p))
            coef["intercept"] = fit["coefficients"]["intercept"] = intercept
            for hour in (21, 22):
                row = dict(
                    date="2026-12-25",
                    availability=dict(report_time=f"2026-12-25T{hour}:00:00Z"),
                )
                expected = cal.adjust(p, fit["calibration"]["delta"]) if hour == 22 else p
                for price in (0.0, 1.0):
                    projection = dict(x=[0.0] * len(fit["coefficients"]["features"]))
                    result = po._forecast(
                        dict(row, market_snapshots={"price": price}),
                        projection,
                        fit,
                        coef,
                        runtime.predict,
                    )
                    self.assertAlmostEqual(expected, result)
                    self.assertEqual(result, runtime.predict(projection["x"], coef))
                    self.assertAlmostEqual(projection["calibration"]["raw_p"], p)
                    self.assertEqual(result >= 0.5, p >= 0.5)
        self.assertEqual(self.fit["coefficients"]["features"], coef["features"][:-1])

    def test_prospective_uses_only_genuine_matched_results_and_stored_probabilities(
        self,
    ):
        def forecast(raw, p):
            detail = dict(calibration=dict(raw_p=raw))
            return dict(
                model_version=cal.VERSION,
                home="H",
                away="A",
                p=p,
                availability=dict(feature_context=dict(possession=detail)),
            )

        forecasts = dict(
            a=forecast(0.54, 0.55),
            b=forecast(0.73, 0.73),
            c=forecast(0.54, 0.55),
            d=forecast(0.54, 0.55),
            e=forecast(0.54, 0.55),
            f=dict(model_version=po.VERSION),
        )
        game = dict(status="final", home="H", away="A", y=1)
        results = dict(
            a=game, b=game, c=dict(game, status="live"), d=dict(game, home="B"), f=game
        )
        r = cal.prospective(forecasts, results)
        self.assertEqual(r["all_games"]["n"], 2)
        self.assertEqual(r["adjusted_games"]["n"], 1)
        self.assertAlmostEqual(r["adjusted_games"]["candidate"]["brier"], 0.45**2)
        self.assertAlmostEqual(r["adjusted_games"]["baseline"]["brier"], 0.46**2)
        self.assertEqual(r["all_games"]["changed_picks"], 0)
        self.assertEqual(cal.prospective(forecasts, {})["all_games"]["n"], 0)
