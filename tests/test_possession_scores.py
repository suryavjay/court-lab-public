import copy
import json
import math
import unittest
from statistics import NormalDist

import pandas as pd

from model.possession_scores import build_context, project


def game(game_id, day, home="H", away="A", score=None, b2b=(0, 0)):
    row = dict(id=game_id, date=day, home=home, away=away, x=[0.0, 0.0, 0.0, 0.0, *b2b])
    if score is not None:
        row.update(home_score=score[0], away_score=score[1])
    return row


def logs_for(rows, possessions=100.0, pace=100.0):
    return pd.DataFrame(
        [
            dict(game_id=row["id"], team_id=row[side], poss=possessions, pace=pace)
            for row in rows
            for side in ("home", "away")
        ],
        columns=["game_id", "team_id", "poss", "pace"],
    )


class PossessionScoresTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            game("1", "2025-11-01", score=(125, 100)),
            game("2", "2025-11-02", "B", "H", (102, 104)),
            game("3", "2025-11-02", "A", "C", (100, 115)),
        ]
        self.query = game("4", "2025-11-03")
        self.logs = logs_for(self.history)
        self.context = build_context(self.history, self.logs, [self.query])

    def test_day_boundary_and_future_observations_are_excluded(self):
        before = copy.deepcopy(self.history)
        changed = copy.deepcopy(self.history)
        changed[1].update(home_score=180, away_score=70)
        logs = self.logs.copy()
        logs.loc[logs.game_id == "2", "pace"] = 130
        after = build_context(changed[::-1], logs, [self.query])
        for key in ("1", "2", "3"):
            self.assertEqual(after[key], self.context[key])
        for field in (
            "rating_diff",
            "pace",
            "league_rating",
            "base_total",
            "margin_sd",
            "total_sd",
        ):
            self.assertNotEqual(after["4"][field], self.context["4"][field])
        self.assertEqual([after[k]["sample_games"] for k in ("1", "2", "3", "4")], [0, 1, 1, 3])
        self.assertEqual(before, self.history)

    def test_query_scores_are_ignored_and_output_is_serializable(self):
        query = dict(self.query, home_score=140, away_score=80)
        tomorrow = game("5", "2025-11-04")
        a = build_context(self.history, self.logs, [query, tomorrow])
        b = build_context(self.history, self.logs, [self.query, tomorrow])
        self.assertEqual(a, b)
        self.assertEqual(a["5"]["sample_games"], 3)
        json.dumps([a, project(a["5"], 0.62)], allow_nan=False)

    def test_adjusted_margin_cap_and_home_rest_terms(self):
        query = game("t", "2025-11-02")
        discount = 2 ** (-1 / 65)
        for score, b2b, adjusted in [
            ((105, 100), (0, 0), 2.0),
            ((105, 100), (1, 0), 3.5),
            ((105, 100), (0, 1), 0.5),
            ((175, 102), (0, 0), 20.0),
            ((100, 170), (0, 0), -20.0),
        ]:
            with self.subTest(score=score, b2b=b2b):
                prior = [game("g", "2025-11-01", score=score, b2b=b2b)]
                ctx = build_context(prior, logs_for(prior), [query])
                self.assertAlmostEqual(
                    ctx["t"]["rating_diff"],
                    2 * adjusted * discount / (12 + 2 * discount),
                )

    def test_season_prior_uses_only_observed_continuity(self):
        query = game("t", "2026-11-01")
        old = self.history[:1]
        for share, carry in [(None, 0.6), (1.0, 0.8), (0.0, 0.2)]:
            next_game = dict(query, home_continuity=share, away_continuity=share)
            ctx = build_context(old, self.logs, [next_game])["t"]
            self.assertAlmostEqual(ctx["rating_diff"], carry * 40 / 14)

    def test_regulation_pace_and_extra_possessions_are_separate(self):
        prior = self.history[:1]
        logs = logs_for(prior, possessions=110.0, pace=100.0)
        opened = build_context(prior, logs, [self.query])["4"]
        self.assertAlmostEqual(opened["pace"], 100.0)
        self.assertGreater(opened["possessions"], opened["pace"])
        self.assertAlmostEqual(opened["league_rating"], 100 * (5500 + 112.5) / 5110)
        self.assertGreater(opened["home_offense"], opened["away_offense"])
        self.assertLess(opened["home_defense"], opened["away_defense"])
        self.assertEqual(self.context["1"]["base_total"], 220.0)

    def test_score_distribution_has_exact_requested_win_probability(self):
        ctx = self.context["4"]
        for p in (0.001, 0.32, 0.5, 0.81, 0.999):
            result = project(ctx, p)
            self.assertAlmostEqual(
                NormalDist(result["margin"], result["margin_sd"]).cdf(0), 1 - p
            )
            self.assertAlmostEqual(
                result["home_score"] - result["away_score"], result["margin"]
            )
            self.assertAlmostEqual(result["home_score"] + result["away_score"], result["total"])
            self.assertEqual(result["interval_level"], 0.8)
            for field in ("total", "margin"):
                dist = NormalDist(result[field], result[field + "_sd"])
                lower, upper = result[field + "_interval"]
                self.assertAlmostEqual(dist.cdf(upper) - dist.cdf(lower), 0.8)
            self.assertAlmostEqual(project(ctx, 1 - p)["away_score"], result["home_score"])

    def test_player_deltas_affect_total_without_counting_margin_twice(self):
        ctx = self.context["4"]
        before = project(ctx, 0.55)
        after = project(ctx, 0.55, home_delta=-3.5, away_delta=1.5)
        self.assertAlmostEqual(after["total"] - before["total"], -2 * ctx["possessions"] / 100)
        self.assertEqual(after["margin"], before["margin"])
        self.assertEqual(after["p"], before["p"])

    def test_rejects_duplicate_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_context(self.history, self.logs, self.history[:1])
        with self.assertRaises(ValueError):
            build_context(self.history, pd.concat([self.logs, self.logs.iloc[:1]]))
        with self.assertRaises(ValueError):
            build_context(self.history, self.logs.iloc[:-1])
        with self.assertRaises(ValueError):
            build_context(self.history, self.logs.assign(poss=0))
        for p in (0, 1, math.nan):
            with self.assertRaises(ValueError):
                project(self.context["1"], p)
        with self.assertRaises(ValueError):
            project(self.context["1"], 0.6, home_delta=math.inf)


if __name__ == "__main__":
    unittest.main()
