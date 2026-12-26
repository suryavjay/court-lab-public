"""Availability joins must not leak actual participation or later reports."""

import copy
import json
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from model import injury_model as injury

HOME, AWAY = "HOM", "AWY"


def fixture():
    rows, reports, players = [], [], []
    rng = np.random.default_rng(18)
    for season in range(2022, 2027):
        for game in range(30):
            day = (date(season, 1, 1) + timedelta(days=game)).isoformat()
            game_id = f"002-demo-{season}{game:04}"
            rows.append(
                dict(
                    id=game_id,
                    season=season,
                    date=day,
                    home=HOME,
                    away=AWAY,
                    start_time=f"{day}T23:00:00Z",
                    x=rng.normal(size=6).tolist(),
                    y=game % 2,
                    elo_p=0.6,
                )
            )
            entries = []
            for team in (HOME, AWAY):
                # Complete team minutes; the target player sometimes has a DNP.
                target_minutes = 20.0 if game % 5 else 0.0
                for player in range(10):
                    if player == 0 and not target_minutes:
                        continue
                    minutes = target_minutes if player == 0 else (240 - target_minutes) / 9
                    players.append(
                        dict(
                            season=season,
                            game_id=game_id,
                            team_id=team,
                            player_id=f"{team}-{player}",
                            player_name=f"Player{player} {team}",
                            game_date=day,
                            min=minutes,
                        )
                    )
                status = injury.STATUSES[game % 4] if team == HOME else "Available"
                entries.append(
                    dict(
                        game_date=day,
                        matchup=f"{AWAY}@{HOME}",
                        team_id=team,
                        player_name=f"{team}, Player0",
                        status=status,
                        coverage="submitted",
                        reason="Injury/Illness",
                    )
                )
            reports.append(
                dict(
                    report_time=f"{day}T22:00:00Z",
                    source_url=f"Injury-Report_{day}_05PM.pdf",
                    rows=entries,
                    warnings=[],
                )
            )
    player_frame = pd.DataFrame(players)
    player_frame.attrs["team_games"] = (
        player_frame[["team_id", "game_id", "game_date"]].drop_duplicates().to_dict("records")
    )
    return rows, reports, player_frame


class AvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.reports, self.players = fixture()
        self.row = self.rows[12]

    def test_unicode_suffix_and_last_first_identity(self):
        self.assertEqual(
            injury.canonical_name("Árc, Test Jr."), injury.canonical_name("Test Arc")
        )
        self.assertEqual(
            injury.canonical_name("Sample, P.J."), injury.canonical_name("PJ Sample")
        )

    def test_previous_ten_counts_dnps_as_zero_and_statuses_separately(self):
        matched, _ = injury.make_availability_rows([self.row], self.reports, self.players)
        self.assertEqual(len(matched), 1)
        # Previous ten games contain eight 20-minute appearances and two DNPs.
        self.assertEqual(matched[0]["x"][6:], [16.0, 0.0, 0.0, 0.0])
        self.assertLess(matched[0]["availability"]["report_time"], self.row["start_time"])

    def test_same_day_and_future_minutes_cannot_change_features(self):
        before, _ = injury.make_availability_rows([self.row], self.reports, self.players)
        modified = self.players.copy()
        modified.loc[modified.game_date >= self.row["date"], "min"] = 300
        after, _ = injury.make_availability_rows([self.row], self.reports, modified)
        self.assertEqual(before[0]["x"], after[0]["x"])

    def test_at_tipoff_report_is_excluded_and_ambiguous_time_is_not_inferred(self):
        report = copy.deepcopy(self.reports[12])
        report["report_time"] = self.row["start_time"]
        matched, coverage = injury.make_availability_rows([self.row], [report], self.players)
        self.assertFalse(matched)
        self.assertEqual(
            coverage["excluded_reasons"], {"missing_same_day_pre_tipoff_report": 1}
        )
        row = dict(self.row, start_time=None, game_time_et="07:00ET")
        _, coverage = injury.make_availability_rows([row], self.reports, self.players)
        self.assertEqual(coverage["excluded_reasons"], {"missing_verified_tipoff": 1})

    def test_unknown_name_and_unsubmitted_team_are_never_healthy_zeros(self):
        reports = copy.deepcopy(self.reports)
        reports[12]["rows"][0]["player_name"] = "Unknown, Someone"
        matched, coverage = injury.make_availability_rows([self.row], reports, self.players)
        self.assertFalse(matched)
        self.assertIn("unmatched_or_ambiguous_player", coverage["excluded_reasons"])
        reports = copy.deepcopy(self.reports)
        reports[12]["rows"][1]["coverage"] = "not_yet_submitted"
        matched, coverage = injury.make_availability_rows([self.row], reports, self.players)
        self.assertFalse(matched)
        self.assertIn("team_report_not_submitted_or_unavailable", coverage["excluded_reasons"])

    def test_identified_new_player_is_zero_recent_exposure_only(self):
        reports = copy.deepcopy(self.reports)
        reports[12]["rows"][0]["player_name"] = "Arrival, New"
        players = self.players.copy()
        players.attrs["player_names"] = [{"player_id": "new-id", "name": "New Arrival"}]
        matched, _ = injury.make_availability_rows([self.row], reports, players)
        self.assertEqual(matched[0]["x"][6:], [0.0, 0.0, 0.0, 0.0])

    def test_newer_missing_game_does_not_resurrect_an_older_report(self):
        reports = copy.deepcopy(self.reports)
        reports.append(
            dict(
                report_time=f"{self.row['date']}T22:30:00Z",
                source_url="newer",
                rows=[],
                warnings=[],
            )
        )
        matched, coverage = injury.make_availability_rows([self.row], reports, self.players)
        self.assertFalse(matched)
        self.assertIn("team_report_not_submitted_or_unavailable", coverage["excluded_reasons"])

    def test_incomplete_history_is_explicitly_excluded(self):
        players = self.players.copy()
        players = players[
            ~((players.game_date == self.rows[5]["date"]) & (players.player_id == f"{HOME}-1"))
        ]
        matched, coverage = injury.make_availability_rows([self.row], self.reports, players)
        self.assertFalse(matched)
        self.assertIn("invalid_historical_minutes", coverage["excluded_reasons"])

    def test_completely_missing_player_game_cannot_shorten_lookback(self):
        players = self.players[self.players.game_date != self.rows[5]["date"]].copy()
        matched, coverage = injury.make_availability_rows([self.row], self.reports, players)
        self.assertFalse(matched)
        self.assertIn("missing_historical_player_game", coverage["excluded_reasons"])


class InjuryStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.reports, cls.players = fixture()
        cls.result = injury.run_injury_study(
            cls.rows, cls.reports, cls.players, bootstrap_repetitions=32
        )

    def test_matched_samples_and_chronological_fits(self):
        self.assertEqual(self.result["status"], "completed")
        report = self.result["report"]
        for fold in report["development"]["folds"] + [report["holdout"]]:
            self.assertLess(fold["inner_training"]["end"], fold["inner_validation"]["start"])
            self.assertLess(fold["refit_training"]["end"], fold["test"]["start"])
            self.assertEqual(
                fold["candidates"]["baseline"]["metrics"]["n"],
                fold["candidates"]["injury"]["metrics"]["n"],
            )
        json.dumps(report, allow_nan=False)

    def test_ten_input_model_export_parity(self):
        x = np.asarray([row["x"] for row in self.result["test_rows"]])
        for name, model in self.result["models"].items():
            coefficients = self.result["coefficients"][name]
            self.assertEqual(len(coefficients["weights"]), 10)
            z = x @ np.asarray(coefficients["weights"]) + coefficients["intercept"]
            np.testing.assert_allclose(
                1 / (1 + np.exp(-z)), model.predict_proba(x)[:, 1], atol=1e-12
            )

    def test_holdout_outcomes_do_not_select_adoption_or_fit(self):
        modified = copy.deepcopy(self.rows)
        for row in modified:
            if row["season"] == 2026:
                row["y"] = 1 - row["y"]
        result = injury.run_injury_study(
            modified, self.reports, self.players, bootstrap_repetitions=32
        )
        self.assertEqual(result["selected"], self.result["selected"])
        self.assertEqual(result["coefficients"], self.result["coefficients"])
        self.assertEqual(result["report"]["development"], self.result["report"]["development"])

    def test_missing_archive_returns_coverage_failure_without_fake_fit(self):
        result = injury.run_injury_study(self.rows, [], self.players, bootstrap_repetitions=32)
        self.assertEqual(result["status"], "insufficient_coverage")
        self.assertEqual(result["models"], {})
        self.assertEqual(result["selected"], "baseline")

    def test_exploratory_snapshots_do_not_change_historical_protocol(self):
        exploratory = copy.deepcopy(self.reports)
        for report in exploratory:
            report["source_url"] = report["source_url"].replace("_05PM.pdf", "_10AM.pdf")
            report["report_time"] = report["report_time"].replace("T22:00:", "T22:30:")
        self.assertEqual(
            injury.historical_afternoon_reports(self.reports + exploratory), self.reports
        )


if __name__ == "__main__":
    unittest.main()
