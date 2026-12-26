"""Verify dated rotation exposure, chronological selection and model export."""

import copy
import math
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from model import lineup


def player_games():
    """Ten 240-minute games, with five home-star and ten away-star appearances."""
    games = []
    for i in range(10):
        for team in ("HOM", "AWY"):
            game = dict(
                game_id=f"002-demo-{i:07}",
                game_date=date(2022, 1, 1) + timedelta(days=i),
                team_id=team,
            )
            active = team == "AWY" or i % 2 == 0
            if team == "HOM" and active:
                # Game Score = 29.7 per 36.
                games.append(
                    dict(
                        game,
                        player_name="Test Árc",
                        player_id="1",
                        min=36,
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
                )
            elif team == "AWY":
                # Game Score = 13 per 36, exactly the prior.
                games.append(
                    dict(
                        game,
                        player_name="Demo Tide",
                        player_id="2",
                        min=36,
                        pts=18,
                        fgm=7,
                        fga=15,
                        fta=4,
                        ftm=4,
                        oreb=0,
                        dreb=3,
                        ast=4,
                        stl=1,
                        blk=0,
                        pf=0,
                        tov=2,
                    )
                )
            for k in range(6):
                games.append(
                    dict(
                        game,
                        player_id=f"{team}-{k}",
                        player_name=f"Bench{k} {team}",
                        min=34 if active else 40,
                        pts=0,
                        fgm=0,
                        fga=0,
                        fta=0,
                        ftm=0,
                        oreb=0,
                        dreb=0,
                        ast=0,
                        stl=0,
                        blk=0,
                        pf=0,
                        tov=0,
                    )
                )
    frame = pd.DataFrame(games)
    frame.attrs["team_games"] = (
        frame[["team_id", "game_id", "game_date"]].drop_duplicates().to_dict("records")
    )
    return frame


def game():
    players = [
        dict(player_name="Arc, Test", team_id="HOM", status="Out", rotation_minutes=18.0),
        dict(player_name="Tide, Demo", team_id="AWY", status="Out", rotation_minutes=36.0),
        dict(
            player_name="AWY, Bench1", team_id="AWY", status="Probable", rotation_minutes=34.0
        ),
    ]
    return dict(
        date="2022-01-11",
        id="002-demo-010",
        season=2022,
        home="HOM",
        away="AWY",
        x=[4.0, 3.0, 2.0, 1.0, 0.0, 0.0, -18.0, 0.0, 0.0, -34.0],
        availability=dict(
            players=players, home=[18.0, 0.0, 0.0, 0.0], away=[36.0, 0.0, 0.0, 34.0]
        ),
    )


class RotationFeatures(unittest.TestCase):
    def test_vs_opponent_role_and_whole_rotation_equations(self):
        source = game()
        original = copy.deepcopy(source)
        (result,) = lineup.enrich([source], player_games())
        self.assertEqual(source, original)
        self.assertEqual(result["x"][:6], source["x"][:6])
        self.assertEqual(result["availability"]["home"], source["availability"]["home"])
        self.assertEqual(result["availability"]["away"], source["availability"]["away"])
        self.assertEqual(len(result["x"]), 11)
        star, opponent, bench = result["availability"]["players"]
        weight = ((29.7 + 13) / 2 - 9) / 4
        self.assertAlmostEqual(star["impact_weight"], weight)
        self.assertAlmostEqual(star["role_minutes"], 180 / 6)
        self.assertAlmostEqual(star["impact_units"], weight * 180 / 6)
        self.assertAlmostEqual(opponent["impact_units"], 360 / 11)
        self.assertAlmostEqual(bench["impact_units"], 0.25 * 340 / 11)
        # For team strength, DNPs count as zeros. For injuries the denominator
        # is appearances plus one, so the two sets of units differ.
        full = (18 * weight + 222 * 0.25) - (36 * 1.0 + 204 * 0.25)
        np.testing.assert_allclose(
            result["x"][6:], [30 * weight - 360 / 11, 0.0, 0.0, -0.25 * 340 / 11, full]
        )
        (swapped,) = lineup.enrich([dict(source, home="AWY", away="HOM")], player_games())
        np.testing.assert_allclose(swapped["x"][6:], -np.array(result["x"][6:]))

    def test_same_day_and_later_games_cannot_change_prior_features(self):
        frame = player_games()
        before = lineup.enrich([game()], frame)
        additions = []
        for i in (10, 11):
            games = frame[frame.game_date == date(2022, 1, 1)].copy()
            games["game_date"] = date(2022, 1, 1) + timedelta(days=i)
            games["game_id"] = f"002-demo-{i:07}"
            games["pts"] = 85.0
            games["min"] = 48.0
            additions.append(games)
        combined = pd.concat([*additions, frame], ignore_index=True)
        combined.attrs["team_games"] = (
            combined[["team_id", "game_id", "game_date"]].drop_duplicates().to_dict("records")
        )
        self.assertEqual(before, lineup.enrich([game()], combined))

    def test_incomplete_rotations_cannot_silently_become_healthy(self):
        self.assertEqual(lineup.enrich([], []), [])
        frame = player_games()
        with self.assertRaisesRegex(ValueError, "fewer_than_ten_prior_team_games"):
            lineup.enrich([dict(game(), date="2022-01-10")], frame)
        with self.assertRaisesRegex(ValueError, "missing_historical_player_game"):
            lineup.enrich([game()], frame[frame.game_date != date(2022, 1, 2)])
        with self.assertRaisesRegex(ValueError, "invalid_historical_minutes"):
            lineup.enrich([game()], frame[frame.player_id != "AWY-0"])

    def test_missing_player_rate_preserves_exposure_without_guessing(self):
        row = game()
        row["availability"]["players"] = [
            dict(
                player_name="Unknown", team_id="HOM", status="Doubtful", rotation_minutes=10.0
            ),
            dict(player_name="Newcomer", team_id="AWY", status="Out", rotation_minutes=0.0),
        ]
        (result,) = lineup.enrich([row], player_games())
        self.assertEqual(result["x"][6:10], [0.0, 10.0, 0.0, 0.0])
        self.assertEqual(result["availability"]["players"][0]["impact_weight"], 1.0)


class LineupStudy(unittest.TestCase):
    def test_promote_only_replaces_eligible_availability_coefficients(self):
        base = dict(
            version="3.0.0",
            selected="adjusted_team",
            coefficients={"team": True},
            selected_config={},
            injury=dict(enabled=True, coefficients={"old": True}, report={"historical": True}),
        )
        cutoff = date(2026, 12, 25)
        with patch.object(lineup, "study") as fit:
            disabled = copy.deepcopy(base)
            disabled["injury"]["enabled"] = False
            lineup.promote(disabled, [], [], cutoff)
            lineup.promote(dict(base, selected="legacy_team"), [], [], cutoff)
            fit.assert_not_called()
            for accepted in (False, True):
                artifact = copy.deepcopy(base)
                fit.return_value = dict(
                    coefficients={"new": True}, report={"accepted": accepted}
                )
                lineup.promote(artifact, [], [], cutoff)
                self.assertEqual(
                    artifact["version"], lineup.VERSION.split("-")[0] if accepted else "3.0.0"
                )
                self.assertEqual(artifact["coefficients"], base["coefficients"])
                injury = artifact["injury"]
                self.assertEqual(
                    injury["coefficients"], {"new": True} if accepted else {"old": True}
                )
                self.assertTrue(injury["report"]["historical"])
                self.assertEqual(injury["report"]["lineup"]["accepted"], accepted)

    def test_export_works_with_nonconstant_status_and_rotation_inputs(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(80, 11)) * np.arange(1, 12) + 4.0
        rows = [dict(x=list(v), y=j % 2) for j, v in enumerate(x)]
        selected = list(range(2, 11))
        fitted = lineup.im._fit(rows, selected, 0.1)
        team = dict(features=list(lineup.im.FEATURES[:6]), labels=list(lineup.im.LABELS[:6]))
        weights = lineup.export(fitted, selected, team)
        z = np.sum(x * np.array(weights["weights"]), axis=1) + weights["intercept"]
        np.testing.assert_allclose(
            1 / (1 + np.exp(-z)), lineup.im._predict(fitted, rows), rtol=1e-12
        )

    def test_only_development_can_promote_and_export_matches_fitted_model(self):
        # The rotation feature alone separates the synthetic outcomes, while
        # all matched team and status inputs are identical.
        frame = player_games()
        rows = []
        for year in range(2022, 2027):
            for i in range(6):
                home, away = ("HOM", "AWY") if i % 2 else ("AWY", "HOM")
                rows.append(
                    dict(
                        game(),
                        id=f"{year}-{i}",
                        season=year,
                        y=i % 2,
                        date=f"{year}-03-{i + 1:02}",
                        home=home,
                        away=away,
                        x=[0.0] * 10,
                        availability=dict(players=[]),
                    )
                )
        config = dict(
            indices=[2, 3, 4, 5], history=dict(training_years=6, training_half_life=2)
        )
        team = dict(features=list(lineup.im.FEATURES[:6]), labels=list(lineup.im.LABELS[:6]))

        def fit(archive):
            return lineup.study(archive, frame, team, config, "2026-03-06", repetitions=8)

        model = fit(rows)
        report = model["report"]
        self.assertTrue(report["accepted"])
        self.assertEqual(report["production_training"]["end"], "2026-03-05")
        self.assertEqual(report["development"]["metrics"]["production"]["n"], 12)
        self.assertEqual(report["development"]["metrics"]["minutes"]["n"], 12)
        flipped = [dict(r, y=1 - r["y"]) if r["season"] == 2026 else r for r in rows]
        other = fit(flipped)["report"]
        self.assertEqual(other["development"], report["development"])
        self.assertEqual(other["accepted"], report["accepted"])
        self.assertEqual(other["selected_c"], report["selected_c"])
        self.assertNotEqual(
            other["reused_holdout"]["metrics"], report["reused_holdout"]["metrics"]
        )

        training = lineup.enrich(rows[:-1], frame)
        indices = list(range(2, 11))
        clf = lineup.im._fit(training, indices, report["selected_c"], 730.5)
        c = model["coefficients"]
        self.assertEqual(c["features"][6:], lineup.FEATURES)
        self.assertEqual(len(c["weights"]), 11)
        self.assertEqual(c["weights"][:2], [0.0, 0.0])
        probes = lineup.enrich([game(), dict(game(), home="AWY", away="HOM")], frame)

        def predict(r):
            z = c["intercept"] + math.fsum(a * b for a, b in zip(c["weights"], r["x"]))
            return 1 / (1 + math.exp(-z))

        np.testing.assert_allclose(
            [predict(r) for r in probes], lineup.im._predict(clf, probes), atol=1e-12
        )
        # Mirror the two rotations so that the production difference is
        # exactly zero even after changing which team plays at home.
        away = frame[frame.team_id == "AWY"]
        home = away.assign(team_id="HOM", player_id="mirror-" + away.player_id)
        identical = pd.concat([home, away], ignore_index=True)
        identical.attrs["team_games"] = frame.attrs["team_games"]
        self.assertTrue(all(r["x"][-1] == 0 for r in lineup.enrich(rows, identical)))
        no_signal = lineup.study(rows, identical, team, config, "2026-03-06", repetitions=8)
        self.assertFalse(no_signal["report"]["accepted"])


if __name__ == "__main__":
    unittest.main()
