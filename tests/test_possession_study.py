"""The promotion gate, standardized equation and board-safe pregame projections."""

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd

from model import possession as po
from model import possession_study as study
from model import runtime


class PossessionStudyTests(unittest.TestCase):
    def test_promotion_checks_both_accuracy_and_probability_quality(self):
        base = dict(n=20, correct=10, log_loss=0.65, brier=0.22)
        good = dict(n=20, correct=12, log_loss=0.64, brier=0.21)
        self.assertTrue(study.clears(base, good, 0.002))
        for changed in (
            dict(correct=10),
            dict(log_loss=0.649),
            dict(brier=0.22),
            dict(n=19),
        ):
            self.assertFalse(study.clears(base, dict(good, **changed), 0.002))

    def test_selection_rejects_a_worse_probability_score_and_ignores_other_samples(
        self,
    ):
        base = dict(n=20, correct=10, log_loss=0.65, brier=0.22)
        options = [
            dict(share=0.20, metrics=dict(base, correct=18, log_loss=0.649, brier=0.18)),
            dict(share=0.10, metrics=dict(base, correct=14, log_loss=0.64, brier=0.20)),
            dict(share=0.05, metrics=dict(base, correct=11, log_loss=0.63, brier=0.20)),
        ]
        self.assertEqual(study.choose(base, options)["share"], 0.10)
        options[0]["later"] = dict(accuracy=1.0)
        self.assertEqual(study.choose(base, options)["share"], 0.10)

    def test_frozen_equation_reproduces_each_constrained_design(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(120, 16))
        y = rng.integers(2, size=120)
        team = dict(features=["q" + str(i) for i in range(6)], labels=["q"] * 6)
        for name in study.DESIGNS:
            spec = (name, 0.2)
            xx = study._transform(x, spec)
            model = study._fit(xx, y, np.arange(len(x)), np.arange(100), 1.0)
            coeffs = study._export(spec, model, team)
            actual = [runtime.predict(a, coeffs) for a in x]
            np.testing.assert_allclose(actual, study._predict(model, xx), atol=1e-13)
            self.assertEqual(len(set(coeffs["weights"][13:])), 1)
            self.assertNotEqual(coeffs["weights"][-1], 0)

    def test_live_counterfactual_reallocates_and_does_not_read_market_fields(self):
        # Two ten-game rotations, one high-usage player out.
        history = []
        for k in range(10):
            for team, opp in [("A", "B"), ("B", "A")]:
                for j in range(6):
                    history.append(
                        dict(
                            game_id=f"002-demo-{100 + k}",
                            player_id=f"{team}{j}",
                            team_id=team,
                            opp_team_id=opp,
                            game_date=f"2026-12-{k + 1:02}",
                            player_name=f"Player {team}{j}",
                            min=40,
                            pts=20,
                            fgm=7,
                            fga=16,
                            fg3m=2,
                            fg3a=8,
                            ftm=4,
                            fta=5,
                            tov=2,
                            blk=1,
                            stl=1,
                            oreb=1,
                            dreb=3,
                            ast=3,
                            pf=2,
                            usg_pct=0.38 if j == 0 else 0.164,
                            poss=78,
                        )
                    )
        players = pd.DataFrame(history)
        players.attrs["team_games"] = (
            players[["game_id", "team_id", "game_date"]].drop_duplicates().to_dict("records")
        )
        absence = dict(team_id="A", player_name="A0, Player", status="Out", impact_units=80.0)
        row = dict(
            id="002-demo-999",
            home="A",
            away="B",
            date="2026-12-25",
            season=2027,
            x=[0.0] * 6 + [80.0] + [0.0] * 4,
            availability=dict(players=[absence]),
        )
        original = deepcopy(row)
        fit = dict(
            cutoff=row["date"],
            roles=dict(season=2027, version=1, estimator=None, features=po.roles.FEATURES),
            share=0.1,
            rate_center=0.0,
            coefficients=dict(
                intercept=0.1,
                weights=[0.0] * 6 + [-0.004] + [0.0] * 4 + [3.0, 0.0, 0.01, 0.01, 0.01],
            ),
        )

        def predict(game):
            return po.project(
                [game],
                [],
                pd.DataFrame(columns=["game_id", "team_id", "poss", "pace"]),
                players,
                fit,
                runtime.predict,
            )[0]

        out = predict(row)
        self.assertEqual(original, row)
        other = predict(dict(row, market_snapshots={"price": 0.99}, home_score=999))
        self.assertEqual(out["x"], other["x"])
        meta = out["availability"]["possession"]
        self.assertEqual(meta, other["availability"]["possession"])
        restored = predict(dict(row, x=[0.0] * 11, availability=dict(players=[])))
        self.assertAlmostEqual(
            meta["scenarios"]["A0, Player"],
            restored["availability"]["possession"]["score"]["p"],
        )
        self.assertGreater(meta["scenarios"]["A0, Player"], meta["score"]["p"])
        for side in meta["teams"].values():
            self.assertAlmostEqual(sum(p["poss"] for p in side["players"]), 100.0)
            self.assertAlmostEqual(
                sum(p["points_per_100"] for p in side["players"]),
                side["points_per_100"],
            )
        self.assertNotIn("Player A0", [p["name"] for p in meta["teams"]["home"]["players"]])
        with self.assertRaises(ValueError):
            predict(dict(row, date="2026-12-24"))
