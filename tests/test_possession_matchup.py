import json
import math
import unittest
from datetime import date, timedelta

import pandas as pd

from model.possession_matchup import PossessionMatchup


def roles():
    return [
        dict(
            player_id=str(i),
            name=f"Player {i}",
            usage=0.20,
            projected_usage=0.20,
            minutes=24.0,
            avg=24.0,
            poss=10.0,
            ts=0.57,
            tov_rate=0.12,
            three_rate=0.38,
            ft_rate=0.24,
            blk_rate=0.01,
            stl_rate=0.016,
            oreb_rate=0.022,
            dreb_rate=0.073,
        )
        for i in range(10)
    ]


def box(day, pid, opp="defender", **overrides):
    return {
        **dict(
            game_date=date(2025, 1, 1) + timedelta(days=day),
            game_id=f"002-demo-{day:07}",
            player_id=str(pid),
            opp_team_id=opp,
            poss=52,
            fgm=5,
            fga=10,
            fg3m=1,
            fg3a=3,
            fta=3,
            tov=2,
            oreb=1,
            usg_pct=0.2,
            pts=14,
        ),
        **overrides,
    }


class TestPossessionMatchup(unittest.TestCase):
    def test_accounting_and_role_sensitivity(self):
        model = PossessionMatchup(pd.DataFrame())
        offense, defense = roles(), roles()
        offense.append(dict(player_id="inactive", poss=0, status="Out"))
        normal = model.project("2025-01-01", "h", "a", offense, defense)
        self.assertEqual(len(normal["players"]), 10)
        self.assertAlmostEqual(normal["points_per_100"], 100 * 1.14 * 0.88 * 1.11)
        self.assertAlmostEqual(normal["workload_adjustment"], 0.0)
        self.assertAlmostEqual(normal["matchup_adjustment"], 0.0)
        # Same number of opponent minutes, more shot-blocking on the floor.
        defense[0].update(minutes=36.0, blk_rate=0.08)
        defense[1].update(minutes=12.0)
        offense[0]["three_rate"] = 1.0
        offense[1]["three_rate"] = 0.0
        changed = model.project("2025-01-01", "h", "a", offense, defense)
        self.assertAlmostEqual(changed["players"][0]["matchup_adjustment"], 0.0)
        self.assertLess(changed["players"][1]["matchup_adjustment"], 0.0)
        self.assertLess(changed["points_per_100"], normal["points_per_100"])
        for spec in changed["players"] + [changed]:
            self.assertAlmostEqual(
                spec["base_points_per_100"]
                + spec["workload_adjustment"]
                + spec["matchup_adjustment"],
                spec["points_per_100"],
            )
        self.assertAlmostEqual(
            sum(p["points_per_100"] for p in changed["players"]),
            changed["points_per_100"],
        )
        json.dumps(changed, allow_nan=False)

    def test_two_vs_three_defense_and_strictly_prior_logs(self):
        prior = [box(i, "a", fg3m=0, fgm=6) for i in range(35)]
        prior += [box(i, "b", "other", fg3m=2, fgm=5) for i in range(35)]
        future = [box(i, "a", fg3m=3, fgm=6, pts=40) for i in range(35, 70)]
        # Repeat after adding the entire same-day and later calendar.
        offense = roles()
        offense[0].update(three_rate=1.0)
        offense[1].update(three_rate=0.0)
        for group in (prior, prior + future):
            model = PossessionMatchup(pd.DataFrame(group))
            tested = model.project("2025-02-05", "h", "defender", offense, roles())
            if group is prior:
                clean = tested
            self.assertEqual(tested, clean)
            self.assertLess(tested["players"][0]["matchup_adjustment"], 0.0)
            self.assertGreater(tested["players"][1]["matchup_adjustment"], 0.0)
            self.assertAlmostEqual(
                model.project("2025-02-05", "h", "unknown", offense, roles())[
                    "matchup_adjustment"
                ],
                0.0,
            )

    def test_usage_response_is_learned_only_from_earlier_appearances(self):
        observations = []
        for i in range(60):
            for j in range(30):
                usage = 0.15 + 0.10 * ((i // 12 + j) % 2)
                observations.append(box(i, j, usg_pct=usage, pts=16 if usage < 0.2 else 10))
        model = PossessionMatchup(pd.DataFrame(observations))
        offense, defense = roles(), roles()
        offense[1]["projected_usage"] = 0.30
        before = model.project("2025-01-08", "h", "a", offense, defense)
        self.assertAlmostEqual(before["workload_adjustment"], 0.0)
        after = model.project("2025-03-05", "h", "a", offense, defense)
        self.assertLess(after["workload_adjustment"], 0.0)
        self.assertAlmostEqual(after["players"][0]["workload_adjustment"], 0.0)
        self.assertTrue(math.isfinite(after["points_per_100"]))
        for r in offense + defense:
            r["label"] = 10000
        self.assertEqual(after, model.project("2025-03-05", "h", "a", offense, defense))
        self.assertEqual(
            after,
            PossessionMatchup(pd.DataFrame(observations[::-1])).project(
                "2025-03-05", "h", "a", offense, defense
            ),
        )
        changed = pd.DataFrame(observations)
        changed.loc[changed.game_date >= date(2025, 2, 13), ["pts", "usg_pct"]] = (
            38,
            0.40,
        )
        self.assertEqual(
            model.project("2025-02-13", "h", "defender", offense, defense),
            PossessionMatchup(changed).project("2025-02-13", "h", "defender", offense, defense),
        )

    def test_projected_steals_and_rebounds_change_opponent_opportunities(self):
        model = PossessionMatchup(pd.DataFrame())
        offense, defense = roles(), roles()
        normal = model.project("2025-01-01", "h", "a", offense, defense)
        defense[0].update(minutes=36.0, stl_rate=0.04, dreb_rate=0.16)
        defense[1].update(minutes=12.0)
        adjusted = model.project("2025-01-01", "h", "a", offense, defense)
        self.assertEqual(adjusted["base_points_per_100"], normal["base_points_per_100"])
        self.assertLess(adjusted["matchup_adjustment"], 0.0)

    def test_duplicate_player_box_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            PossessionMatchup(pd.DataFrame([box(1, 1)] * 2))
