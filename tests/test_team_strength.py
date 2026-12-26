import unittest
from datetime import date

import pandas as pd

from model.team_strength import make_rows, season_net, validate_config


def game(gid, day, home="H", away="A", score=(110, 100), poss=100, season=2026):
    result = []
    for tid, other, is_home, pts, opp in [
        (home, away, True, *score),
        (away, home, False, *score[::-1]),
    ]:
        result.append(
            dict(
                game_id=gid,
                game_date=day,
                season=season,
                team_id=tid,
                opp_team_id=other,
                home=is_home,
                pts=pts,
                poss=poss,
                fga=85,
                fta=20,
                oreb=10,
                tov=14,
                fgm=40,
                fg3m=10,
                fg3a=30,
                pace=100,
            )
        )
    return result


class TeamStrengthTests(unittest.TestCase):
    def setUp(self):
        self.logs = pd.DataFrame(
            game("002-demo-001", "2025-10-01")
            + game("002-demo-002", "2025-10-03", home="A", away="H", score=(120, 80))
            + game("002-demo-003", "2025-10-05")
        )

    def test_same_day_and_future_outcomes_do_not_enter_features(self):
        before, _, _ = make_rows(self.logs, date(2026, 7, 1))
        modified = self.logs.copy()
        modified.loc[modified.game_id == "002-demo-002", "pts"] += (
            modified.loc[modified.game_id == "002-demo-002", "home"] * 50
        )
        after, _, _ = make_rows(modified, date(2026, 7, 1))
        self.assertEqual([r["x"] for r in before[:2]], [r["x"] for r in after[:2]])
        self.assertNotEqual(before[2]["x"], after[2]["x"])
        truncated, _, _ = make_rows(self.logs, date(2025, 10, 5))
        self.assertEqual(before[:2], truncated)

    def test_no_same_date_team_update(self):
        same = pd.DataFrame(
            game("002-demo-001", "2025-10-01") + game("002-demo-002", "2025-10-01", away="B")
        )
        rows, _, _ = make_rows(same, date(2026, 1, 1))
        self.assertEqual(rows[0]["x"], rows[1]["x"])

    def test_possession_weight_and_decaying_prior(self):
        config = validate_config(dict(half_life=20, prior_games=10))
        logs = pd.DataFrame(game("002-demo-001", "2025-10-01", score=(120, 100), poss=120))
        _, states, _ = make_rows(logs, date(2026, 1, 1), config)
        expected = ((100 * 20 / 120) - 3) * 1.2 / (10 * 2 ** (-1 / 20) + 1.2)
        self.assertAlmostEqual(season_net(states["H"], config), expected)
        self.assertAlmostEqual(
            states["H"]["current_season_weight"], 1.2 / (10 * 2 ** (-1 / 20) + 1.2)
        )

    def test_same_result_against_stronger_opposition_receives_more_credit(self):
        opening = game(
            "002-demo-001", "2025-10-01", home="Strong", away="Weak", score=(140, 80)
        )
        tough = pd.DataFrame(
            opening + game("002-demo-002", "2025-10-03", home="H", away="Strong")
        )
        easy = pd.DataFrame(opening + game("002-demo-002", "2025-10-03", home="H", away="Weak"))
        _, tough_states, _ = make_rows(tough, date(2026, 1, 1))
        _, easy_states, _ = make_rows(easy, date(2026, 1, 1))
        self.assertGreater(season_net(tough_states["H"]), season_net(easy_states["H"]))

    def test_roster_continuity_uses_only_prior_appearances(self):
        logs = pd.DataFrame(
            game("002-demo-001", "2024-10-01", season=2025)
            + game("002-demo-002", "2025-10-01")
            + game("002-demo-003", "2025-10-03")
        )
        players = pd.DataFrame(
            [
                dict(
                    game_id="002-demo-001",
                    game_date="2024-10-01",
                    season=2025,
                    team_id="H",
                    player_id="returner",
                    min=40,
                ),
                dict(
                    game_id="002-demo-002",
                    game_date="2025-10-01",
                    season=2026,
                    team_id="H",
                    player_id="new",
                    min=40,
                ),
                dict(
                    game_id="002-demo-003",
                    game_date="2025-10-03",
                    season=2026,
                    team_id="H",
                    player_id="returner",
                    min=40,
                ),
            ]
        )
        rows, states, _ = make_rows(logs, date(2026, 1, 1), player_logs=players)
        self.assertIsNone(rows[1]["home_continuity"])
        self.assertEqual(rows[2]["home_continuity"], 0.0)
        self.assertEqual(states["H"]["roster_continuity"], 0.5)
        changed = players.copy()
        changed.loc[changed.game_id == "002-demo-003", "player_id"] = "different"
        modified, _, _ = make_rows(logs, date(2026, 1, 1), player_logs=changed)
        self.assertEqual([r["x"] for r in rows], [r["x"] for r in modified])

    def test_invalid_or_duplicate_inputs_fail(self):
        with self.assertRaises(ValueError):
            validate_config(dict(half_life=0))
        with self.assertRaises(ValueError):
            make_rows(pd.concat([self.logs, self.logs.iloc[:1]]), date(2026, 1, 1))


if __name__ == "__main__":
    unittest.main()
