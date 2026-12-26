"""Lagged profiles, seasonal minute fits and capped team allocations."""

import json
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from model import possession_roles as roles


def fixture():
    rows, logs = [], []
    for year in (2022, 2023, 2024):
        for i in range(24):
            day = date(year, 1, 1) + timedelta(days=i)
            gid = f"002-demo-{year}{i:03}"
            if i >= 10:
                rows.append(
                    dict(
                        id=gid,
                        season=year,
                        date=day.isoformat(),
                        home="A",
                        away="B",
                        availability={"players": []},
                    )
                )
            for team in ("A", "B"):
                # Player 0 returns after seven DNPs. Player 1 fills in.
                mins = [36, 24, 36, 36, 36, 36, 36] if i >= 7 else [0, 40, 40, 40, 40, 40, 40]
                for j, minutes in enumerate(mins):
                    if not minutes:
                        continue
                    logs.append(
                        dict(
                            game_id=gid,
                            team_id=team,
                            player_id=f"{team}{j}",
                            game_date=day,
                            player_name=f"Player {team}{j}",
                            min=minutes,
                            usg_pct=0.36 if not j else 0.18,
                            poss=75,
                            fga=20,
                            fgm=11,
                            fg3a=8,
                            fg3m=4,
                            fta=4,
                            ftm=4,
                            reb=8,
                            oreb=2,
                            dreb=6,
                            stl=1,
                            blk=1,
                            ast=5,
                            tov=3,
                            pf=1,
                            pts=30,
                        )
                    )
    players = pd.DataFrame(logs)
    players.attrs["team_games"] = (
        players[["game_id", "team_id", "game_date"]].drop_duplicates().to_dict("records")
    )
    return rows, players


def out(j):
    return dict(team_id="A", player_name=f"A{j}, Player", status="Out")


class PossessionRoles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.players = fixture()
        cls.table, cls.artifact = roles.crossfit(cls.rows, cls.players, "2024-01-24")

    def test_json_round_trip_and_past_season_fit(self):
        artifact = json.loads(json.dumps(self.artifact, allow_nan=False))
        self.assertEqual(artifact["trained_through_season"], 2023)
        self.assertTrue(artifact["estimator"]["trees"])
        self.assertTrue(any(len(tree) > 1 for tree in artifact["estimator"]["trees"]))
        now = roles.project(self.rows[-2:], self.players, artifact)
        seen = self.table[self.table.rid >= len(self.rows) - 2]
        self.assertTrue(now.label.isna().all())
        self.assertTrue(seen[seen.rid == len(self.rows) - 1].label.isna().all())
        for field in ("minutes", "poss", "high_usage", "projected_usage"):
            np.testing.assert_allclose(now[field], seen[field], rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "earlier season"):
            roles.project(self.rows[:1], self.players, artifact)
        self.assertTrue(roles.project([], self.players, artifact).empty)

    def test_changes_on_or_after_gameday_never_reach_features_or_prior_season_fit(self):
        modified = self.players.copy()
        mask = modified.game_date >= date(2024, 1, 11)
        modified.loc[mask, ["pts", "usg_pct"]] = [67, 0.77]
        modified.loc[mask, "min"] = 40
        other, art = roles.crossfit(self.rows, modified, "2024-01-24")
        self.assertEqual(art, self.artifact)
        first = self.table[self.table.year == 2024].rid.min()
        old, new = [frame[frame.rid == first] for frame in (self.table, other)]
        self.assertFalse(old.label.equals(new.label))
        pd.testing.assert_frame_equal(old.drop(columns="label"), new.drop(columns="label"))
        self.assertTrue(old.loc[old.player_id == "A0", "returning"].item())

    def test_rate_denominators_and_game_share_conservation(self):
        t = self.table
        self.assertTrue(np.isfinite(t[roles.RATES].to_numpy()).all())
        for field, expected in [
            ("minutes", 240.0),
            ("poss", 100.0),
            ("prior_poss", 100.0),
        ]:
            np.testing.assert_allclose(t.groupby(["rid", "sign"])[field].sum(), expected)
        self.assertTrue(t.loc[~t.replacement, "minutes"].between(0, 48).all())
        p = t[(t.rid == 0) & (t.player_id == "A0")].iloc[0]
        self.assertAlmostEqual(p.usage, (108 * 0.36 + 36) / (108 + 180))
        self.assertAlmostEqual(p.high_usage, p.minutes * max(0, p.usage - 0.25) / 48)
        self.assertAlmostEqual(p.efg, (3 * (11 + 0.5 * 4) + 0.54 * 60) / (3 * 20 + 60))
        self.assertAlmostEqual(p.three_rate, 0.4)
        self.assertAlmostEqual(p.tov_rate, (3 * 3 + 0.13 * 80) / (3 * (20 + 0.44 * 4 + 3) + 80))
        self.assertAlmostEqual(p.projected_usage * p.minutes * 100 / 48, p.poss)

    def test_out_player_transfers_usage_and_replacement_respects_feasibility(self):
        row = self.rows[-1]
        opening = roles.project([row], self.players, self.artifact)
        team = opening[opening.team == "A"]
        lost = team.loc[team.player_id == "A0", "poss"].item()
        self.assertGreater(lost, 0.0)
        reduced = roles.project(
            [dict(row, availability=dict(players=[out(0)]))],
            self.players,
            self.artifact,
        )
        star = reduced[reduced.player_id == "A0"].iloc[0]
        self.assertEqual(star.status, "Out")
        self.assertEqual(star.minutes, 0.0)
        self.assertEqual(star.poss, 0.0)
        self.assertGreater(star.prior_poss, 0.0)
        remaining = reduced[(reduced.team == "A") & (reduced.player_id != "A0")]
        self.assertAlmostEqual(remaining.poss.sum(), 100.0)
        self.assertAlmostEqual(remaining[remaining.replacement].minutes.item(), 0.0)
        missing = dict(row, availability=dict(players=[out(j) for j in range(3)]))
        t = roles.project([missing], self.players, self.artifact)
        a = t[t.team == "A"]
        self.assertAlmostEqual(a[a.replacement].minutes.item(), 48.0)
        self.assertAlmostEqual(a.minutes.sum(), 240.0)
        self.assertAlmostEqual(a.poss.sum(), 100.0)
        np.testing.assert_allclose(t[t.team == "B"].poss, opening[opening.team == "B"].poss)

    def test_replay_rows_do_not_train_and_incomplete_calendar_fails(self):
        tagged = [dict(r, sample="replay") if r["season"] == 2023 else r for r in self.rows]
        t, artifact = roles.crossfit(tagged, self.players, "2024-01-24")
        self.assertTrue(t[t.year == 2023].label.isna().all())
        self.assertEqual(artifact["trained_through_season"], 2022)
        frame = self.players.copy()
        frame.attrs.clear()
        with self.assertRaisesRegex(ValueError, "missing_independent_team_calendar"):
            roles.project([self.rows[-1]], frame, self.artifact)


if __name__ == "__main__":
    unittest.main()
