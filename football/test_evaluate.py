"""Synthetic invariants and aggregate report checks. No external data required."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from evaluate import HISTORY, LABELS, prepare, score, select, split


def sample():
    games = pd.DataFrame({
        "gameID": np.arange(HISTORY + 1), "season": 2019,
        "date": pd.date_range("2019-01-01", periods=HISTORY + 1, freq="7D"),
        "homeTeamID": 21, "awayTeamID": 72, "homeGoals": np.arange(HISTORY + 1) % 3,
        "awayGoals": 0, "homeProbability": 1.0, "homeGoalsHalfTime": 0,
    })
    row = {"gameID": HISTORY, "season": 2019, "date": games.date.iloc[-1],
           "h_teamID": 21, "a_teamID": 72, "result": "1"}
    for lag, game in enumerate(games.iloc[:-1].iloc[::-1].itertuples()):
        for s, gf, ga in [("h", game.homeGoals, game.awayGoals), ("a", game.awayGoals, game.homeGoals)]:
            row[f"{s}_date_{lag}"] = game.date
            row[f"{s}_goals_{lag}"] = gf
            row[f"{s}_goals_faced_{lag}"] = ga
    return games, pd.DataFrame([row])


class TestPreparation(unittest.TestCase):
    def test_current_score_fixes_label_only(self):
        g, c = sample()
        x, y, _, _ = prepare(g, c)
        g.loc[HISTORY, "homeGoals"] = 0
        g["homeProbability"] = 0.3
        g["homeGoalsHalfTime"] = 9
        c["result"] = "X"
        changed, new_y, _, _ = prepare(g.sample(frac=1, random_state=7), c)
        self.assertEqual(y.iloc[0], "home")
        self.assertEqual(new_y.iloc[0], "draw")
        pd.testing.assert_frame_equal(x, changed)
        self.assertEqual(x.h_scored_10.iloc[0], 0.9)
        self.assertEqual(x.h_rest_days.iloc[0], 7)
        self.assertEqual(x.shape, (1, 25))

    def test_inconsistent_history_rejected(self):
        for key, value in [("a_goals_2", 6), ("h_date_0", pd.Timestamp("2099-01-01"))]:
            g, c = sample()
            c[key] = value
            with self.assertRaisesRegex(ValueError, "History mismatch"):
                prepare(g, c)

    def test_wrong_target_rejected(self):
        g, c = sample()
        c["result"] = "2"
        with self.assertRaisesRegex(ValueError, "Target"):
            prepare(g, c)

    def test_duplicate_game_rejected(self):
        g, c = sample()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare(g, pd.concat([c, c]))

    def test_recent_history_rejected(self):
        g, c = sample()
        g.loc[HISTORY - 1, "date"] = g.date.iloc[-1] - pd.Timedelta(hours=1)
        with self.assertRaisesRegex(ValueError, "too recent"):
            prepare(g, c)

    def test_chronological_split(self):
        meta = pd.DataFrame({"season": [2018, 2019, 2020],
                             "date": pd.to_datetime(["2018-09-01", "2019-10-01", "2020-12-01"])})
        train, test = split(meta, 2019)
        self.assertEqual(train.tolist(), [True, False, False])
        self.assertEqual(test.tolist(), [False, True, False])
        with self.assertRaisesRegex(ValueError, "Final season"):
            select(None, None, meta)
        meta.loc[0, "date"] = pd.Timestamp("2019-10-05")
        with self.assertRaisesRegex(ValueError, "before evaluation"):
            split(meta, 2019)

    def test_confusion_orientation(self):
        result = score(["draw", "home", "away"], np.eye(3)[[0, 2, 0]])
        self.assertEqual(result["confusion"][1], [1, 0, 0])
        self.assertEqual(result["correct"], 2)

    def test_aggregate_consistency(self):
        report = json.loads(Path(__file__).with_name("metrics.json").read_text())
        self.assertEqual(report["class_order"], LABELS)
        self.assertEqual(report["training_size"], 9917)
        self.assertEqual(report["evaluation_size"], 1786)
        self.assertEqual(report["results"]["prior"]["correct"], 717)
        for row in report["results"].values():
            matrix = np.array(row["confusion"])
            self.assertEqual(matrix.sum(axis=1).tolist(), [613, 456, 717])
            self.assertEqual(matrix.trace(), row["correct"])
            self.assertAlmostEqual(row["correct"]/1786, row["accuracy"], places=6)


if __name__ == "__main__":
    unittest.main()
