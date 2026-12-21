"""Retrospective, one-match-ahead football outcome comparison. No network access."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Alphabetical order matches the probability columns returned by scikit-learn.
LABELS = ["away", "draw", "home"]
HISTORY = 10
SEED = 42
GRID = {"logistic": [0.001, 0.01, 0.1, 1.0], "forest": [20, 80, 200]}
VALIDATION = (2017, 2018, 2019)
FINAL = 2020
GAME_COLS = ["gameID", "season", "date", "homeTeamID", "awayTeamID", "homeGoals", "awayGoals"]
CHECK_COLS = ["gameID", "season", "date", "h_teamID", "a_teamID", "result"] + [
    f"{s}_{stat}_{i}" for s in ("h", "a") for stat in ("date", "goals", "goals_faced")
    for i in range(HISTORY)
]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def prepare(games, cohort):
    """Rebuild all features from past fixtures. Only use cohort history for cross-checks."""
    g, c = games[GAME_COLS].copy(), cohort[CHECK_COLS].copy()
    for frame in (g, c):
        require(frame.gameID.is_unique, "Duplicate game ID")
        require(not frame.isna().any().any(), "Missing value in required fields")
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    scores = g[["homeGoals", "awayGoals"]].to_numpy(float)
    require(np.isfinite(scores).all() and (scores >= 0).all() and (scores % 1 == 0).all(),
            "Invalid score")
    require((g.homeTeamID != g.awayTeamID).all(), "A team cannot play itself")
    c = c.sort_values(["date", "gameID"]).set_index("gameID")
    current = g.set_index("gameID").reindex(c.index)
    for left, right in [("date", "date"), ("season", "season"), ("h_teamID", "homeTeamID"),
                        ("a_teamID", "awayTeamID")]:
        require((c[left] == current[right]).all(), f"Fixture mismatch in {left}")
    margin = current.homeGoals - current.awayGoals
    y = pd.Series(np.select([margin.gt(0), margin.lt(0)], ["home", "away"], default="draw"),
                  index=c.index)
    require((y == c.result.map({"1": "home", "2": "away", "X": "draw"})).all(),
            "Target disagrees with final score")

    # One row per team per game, sorted in the order that information became available.
    long = pd.concat([
        pd.DataFrame({"gameID": g.gameID, "date": g.date, "team": g[side + "TeamID"],
                      "goals": g[side + "Goals"], "goals_faced": g[other + "Goals"],
                      "is_home": int(side == "home")})
        for side, other in [("home", "away"), ("away", "home")]
    ], ignore_index=True).sort_values(["team", "date"])
    require(not long.duplicated(["team", "date"]).any(), "Ambiguous simultaneous fixtures")
    grouped = long.groupby("team")
    past = {key: grouped[key].shift(periods=list(range(1, HISTORY + 1)))
            for key in ("date", "goals", "goals_faced", "is_home")}
    features, gaps = {}, []
    for side in ("h", "a"):
        mask = long.is_home == int(side == "h")
        prior = {key: frame.loc[mask].set_index(long.loc[mask, "gameID"]).reindex(c.index)
                 for key, frame in past.items()}
        dates = prior["date"].to_numpy(dtype="datetime64[ns]")
        age = (c.date.to_numpy(dtype="datetime64[ns]")[:, None] - dates) / np.timedelta64(1, "h")
        # A day of clearance excludes games in progress even when kickoff times differ.
        require((age >= 24).all(), "Incomplete history or previous match too recent")
        gaps.append(float(age.min()))
        for key in ("date", "goals", "goals_faced"):
            supplied = c[[f"{side}_{key}_{i}" for i in range(HISTORY)]]
            if key == "date":
                supplied = supplied.apply(pd.to_datetime)
            require(np.array_equal(supplied.to_numpy(), prior[key].to_numpy()),
                    f"History mismatch for {side} {key}")
        gf, ga = prior["goals"].to_numpy(), prior["goals_faced"].to_numpy()
        stats = {"scored": gf, "conceded": ga, "points": 3 * (gf > ga) + (gf == ga),
                 "draw": gf == ga, "home": prior["is_home"].to_numpy()}
        for window in (3, HISTORY):
            for key, values in stats.items():
                features[f"{side}_{key}_{window}"] = values[:, :window].mean(axis=1)
        features[f"{side}_rest_days"] = np.minimum(age[:, 0] / 24, 21)
    # Relative form provides a direct split variable for trees.
    for key in ("scored", "conceded", "points"):
        features[f"delta_{key}"] = features[f"h_{key}_10"] - features[f"a_{key}_10"]
    x = pd.DataFrame(features, index=c.index)
    require(np.isfinite(x.to_numpy()).all(), "Non-finite model input")
    audit = {"fixtures": len(g), "cohort": len(c), "checked_team_histories": len(c)*2*HISTORY,
             "minimum_prior_kickoff_gap_hours": round(min(gaps), 2), "features": list(x.columns)}
    return x, y, c[["date", "season"]], audit


def split(meta, season):
    train, test = meta.season < season, meta.season == season
    require(train.any() and test.any(), "Missing training or evaluation season")
    require(meta.date[train].max() + pd.Timedelta(days=1) <= meta.date[test].min(),
            "Training outcomes cannot be presumed available before evaluation")
    return train, test


def make_model(family, value):
    if family == "prior":
        return DummyClassifier(strategy="prior")
    if family == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=1500))
    if family == "forest":
        return RandomForestClassifier(n_estimators=160, min_samples_leaf=value,
                                      random_state=SEED, n_jobs=1)
    raise ValueError(family)


def probabilities(x, y, train, test, family, value):
    model = make_model(family, value).fit(x.loc[train], y.loc[train])
    require(list(model.classes_) == LABELS, "Missing class or unexpected probability order")
    return model.predict_proba(x.loc[test])


def score(y, proba):
    predicted = np.array(LABELS)[proba.argmax(axis=1)]
    table = confusion_matrix(y, predicted, labels=LABELS)
    return {"correct": int(table.trace()), "accuracy": round(float(accuracy_score(y, predicted)), 6),
            "macro_f1": round(float(f1_score(y, predicted, average="macro", labels=LABELS)), 6),
            "log_loss": round(float(log_loss(y, proba, labels=LABELS)), 6),
            "confusion": table.tolist(),
            "draw_recall": round(float(table[1, 1]/table[1].sum()), 6) if table[1].sum() else None}


def select(x, y, meta):
    require((meta.season < FINAL).all(), "Final season is excluded from model selection")
    folds = [split(meta, season) for season in VALIDATION]
    trials, chosen = {}, {}
    for family, grid in GRID.items():
        rows = []
        for value in grid:
            losses = [float(log_loss(y.loc[test], probabilities(x, y, train, test, family, value),
                                     labels=LABELS)) for train, test in folds]
            rows.append({"value": value, "losses": [round(v, 6) for v in losses],
                         "mean": round(float(np.mean(losses)), 8)})
        chosen[family] = min(rows, key=lambda row: row["mean"])["value"]
        trials[family] = rows
    return chosen, trials


def run(directory):
    paths = [directory / name for name in ("games.csv", "processed_cleandata.csv")]
    x, y, meta, audit = prepare(pd.read_csv(paths[0], usecols=GAME_COLS),
                                pd.read_csv(paths[1], usecols=CHECK_COLS, dtype={"result": str}))
    require(meta.season.max() == FINAL, "Unexpected end of dataset")
    train, test = split(meta, FINAL)
    chosen, trials = select(x[train], y[train], meta[train])
    results = {name: score(y[test], probabilities(x, y, train, test, name, value))
               for name, value in {"prior": None, **chosen}.items()}
    return {"versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "sklearn": sklearn.__version__},
            "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
            "audit": audit, "training_size": int(train.sum()), "evaluation_size": int(test.sum()),
            "training_max_date": str(meta.date[train].max()), "evaluation_season": FINAL,
            "evaluation_dates": [str(meta.date[test].min()), str(meta.date[test].max())],
            "validation_seasons": VALIDATION, "validation_log_loss": trials, "selected": chosen,
            "majority_label": y[train].mode().iloc[0], "class_order": LABELS,
            "training_counts": y[train].value_counts().to_dict(), "results": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data_dir", type=Path, help="Directory containing both local CSV files")
    cli.add_argument("--out", type=Path, default=Path("metrics.json"))
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.data_dir)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["results"], indent=2))
