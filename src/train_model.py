"""Stage 3: match win probability models compared with the Elo baseline.

Trains on matches before each World Cup and predicts the 2019 and 2023 World Cups,
the same matches as Stage 2.

Team1 and team2 are just the order in the data, so every model is also trained on
the same matches with the teams swapped. For a prediction I average the normal
prediction and 1 minus the swapped prediction, so swapping the teams gives
1 - p.

Run from the project folder:
    python src/train_model.py
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
import elo
from features import FEATURES

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn warns that C will be renamed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "processed"

ELO_FEATURES = ["elo_diff", "home_diff"]
SEED = 42

# World Cup start dates, training only uses matches before these
WC_START = {2019: "2019-05-30", 2023: "2023-10-05"}


def logistic(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def make_models():
    # settings picked on matches before the 2019 World Cup (see check_settings)
    return {
        "Logistic regression (Elo + home)": (lambda: logistic(0.1), ELO_FEATURES),
        "Logistic regression (all features)": (lambda: logistic(0.03), FEATURES),
        "Random forest": (lambda: RandomForestClassifier(n_estimators=300, max_depth=4,
                                                         min_samples_leaf=40, random_state=SEED), FEATURES),
        "Gradient boosting": (lambda: GradientBoostingClassifier(n_estimators=200, learning_rate=0.02,
                                                                 max_depth=1, min_samples_leaf=20,
                                                                 random_state=SEED), FEATURES),
    }


def swap_teams(X):
    # all features are team1 minus team2, so swapping teams changes the sign
    return -X


def fit_model(model, train, cols):
    X = train[cols]
    y = train["team1_outcome"].values
    X_both = pd.concat([X, swap_teams(X)])
    y_both = np.concatenate([y, 1 - y])
    model.fit(X_both, y_both)
    return model


def predict(model, test, cols):
    p = model.predict_proba(test[cols])[:, 1]
    p_swapped = model.predict_proba(swap_teams(test[cols]))[:, 1]
    return (p + 1 - p_swapped) / 2


def training_rows(df, before_date):
    # 2015 is left out so Elo and the rolling features have warmed up. Ties are left
    # out of training because the models need a winner.
    return df[(df["year"] >= 2016) & (df["date"] < before_date) & (df["result_type"] != "tie")]


def check_settings(df):
    """Try a few settings for each model on matches before the 2019 World Cup.

    Two checks: train on 2016-2017 and predict 2018, and train on 2016-2018 and
    predict the 2019 matches before the World Cup. Nothing from the World Cups is used.
    """
    checks = [
        (df["year"].isin([2016, 2017]), df["year"] == 2018),
        ((df["year"] >= 2016) & (df["year"] <= 2018), (df["year"] == 2019) & (df["date"] < WC_START[2019])),
    ]
    options = []
    for c in [0.01, 0.03, 0.1, 0.3, 1]:
        options.append(("Logistic regression (Elo + home)", f"C={c}", lambda c=c: logistic(c), ELO_FEATURES))
        options.append(("Logistic regression (all features)", f"C={c}", lambda c=c: logistic(c), FEATURES))
    for depth in [3, 4, 6]:
        for leaf in [10, 20, 40]:
            options.append(("Random forest", f"depth={depth}, min leaf={leaf}",
                            lambda depth=depth, leaf=leaf: RandomForestClassifier(
                                n_estimators=300, max_depth=depth, min_samples_leaf=leaf, random_state=SEED),
                            FEATURES))
    for depth in [1, 2, 3]:
        for rate in [0.02, 0.05, 0.1]:
            for n in [50, 100, 200]:
                options.append(("Gradient boosting", f"depth={depth}, learning rate={rate}, trees={n}",
                                lambda depth=depth, rate=rate, n=n: GradientBoostingClassifier(
                                    n_estimators=n, learning_rate=rate, max_depth=depth,
                                    min_samples_leaf=20, random_state=SEED),
                                FEATURES))

    rows = []
    for name, setting, make, cols in options:
        ys, ps = [], []
        for train_mask, test_mask in checks:
            train = df[train_mask & (df["result_type"] != "tie")]
            test = df[test_mask]
            model = fit_model(make(), train, cols)
            ys.append(test["team1_outcome"].values)
            ps.append(predict(model, test, cols))
        s = elo.score_preds(np.concatenate(ys), np.concatenate(ps))
        rows.append({"model": name, "setting": setting, "matches": s["matches"],
                     "brier": s["brier"], "log_loss": s["log_loss"]})

    # Elo on the same check matches
    ys = [df[test_mask]["team1_outcome"].values for _, test_mask in checks]
    ps = [df[test_mask]["pred_p1"].values for _, test_mask in checks]
    s = elo.score_preds(np.concatenate(ys), np.concatenate(ps))
    rows.append({"model": "Elo", "setting": "", "matches": s["matches"],
                 "brier": s["brier"], "log_loss": s["log_loss"]})
    return pd.DataFrame(rows).sort_values(["model", "brier"]).reset_index(drop=True)


def evaluate(df):
    """Predict both World Cups with Elo and each model. Returns scores and match predictions."""
    models = make_models()
    preds = []
    for year, start in WC_START.items():
        train = training_rows(df, start)
        test = df[df["wc_year"] == year].copy()
        test["Elo"] = test["pred_p1"]
        for name, (make, cols) in models.items():
            model = fit_model(make(), train, cols)
            test[name] = predict(model, test, cols)
        test["train_matches"] = len(train)
        preds.append(test)
    preds = pd.concat(preds, ignore_index=True)

    names = ["Elo"] + list(models)
    rows = []
    for name in names:
        row = {"model": name}
        for label, mask in [("2019", preds["wc_year"] == 2019), ("2023", preds["wc_year"] == 2023),
                            ("both", preds["wc_year"].isin([2019, 2023]))]:
            s = elo.score_preds(preds.loc[mask, "team1_outcome"], preds.loc[mask, name])
            row[f"brier_{label}"] = s["brier"]
            row[f"log_loss_{label}"] = s["log_loss"]
            row[f"accuracy_{label}"] = s["accuracy"]
        rows.append(row)
    scores = pd.DataFrame(rows)
    return scores, preds, names


def symmetry_check(df):
    """Biggest difference between p(team1) and 1 - p(team2) on the World Cup matches."""
    out = {}
    for name, (make, cols) in make_models().items():
        train = training_rows(df, WC_START[2019])
        test = df[df["wc_year"] == 2019]
        model = fit_model(make(), train, cols)
        p = predict(model, test, cols)
        swapped = test.copy()
        swapped[cols] = swap_teams(test[cols])
        p_swapped = predict(model, swapped, cols)
        out[name] = np.abs(p + p_swapped - 1).max()
    return out


def main():
    df = pd.read_csv(DATA / "odi_features.csv", dtype={"match_id": str})

    settings = check_settings(df)
    settings.to_csv(DATA / "model_settings_check.csv", index=False)
    print("settings checked on matches before the 2019 World Cup:")
    for name, group in settings.groupby("model", sort=False):
        print(group.head(3).round(4).to_string(index=False, header=name == settings["model"].iloc[0]))
    print()

    scores, preds, names = evaluate(df)
    scores.to_csv(DATA / "model_comparison.csv", index=False)

    keep = ["match_id", "date", "wc_year", "team1", "team2", "winner", "result_type",
            "team1_outcome"] + FEATURES + names
    preds[keep].to_csv(DATA / "wc_model_preds.csv", index=False)

    for year in WC_START:
        print(year, "World Cup, training matches:", preds.loc[preds.wc_year == year, "train_matches"].iloc[0])
    print()
    print(scores.round(4).to_string(index=False))
    print()
    print("symmetry check (largest |p + p_swapped - 1|):")
    for name, diff in symmetry_check(df).items():
        print(f"  {name}: {diff:.6f}")

    # refit the models on all decided matches from 2016 to 2026 and save them, so
    # Stage 4 can use Elo or one of these. Which one to use is my choice after
    # looking at the scores above.
    train = df[(df["year"] >= 2016) & (df["result_type"] != "tie")]
    saved = {}
    for name, (make, cols) in make_models().items():
        saved[name] = {"model": fit_model(make(), train, cols), "features": cols}
    joblib.dump(saved, DATA / "match_models.joblib")
    print("training matches 2016-2026:", len(train))
    print("saved match_models.joblib")


if __name__ == "__main__":
    main()
