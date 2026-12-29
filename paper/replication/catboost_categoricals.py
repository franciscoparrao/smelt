#!/usr/bin/env python3
"""Official CatBoost on the high-cardinality categorical data of the paper.

Reads the 80/20 split written by the Rust example `catboost_categoricals`
(replicate.sh, step B5) and fits the official CatBoost library on the same
rows with the same settings: 100 trees, depth 6, learning rate 0.3, the
column `cat` (100 levels) declared as categorical. Prints the hold-out
accuracy, to be compared with the line "smelt CatBoost (cat_features=[5])"
of the Rust output (Section "Implementation scope" of the manuscript).

Output: catboost_categoricals.json
"""
import json
import os

import catboost
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["x0", "x1", "x2", "x3", "x4", "cat"]


def load(part):
    d = pd.read_csv(os.path.join(HERE, f"catboost_categoricals_{part}.csv"))
    d["cat"] = d["cat"].astype(int).astype(str)
    return d[FEATURES], d["y"]


def fit(X, y, cat_features):
    model = catboost.CatBoostClassifier(iterations=100, depth=6, learning_rate=0.3, random_seed=42,
                                        thread_count=1, verbose=0, allow_writing_files=False)
    return model.fit(X, y, cat_features=cat_features)


def main():
    X_train, y_train = load("train")
    X_test, y_test = load("test")
    acc_cat = float((fit(X_train, y_train, ["cat"]).predict(X_test).astype(int).ravel() == y_test.values).mean())
    # The same column as a number, as in the second line of the Rust output.
    Xn_train, Xn_test = X_train.assign(cat=X_train["cat"].astype(float)), X_test.assign(cat=X_test["cat"].astype(float))
    acc_num = float((fit(Xn_train, y_train, None).predict(Xn_test).astype(int).ravel() == y_test.values).mean())
    print(f"official CatBoost {catboost.__version__} (cat_features=['cat']): {acc_cat:.3f}")
    print(f"official CatBoost {catboost.__version__} (numeric only):         {acc_num:.3f}")
    with open(os.path.join(HERE, "catboost_categoricals.json"), "w") as f:
        json.dump({"catboost_version": catboost.__version__, "n_train": len(y_train), "n_test": len(y_test),
                   "accuracy_categorical": acc_cat, "accuracy_numeric": acc_num}, f, indent=2)


if __name__ == "__main__":
    main()
