"""Learners from other environments in the smelt spatial pipeline (King County).

Numbers for the interoperability section of the manuscript. Six learners are
evaluated with the SAME spatial blocks, the same residual Moran's I and the
same split-conformal calibration, through smelt.interop:

  smelt XGBoost            Rust engine of this package
  xgboost XGBRegressor     official C++ library, same hyperparameters
  smelt GeoXGBoost         local model of this package (takes coordinates)
  scikit-learn RF          RandomForestRegressor
  scikit-learn pipeline    StandardScaler + Ridge
  R ranger                 random forest fitted in R (RscriptRegressor)

The first two rows are the check that the adapter makes possible: the Rust
engine against the reference library under identical folds.

Data and settings are those of the case-study listing
(examples/case_study_walkthrough.rs): king_county_1k_utm.csv, log price, 11
features, projected UTM coordinates kept out of the features, 100 trees of
depth 4 and learning rate 0.1, k = 50, alpha_geo = 0.5, hold-out seed 42.

Run:  python interop_external_learners.py      (writes interop_external_learners.json)
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from smelt import GeoXGBoost, SpatialBlockCV, XGBoost
from smelt.interop import ConformalizedRegressor, RscriptRegressor, spatial_cv

SEED = 42
N_JOBS = 4


def _find_data():
    name = "king_county_1k_utm.csv"
    here = Path(__file__).resolve().parent
    for c in [here / name, here / "data" / name, here.parent.parent / "data" / name]:
        if c.exists():
            return c
    raise FileNotFoundError(name)


def main():
    df = pd.read_csv(_find_data())
    coords = df[["X", "Y"]].to_numpy(dtype=np.float64)
    y = df["log_price"].to_numpy(dtype=np.float64)
    feats = [c for c in df.columns if c not in ("lat", "long", "X", "Y", "log_price")]
    X = df[feats].to_numpy(dtype=np.float64)
    print(f"{len(y)} samples, {len(feats)} features")

    learners = {
        "smelt XGBoost": XGBoost(n_estimators=100, max_depth=4, learning_rate=0.1),
        "xgboost XGBRegressor": XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                                             random_state=SEED, n_jobs=N_JOBS),
        "smelt GeoXGBoost": GeoXGBoost(bandwidth=50, n_estimators=100, max_depth=4,
                                       learning_rate=0.1, alpha=0.5),
        "scikit-learn random forest": RandomForestRegressor(n_estimators=500, random_state=SEED,
                                                            n_jobs=N_JOBS),
        "scikit-learn scaler + ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    }
    if shutil.which("Rscript"):
        learners["R ranger"] = RscriptRegressor(
            "suppressPackageStartupMessages(library(ranger))\n"
            f"m <- ranger(y ~ ., data = train, num.trees = 500, seed = {SEED}, num.threads = {N_JOBS})\n"
            "pred <- predict(m, data = test)$predictions",
            feature_names=feats)
    else:
        print("Rscript not found: the R row is skipped")

    # One set of spatial blocks and one calibration/test design for everyone.
    folds = [(tr, te) for tr, te in SpatialBlockCV(5, coords).splits(len(y)) if len(tr) and len(te)]
    perm = np.random.default_rng(SEED).permutation(len(y))
    test_idx, train_idx = perm[:200], perm[200:]
    cal_idx = np.arange(200)  # first 200 rows of the (already shuffled) training part

    rows = []
    print(f"\n{'learner':<28} {'block RMSE':>10} {'Moran I':>8} {'cover 90%':>10} {'width':>6}")
    for name, learner in learners.items():
        cv = spatial_cv(learner, X, y, coords, cv=folds)
        cr = ConformalizedRegressor(learner, alpha=0.10)
        cr.fit(X[train_idx], y[train_idx], coords[train_idx], cal_idx=cal_idx)
        _, lo, hi = cr.predict_interval(X[test_idx], coords[test_idx])
        cover = float(np.mean((lo <= y[test_idx]) & (y[test_idx] <= hi)))
        width = float(np.mean(hi - lo))
        rows.append(dict(learner=name, rmse_block=cv.mean["rmse"], rmse_block_sd=cv.std["rmse"],
                         moran_i=cv.mean["moran_i"], fold_rmse=[f["rmse"] for f in cv.folds],
                         coverage=cover, n_covered=int(round(cover * len(test_idx))),
                         n_test=int(len(test_idx)), width=width))
        print(f"{name:<28} {cv.mean['rmse']:>10.3f} {cv.mean['moran_i']:>+8.3f} "
              f"{100 * cover:>9.1f}% {width:>6.2f}")

    a, b = rows[0], rows[1]
    diff = np.abs(np.array(a["fold_rmse"]) - np.array(b["fold_rmse"]))
    print(f"\nsmelt XGBoost vs xgboost, same folds: mean RMSE {a['rmse_block']:.4f} vs "
          f"{b['rmse_block']:.4f}; largest per-fold difference {diff.max():.4f}")
    out = Path(__file__).resolve().parent / "interop_external_learners.json"
    json.dump(dict(n=len(y), features=feats, n_folds=len(folds), rows=rows,
                   max_fold_diff_xgboost=float(diff.max())), open(out, "w"), indent=1)
    print("written", out.name)


if __name__ == "__main__":
    main()
