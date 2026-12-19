"""Second case study: zinc in the topsoil of the Meuse floodplain (153 sites).

A small, classic geostatistical data set (Burrough and McDonnell 1998; distributed
with the R package sp), used here for two purposes:

1. Compare the spatial learners of smelt-ml with the reference geostatistical
   software, gstat (Pebesma 2004), on the same folds: regression kriging in smelt
   (KrigingHybrid with a linear trend) against universal kriging in gstat.
2. Show what the validation scheme changes on a small spatial sample: random folds
   (interpolation between nearby sites) against 600 m spatial blocks (prediction away
   from the data), with the residual Moran's I next to the error.

Target: log zinc concentration. Predictors: distance to the river (normalised), elevation,
organic matter, flooding frequency class and soil class (the last two one-hot
encoded, first class as reference). The other metals are not used as predictors.
Coordinates are in metres (RD New, EPSG:28992) and never enter the predictors.

All learners run through smelt.interop.spatial_cv with identical folds. gstat is
called through RscriptRegressor (needs Rscript with the packages sp and gstat; the
gstat rows are skipped when Rscript is not available).

Run:  python case_study_meuse.py      (writes case_study_meuse.json)
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from smelt import (CrossValidation, GeoXGBoost, KrigingHybrid, LinearRegression, SpatialBlockCV,
                   XGBoost)
from smelt.interop import RscriptRegressor, spatial_cv

SEED = 42
TREES = dict(n_estimators=100, max_depth=3, learning_rate=0.1)
BLOCK = 600.0  # side of the spatial blocks in metres (five folds of 20 to 38 sites)

GSTAT = """
suppressPackageStartupMessages({library(sp); library(gstat)})
train <- cbind(train, train_coords); test <- cbind(test, test_coords)
coordinates(train) <- ~X+Y; coordinates(test) <- ~X+Y
f <- as.formula(paste("y ~", paste(setdiff(names(train), "y"), collapse = " + ")))
v <- variogram(f, train)
m <- suppressWarnings(fit.variogram(v, vgm("Sph")))
pred <- krige(f, train, test, model = m, debug.level = 0)$var1.pred
"""


def _find_data():
    name = "meuse.csv"
    here = Path(__file__).resolve().parent
    for c in [here / name, here / "data" / name, here.parent.parent / "data" / name]:
        if c.exists():
            return c
    raise FileNotFoundError(name)


def main():
    df = pd.read_csv(_find_data())
    coords = df[["x", "y"]].to_numpy(np.float64)
    y = df["log_zinc"].to_numpy(np.float64)
    X = df[["dist", "elev", "om"]].copy()
    for col in ("ffreq", "soil"):
        for level in (2, 3):
            X[f"{col}{level}"] = (df[col] == level).astype(float)
    feats = list(X.columns)
    X = X.to_numpy(np.float64)
    n = len(y)
    print(f"{n} sites, {len(feats)} predictors: {feats}")

    # Neighbourhood size of Geographical-XGBoost by the leave-one-out criterion.
    sel = GeoXGBoost(bandwidth=30, alpha=0.5, **TREES).select_bandwidth(
        X, y, coords, candidates=list(range(30, 101, 10)))
    k = int(sel["best"])
    print("leave-one-out criterion:", ", ".join(f"k={int(b)}: {v:.3f}" for b, v in zip(sel["bandwidths"], sel["cv"])),
          f"-> k = {k}")

    learners = {
        "Linear regression": LinearRegression(),
        "XGBoost": XGBoost(**TREES),
        "Geographical-XGBoost": GeoXGBoost(bandwidth=k, alpha=0.5, **TREES),
        "Regression kriging (smelt-ml)": KrigingHybrid("linear_regression", variogram_model="spherical",
                                                       n_neighbors=20),
        "XGBoost + residual kriging (smelt-ml)": KrigingHybrid("xgboost", variogram_model="spherical",
                                                               n_neighbors=20),
    }
    if shutil.which("Rscript"):
        learners["Universal kriging (gstat, R)"] = RscriptRegressor(GSTAT, feature_names=feats, uses_coords=True)
    else:
        print("Rscript not found: the gstat row is skipped")

    keep = lambda pairs: [(tr, te) for tr, te in pairs if len(tr) and len(te)]  # noqa: E731
    schemes = {"random": keep(CrossValidation(5, SEED).splits(n)),
               "block": keep(SpatialBlockCV(5, coords, block_size=BLOCK).splits(n))}
    print("fold sizes:", {s: [len(te) for _, te in f] for s, f in schemes.items()})

    rows, oof = [], {}
    print(f"\n{'learner':<40} {'random: RMSE':>12} {'Moran I':>8} {'blocks: RMSE':>13} {'Moran I':>8}")
    for name, learner in learners.items():
        row = dict(learner=name)
        for s, folds in schemes.items():
            r = spatial_cv(learner, X, y, coords, cv=folds, moran_k=5)
            pooled = float(np.sqrt(np.mean((y - r.oof) ** 2)))
            row.update({f"rmse_{s}": pooled, f"rmse_{s}_fold_mean": r.mean["rmse"], f"moran_{s}": r.mean["moran_i"],
                        f"fold_rmse_{s}": [f["rmse"] for f in r.folds]})
            oof[(name, s)] = r.oof
        rows.append(row)
        print(f"{name:<40} {row['rmse_random']:>12.3f} {row['moran_random']:>+8.3f} "
              f"{row['rmse_block']:>13.3f} {row['moran_block']:>+8.3f}")

    out = dict(n=n, features=feats, k=k, loo_curve=[[int(b), float(v)] for b, v in zip(sel["bandwidths"], sel["cv"])],
               fold_sizes={s: [int(len(te)) for _, te in f] for s, f in schemes.items()}, rows=rows)
    a, b = "Regression kriging (smelt-ml)", "Universal kriging (gstat, R)"
    if b in learners:
        out["agreement"] = {}
        print()
        for s in schemes:
            pa, pb = oof[(a, s)], oof[(b, s)]
            agree = dict(correlation=float(np.corrcoef(pa, pb)[0, 1]),
                         rmse_between=float(np.sqrt(np.mean((pa - pb) ** 2))),
                         max_abs_diff=float(np.abs(pa - pb).max()))
            out["agreement"][s] = agree
            print(f"smelt-ml regression kriging vs gstat universal kriging, {s} folds: "
                  f"correlation of predictions {agree['correlation']:.4f}, "
                  f"RMS difference {agree['rmse_between']:.3f} (sd of log zinc {y.std():.3f})")
    path = Path(__file__).resolve().parent / "case_study_meuse.json"
    json.dump(out, open(path, "w"), indent=1)
    print("written", path.name)


if __name__ == "__main__":
    main()
