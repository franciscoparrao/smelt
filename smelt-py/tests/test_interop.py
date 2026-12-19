"""Tests for smelt.interop: external learners through the spatial pipeline."""

import shutil

import numpy as np
import pytest

import smelt
from smelt.interop import (
    ConformalizedRegressor,
    RscriptRegressor,
    clone_learner,
    spatial_cv,
    uses_coords,
)


def _spatial_data(seed=0, n=400):
    """Covariate effect whose slope changes across space, plus a smooth trend."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, size=(n, 2))
    X = rng.normal(size=(n, 3))
    slope = 1.0 + 2.0 * (coords[:, 0] > 50.0)
    y = slope * X[:, 0] - X[:, 1] + 0.03 * coords[:, 1] + rng.normal(scale=0.2, size=n)
    return X, y, coords


class MeanRegressor:
    """Minimal duck-typed learner: no get_params, no base class."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_duck_typed_learner_and_result_shape():
    X, _, coords = _spatial_data()
    rng = np.random.default_rng(5)
    y = 0.1 * coords[:, 0] + 0.1 * coords[:, 1] + rng.normal(scale=0.3, size=len(X))
    res = spatial_cv(MeanRegressor(), X, y, coords, cv=4)
    assert len(res.folds) >= 2
    assert sum(f["n_test"] for f in res.folds) == len(y)
    assert np.isfinite(res.oof).all()
    assert set(res.mean) == {"rmse", "moran_i", "moran_p"}
    # A constant predictor leaves the spatial trend in the residuals.
    assert res.mean["moran_i"] > 0.3
    assert "mean" in res.summary()


def test_smelt_learner_matches_manual_loop():
    X, y, coords = _spatial_data()
    cv = smelt.SpatialBlockCV(4, coords)
    res = spatial_cv(smelt.XGBoost(n_estimators=30, max_depth=3, learning_rate=0.1), X, y, coords, cv=cv)
    manual = []
    for tr, te in cv.splits(len(y)):
        if not len(tr) or not len(te):
            continue
        m = smelt.XGBoost(n_estimators=30, max_depth=3, learning_rate=0.1)
        m.fit(X[tr], y[tr])
        manual.append(float(np.sqrt(np.mean((y[te] - np.asarray(m.predict(X[te]))) ** 2))))
    assert [f["rmse"] for f in res.folds] == pytest.approx(manual, rel=0, abs=1e-12)


def test_geoxgboost_receives_fold_coordinates():
    X, y, coords = _spatial_data()
    geo = smelt.GeoXGBoost(bandwidth=40, n_estimators=30, max_depth=3, learning_rate=0.1, alpha=0.5)
    assert uses_coords(geo)
    folds = smelt.CrossValidation(4, 1).splits(len(y))
    res = spatial_cv(geo, X, y, coords, cv=folds)
    glob = spatial_cv(smelt.XGBoost(n_estimators=30, max_depth=3, learning_rate=0.1), X, y, coords, cv=folds)
    # The slope of x0 changes across space: the local model must do better.
    assert res.mean["rmse"] < glob.mean["rmse"]


def test_template_is_not_modified():
    X, y, coords = _spatial_data(n=200)
    template = smelt.XGBoost(n_estimators=10, max_depth=2)
    spatial_cv(template, X, y, coords, cv=3)
    with pytest.raises(RuntimeError):
        template.predict(X)  # still unfitted
    assert clone_learner(template).get_params() == template.get_params()


def test_integer_target_is_rejected():
    X, y, coords = _spatial_data(n=100)
    with pytest.raises(ValueError, match="regression"):
        spatial_cv(MeanRegressor(), X, (y > 0).astype(np.int64), coords, cv=3)


def test_reserved_metric_name():
    X, y, coords = _spatial_data(n=100)
    with pytest.raises(ValueError, match="reserved"):
        spatial_cv(MeanRegressor(), X, y, coords, cv=3, metrics={"moran_i": lambda a, b: 0.0})


def test_sklearn_estimator_pipeline_and_splitter():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, coords = _spatial_data()
    rf = RandomForestRegressor(n_estimators=40, random_state=0)
    res = spatial_cv(rf, X, y, coords, cv=4, metrics={"rmse": smelt.interop.rmse,
                                                    "mae": lambda a, b: float(np.mean(np.abs(a - b)))})
    assert res.mean["rmse"] < np.std(y)
    assert res.mean["mae"] <= res.mean["rmse"]
    assert not hasattr(rf, "estimators_")  # the template stays unfitted

    # Pipelines have nested parameters: cloning must go through sklearn.
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    res_pipe = spatial_cv(pipe, X, y, coords, cv=KFold(4, shuffle=True, random_state=0))
    assert len(res_pipe.folds) == 4 and np.isfinite(res_pipe.mean["rmse"])


def test_conformal_coverage_and_constant_width():
    X, y, coords = _spatial_data(seed=3, n=1200)
    cr = ConformalizedRegressor(smelt.XGBoost(n_estimators=40, max_depth=3, learning_rate=0.1), alpha=0.1)
    cr.fit(X[:800], y[:800])
    pred, lo, hi = cr.predict_interval(X[800:])
    cover = np.mean((lo <= y[800:]) & (y[800:] <= hi))
    assert 0.83 <= cover <= 0.97
    assert np.allclose(hi - lo, (hi - lo)[0])  # split conformal: one width
    assert np.allclose(pred, cr.predict(X[800:]))
    assert len(cr.cal_idx_) == 200


def test_conformal_localized_and_spatial_learner_need_coords():
    # Noise ten times larger in the east: the localized width must follow it.
    rng = np.random.default_rng(9)
    n = 2400
    coords = rng.uniform(0.0, 100.0, size=(n, 2))
    X = rng.normal(size=(n, 3))
    y = X[:, 0] + rng.normal(size=n) * np.where(coords[:, 0] > 50.0, 2.0, 0.2)
    cr = ConformalizedRegressor(smelt.Ridge(), alpha=0.1, localized=True, bandwidth=10.0)
    with pytest.raises(ValueError, match="coords"):
        cr.fit(X[:2000], y[:2000])
    cr.fit(X[:2000], y[:2000], coords[:2000])
    _, lo, hi = cr.predict_interval(X[2000:], coords[2000:])
    width = hi - lo
    east = coords[2000:, 0] > 70.0
    west = coords[2000:, 0] < 30.0
    finite = np.isfinite(width)
    assert np.median(width[east & finite]) > 3.0 * np.median(width[west & finite])
    cover = np.mean((lo <= y[2000:]) & (y[2000:] <= hi))
    assert 0.83 <= cover <= 0.99

    X, y, coords = _spatial_data(seed=4, n=900)
    geo = ConformalizedRegressor(smelt.GeoXGBoost(bandwidth=40, n_estimators=20, max_depth=3, alpha=0.5))
    with pytest.raises(ValueError, match="coords"):
        geo.fit(X[:300], y[:300])
    geo.fit(X[:300], y[:300], coords[:300])
    pred, lo, hi = geo.predict_interval(X[700:], coords[700:])
    assert (lo < pred).all() and (pred < hi).all()


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
def test_rscript_regressor_matches_least_squares():
    X, y, coords = _spatial_data(n=150)
    lm = RscriptRegressor("m <- lm(y ~ ., data = train); pred <- predict(m, newdata = test)")
    lm.fit(X[:100], y[:100])
    A = np.column_stack([np.ones(100), X[:100]])
    beta = np.linalg.lstsq(A, y[:100], rcond=None)[0]
    expected = np.column_stack([np.ones(50), X[100:]]) @ beta
    assert lm.predict(X[100:]) == pytest.approx(expected, abs=1e-9)

    res = spatial_cv(lm, X, y, coords, cv=3)
    assert np.isfinite(res.mean["rmse"])

    bad = RscriptRegressor("stop('boom')").fit(X[:100], y[:100])
    with pytest.raises(RuntimeError, match="boom"):
        bad.predict(X[100:])
    nopred = RscriptRegressor("z <- 1").fit(X[:100], y[:100])
    with pytest.raises(RuntimeError, match="pred"):
        nopred.predict(X[100:])


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
def test_rscript_regressor_passes_coordinates():
    X, y, coords = _spatial_data(n=120)
    r = RscriptRegressor(
        "stopifnot(nrow(train_coords) == nrow(train), nrow(test_coords) == nrow(test));"
        "pred <- test_coords$X + test_coords$Y",
        uses_coords=True)
    assert uses_coords(r)
    r.fit(X[:80], y[:80], coords[:80])
    assert r.predict(X[80:], coords[80:]) == pytest.approx(coords[80:].sum(axis=1), abs=1e-12)


def test_small_test_fold_gives_nan_moran_not_an_error():
    X, y, coords = _spatial_data(n=60)
    idx = np.arange(60)
    folds = [(idx[3:], idx[:3]), (idx[:30], idx[30:])]  # first fold: 3 test points
    res = spatial_cv(MeanRegressor(), X, y, coords, cv=folds)
    assert np.isnan(res.folds[0]["moran_i"]) and np.isfinite(res.folds[1]["moran_i"])
    assert np.isfinite(res.mean["moran_i"]) and np.isfinite(res.folds[0]["rmse"])
