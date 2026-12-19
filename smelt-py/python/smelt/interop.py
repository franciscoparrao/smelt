"""Run learners from other libraries through smelt's spatial pipeline.

The spatial components of smelt (spatial cross-validation, the residual
Moran's I, conformal prediction intervals) do not depend on where the point
predictions come from. This module applies them to any regressor that follows
the ``fit(X, y)`` / ``predict(X)`` convention: scikit-learn estimators and
pipelines, the ``xgboost`` and ``lightgbm`` wrappers, smelt's own learners, and
models fitted in R through :class:`RscriptRegressor`.

It serves two purposes: a model that already exists elsewhere does not have to
be re-implemented to be validated spatially, and smelt's own learners can be
checked against an independent implementation under identical folds.

Example
-------
>>> from sklearn.ensemble import RandomForestRegressor
>>> from smelt import GeoXGBoost, SpatialBlockCV
>>> from smelt.interop import spatial_cv, ConformalizedRegressor
>>> cv = SpatialBlockCV(5, coords)
>>> rf = spatial_cv(RandomForestRegressor(), X, y, coords, cv=cv)
>>> geo = spatial_cv(GeoXGBoost(bandwidth=50, alpha=0.5), X, y, coords, cv=cv)
>>> rf.mean["rmse"], rf.mean["moran_i"]
>>> cr = ConformalizedRegressor(RandomForestRegressor(), alpha=0.1)
>>> cr.fit(X_train, y_train)
>>> pred, lower, upper = cr.predict_interval(X_test)
"""

import copy
import inspect
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np

from smelt._smelt import (
    LocalizedConformal,
    SpatialBlockCV,
    SplitConformal,
    moran_residuals,
)

# smelt learners whose fit() and predict() take the coordinates.
_SPATIAL_LEARNERS = {"GeoXGBoost", "KrigingHybrid"}


# ---------------------------------------------------------------- helpers
def uses_coords(learner):
    """Whether ``learner.fit`` / ``predict`` take a ``coords`` argument.

    True for smelt's spatial learners, for any object with a truthy
    ``uses_coords`` attribute, and for any object whose ``fit`` signature
    names a ``coords`` parameter.
    """
    flag = getattr(learner, "uses_coords", None)
    if flag is not None:
        return bool(flag)
    if type(learner).__name__ in _SPATIAL_LEARNERS:
        return True
    try:
        return "coords" in inspect.signature(learner.fit).parameters
    except (TypeError, ValueError):  # builtin without an inspectable signature
        return False


def clone_learner(learner):
    """An unfitted copy of ``learner`` with the same hyperparameters.

    scikit-learn estimators (including pipelines and meta-estimators) are
    cloned with ``sklearn.base.clone``; other objects with ``get_params()``
    (smelt's learners) are rebuilt from it; anything else is deep-copied.
    """
    try:
        from sklearn.base import BaseEstimator, clone
    except ImportError:
        BaseEstimator = ()
    if BaseEstimator and isinstance(learner, BaseEstimator):
        return clone(learner)
    get_params = getattr(learner, "get_params", None)
    if callable(get_params):
        try:
            return type(learner)(**get_params())
        except TypeError:
            pass
    return copy.deepcopy(learner)


def _as_xy(X, y=None):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
    if y is None:
        return X
    y = np.asarray(y)
    if y.dtype.kind in "iub":
        raise ValueError(
            "smelt.interop works with regression targets; y has an integer "
            "dtype. Convert it to float if it is a continuous quantity."
        )
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if len(y) != X.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {len(y)}")
    return X, y


def _as_coords(coords, n):
    c = np.asarray(coords, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 2:
        raise ValueError(f"coords must have shape (n_samples, 2), got {c.shape}")
    if c.shape[0] != n:
        raise ValueError(f"coords has {c.shape[0]} rows but the data have {n}")
    if not np.isfinite(c).all():
        raise ValueError("coords contains NaN or infinite values")
    return c


def _fit(learner, X, y, coords):
    if uses_coords(learner):
        if coords is None:
            raise ValueError(f"{type(learner).__name__} needs coords")
        learner.fit(X, y, coords)
    else:
        learner.fit(X, y)
    return learner


def _predict(learner, X, coords):
    if uses_coords(learner):
        if coords is None:
            raise ValueError(f"{type(learner).__name__} needs coords")
        pred = learner.predict(X, coords)
    else:
        pred = learner.predict(X)
    pred = np.asarray(pred, dtype=np.float64).ravel()
    if len(pred) != X.shape[0]:
        raise ValueError(
            f"{type(learner).__name__}.predict returned {len(pred)} values "
            f"for {X.shape[0]} rows"
        )
    return pred


def _splits(cv, X, y, coords, groups):
    n = X.shape[0]
    if isinstance(cv, int):
        cv = SpatialBlockCV(cv, coords)
    if hasattr(cv, "splits"):  # smelt resampling strategy
        pairs = cv.splits(n)
    elif hasattr(cv, "split"):  # scikit-learn splitter
        pairs = cv.split(X, y, groups)
    else:  # an iterable of (train, test) index pairs
        pairs = cv
    out = []
    for tr, te in pairs:
        tr = np.asarray(tr, dtype=np.intp)
        te = np.asarray(te, dtype=np.intp)
        if len(tr) and len(te):
            out.append((tr, te))
    if not out:
        raise ValueError("the resampling strategy produced no usable folds")
    return out


def rmse(y_true, y_pred):
    """Root mean squared error."""
    d = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


# ---------------------------------------------------------------- spatial CV
@dataclass
class SpatialCVResult:
    """Result of :func:`spatial_cv`.

    Attributes
    ----------
    folds : list of dict
        One entry per fold: ``n_train``, ``n_test``, every metric, and
        ``moran_i`` / ``moran_p`` (Moran's I of the fold's residuals and its
        two-sided p-value under the randomisation assumption; NaN when the
        fold has fewer than four test points).
    mean, std : dict
        Mean and standard deviation of each score over the folds.
    oof : numpy.ndarray
        Out-of-fold prediction of every sample (NaN for samples that never
        fall in a test fold; the last fold's value if a sample is tested
        more than once).
    """

    folds: list = field(default_factory=list)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    oof: np.ndarray = None

    def summary(self):
        """Fold-by-fold table as text."""
        keys = [k for k in self.folds[0] if k not in ("n_train", "n_test")]
        lines = ["fold  train   test" + "".join(f"{k:>11}" for k in keys)]
        for i, f in enumerate(self.folds):
            lines.append(f"{i + 1:>4}{f['n_train']:>7}{f['n_test']:>7}"
                         + "".join(f"{f[k]:>11.4f}" for k in keys))
        lines.append(f"{'mean':>18}" + "".join(f"{self.mean[k]:>11.4f}" for k in keys))
        return "\n".join(lines)


def spatial_cv(learner, X, y, coords, cv=5, metrics=None, moran=True, moran_k=8,
               groups=None):
    """Cross-validate any regressor and report the residual Moran's I.

    Parameters
    ----------
    learner : object with ``fit`` and ``predict``
        A scikit-learn estimator or pipeline, an ``xgboost`` / ``lightgbm``
        wrapper, a smelt learner, or an :class:`RscriptRegressor`. It is
        cloned for every fold and never modified. Learners that take the
        coordinates (see :func:`uses_coords`) receive those of the fold.
    X : array-like (n_samples, n_features)
    y : array-like (n_samples,), float
    coords : array-like (n_samples, 2)
        Projected coordinates. They are used to form the folds (when ``cv`` is
        an int), to compute Moran's I, and by spatial learners; they are never
        added to ``X``.
    cv : int, smelt resampling strategy, scikit-learn splitter, or iterable
        An int gives ``SpatialBlockCV(cv, coords)``. Any object with
        ``splits(n)`` (smelt) or ``split(X, y, groups)`` (scikit-learn) is
        accepted, as is an iterable of ``(train_idx, test_idx)`` pairs, so the
        same folds can be given to several learners.
    metrics : dict of name -> callable(y_true, y_pred), optional
        Default ``{"rmse": rmse}``.
    moran : bool
        Report Moran's I of the residuals of each fold.
    moran_k : int
        Number of nearest neighbours of the spatial weights.
    groups : array-like, optional
        Passed to a scikit-learn splitter.

    Returns
    -------
    SpatialCVResult
    """
    X, y = _as_xy(X, y)
    coords = _as_coords(coords, X.shape[0])
    metrics = dict(metrics) if metrics else {"rmse": rmse}
    for name in ("n_train", "n_test", "moran_i", "moran_p"):
        if name in metrics:
            raise ValueError(f"'{name}' is a reserved result key, not a metric name")

    oof = np.full(len(y), np.nan)
    folds = []
    for tr, te in _splits(cv, X, y, coords, groups):
        model = _fit(clone_learner(learner), X[tr], y[tr], coords[tr])
        pred = _predict(model, X[te], coords[te])
        oof[te] = pred
        row = {"n_train": int(len(tr)), "n_test": int(len(te))}
        for name, fn in metrics.items():
            row[name] = float(fn(y[te], pred))
        if moran:
            k = min(moran_k, len(te) - 1)
            row["moran_i"] = row["moran_p"] = float("nan")
            if len(te) >= 4 and np.ptp(y[te] - pred) > 0:  # Moran's I needs at least 4 sites
                r = moran_residuals(y[te].tolist(), pred.tolist(), coords[te], k=k)
                row["moran_i"], row["moran_p"] = float(r.i), float(r.p_value)
        folds.append(row)

    keys = [k for k in folds[0] if k not in ("n_train", "n_test")]
    vals = {k: np.array([f[k] for f in folds], dtype=np.float64) for k in keys}
    return SpatialCVResult(
        folds=folds,
        mean={k: float(np.nanmean(v)) for k, v in vals.items()},
        std={k: float(np.nanstd(v)) for k, v in vals.items()},
        oof=oof,
    )


# ---------------------------------------------------------------- conformal
class ConformalizedRegressor:
    """Split-conformal prediction intervals around any regressor.

    ``fit`` holds out a calibration set, fits a clone of ``learner`` on the
    rest, and calibrates the interval half-width on the held-out absolute
    residuals. With ``localized=True`` the calibration scores are weighted by
    their proximity to each prediction location, so the width follows the
    local scale of the residuals.

    Parameters
    ----------
    learner : object with ``fit`` and ``predict``
    alpha : float
        Miscoverage level; intervals target ``1 - alpha`` coverage.
    cal_fraction : float
        Share of the training data held out for calibration.
    localized : bool
        Use the spatially weighted (localized) variant; needs ``coords`` and
        ``bandwidth``.
    bandwidth : float, optional
        Kernel bandwidth of the localized variant, in the units of ``coords``.
    kernel : {"gaussian", "exponential"}
    seed : int
        Seed of the calibration split.
    """

    def __init__(self, learner, alpha=0.1, cal_fraction=0.25, localized=False,
                 bandwidth=None, kernel="gaussian", seed=42):
        if not 0.0 < cal_fraction < 1.0:
            raise ValueError("cal_fraction must be in (0, 1)")
        if localized and bandwidth is None:
            raise ValueError("localized=True needs a bandwidth")
        self.learner = learner
        self.alpha = alpha
        self.cal_fraction = cal_fraction
        self.localized = localized
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.seed = seed
        self.model_ = None
        self.conformal_ = None
        self.cal_idx_ = None

    def get_params(self, deep=False):
        return dict(learner=self.learner, alpha=self.alpha, cal_fraction=self.cal_fraction,
                    localized=self.localized, bandwidth=self.bandwidth, kernel=self.kernel,
                    seed=self.seed)

    @property
    def uses_coords(self):
        return self.localized or uses_coords(self.learner)

    def fit(self, X, y, coords=None, cal_idx=None):
        """Fit on one part of the data and calibrate on the other.

        ``cal_idx`` (optional) gives the calibration rows explicitly, for
        example a spatially separated block; otherwise they are drawn at
        random with ``seed``.
        """
        X, y = _as_xy(X, y)
        n = len(y)
        if coords is not None:
            coords = _as_coords(coords, n)
        if self.uses_coords and coords is None:
            raise ValueError("this configuration needs coords in fit()")
        if cal_idx is None:
            n_cal = int(round(self.cal_fraction * n))
            if n_cal < 1 or n_cal >= n:
                raise ValueError(f"cal_fraction leaves {n_cal} of {n} rows for calibration")
            cal_idx = np.random.default_rng(self.seed).permutation(n)[:n_cal]
        cal_idx = np.asarray(cal_idx, dtype=np.intp)
        mask = np.ones(n, dtype=bool)
        mask[cal_idx] = False
        fit_idx = np.flatnonzero(mask)
        if len(fit_idx) == 0 or len(cal_idx) == 0:
            raise ValueError("both the fitting and the calibration part need rows")

        sub = (lambda idx: coords[idx]) if coords is not None else (lambda idx: None)
        self.model_ = _fit(clone_learner(self.learner), X[fit_idx], y[fit_idx], sub(fit_idx))
        cal_pred = _predict(self.model_, X[cal_idx], sub(cal_idx))
        if self.localized:
            self.conformal_ = LocalizedConformal(self.alpha, float(self.bandwidth), self.kernel)
            self.conformal_.calibrate_from_predictions(
                cal_pred.tolist(), y[cal_idx].tolist(), coords[cal_idx])
        else:
            self.conformal_ = SplitConformal(self.alpha)
            self.conformal_.calibrate_from_predictions(cal_pred.tolist(), y[cal_idx].tolist())
        self.cal_idx_ = cal_idx
        return self

    def _check(self, X, coords):
        if self.model_ is None:
            raise RuntimeError("not fitted. Call fit(X, y) first.")
        X = _as_xy(X)
        if coords is not None:
            coords = _as_coords(coords, X.shape[0])
        if self.uses_coords and coords is None:
            raise ValueError("this configuration needs coords")
        return X, coords

    def predict(self, X, coords=None):
        """Point predictions of the fitted learner."""
        X, coords = self._check(X, coords)
        return _predict(self.model_, X, coords)

    def predict_interval(self, X, coords=None):
        """``(prediction, lower, upper)`` arrays."""
        X, coords = self._check(X, coords)
        pred = _predict(self.model_, X, coords)
        if self.localized:
            lower, upper = self.conformal_.predict_interval(pred.tolist(), coords)
        else:
            lower, upper = self.conformal_.predict_interval(pred.tolist())
        return pred, np.asarray(lower), np.asarray(upper)


# ---------------------------------------------------------------- R learners
class RscriptRegressor:
    """A regressor fitted in R, usable wherever a ``fit`` / ``predict`` object is.

    ``code`` is R code that fits a model on the data frame ``train`` and
    assigns the predictions for the data frame ``test`` to a numeric vector
    ``pred``. Both data frames have the feature columns (named by
    ``feature_names``, default ``x1 ... xp``); ``train`` also has the response
    ``y``. With ``uses_coords=True`` the data frames ``train_coords`` and
    ``test_coords`` (columns ``X`` and ``Y``) are available too.

    The model is fitted when ``predict`` is called: ``fit`` only stores the
    training data, and each ``predict`` runs one ``Rscript`` process that fits
    and predicts. Data are exchanged as CSV with full double precision. This
    needs no Python-R bridge, only ``Rscript`` on the PATH.

    Example
    -------
    >>> ranger = RscriptRegressor('''
    ...     library(ranger)
    ...     m <- ranger(y ~ ., data = train, num.trees = 500, seed = 1)
    ...     pred <- predict(m, data = test)$predictions
    ... ''')
    >>> result = spatial_cv(ranger, X, y, coords, cv=5)
    """

    def __init__(self, code, feature_names=None, uses_coords=False, rscript="Rscript",
                 timeout=600):
        self.code = code
        self.feature_names = feature_names
        self.uses_coords = uses_coords
        self.rscript = rscript
        self.timeout = timeout
        self._train = None

    def get_params(self, deep=False):
        return dict(code=self.code, feature_names=self.feature_names,
                    uses_coords=self.uses_coords, rscript=self.rscript, timeout=self.timeout)

    def _names(self, p):
        names = list(self.feature_names) if self.feature_names is not None else \
            [f"x{j + 1}" for j in range(p)]
        if len(names) != p:
            raise ValueError(f"feature_names has {len(names)} names for {p} features")
        if "y" in names:
            raise ValueError("a feature cannot be named 'y' (reserved for the response)")
        return names

    def fit(self, X, y, coords=None):
        X, y = _as_xy(X, y)
        if self.uses_coords:
            if coords is None:
                raise ValueError("uses_coords=True needs coords in fit()")
            coords = _as_coords(coords, len(y))
        self._names(X.shape[1])
        self._train = (X, y, coords if self.uses_coords else None)
        return self

    @staticmethod
    def _write(path, header, *blocks):
        data = np.column_stack(blocks)
        np.savetxt(path, data, delimiter=",", header=",".join(header), comments="", fmt="%.17g")

    def predict(self, X, coords=None):
        if self._train is None:
            raise RuntimeError("not fitted. Call fit(X, y) first.")
        if shutil.which(self.rscript) is None:
            raise RuntimeError(f"'{self.rscript}' not found on the PATH")
        Xtr, ytr, ctr = self._train
        X = _as_xy(X)
        if X.shape[1] != Xtr.shape[1]:
            raise ValueError(f"X has {X.shape[1]} features, the training data {Xtr.shape[1]}")
        names = self._names(X.shape[1])
        if self.uses_coords:
            if coords is None:
                raise ValueError("uses_coords=True needs coords in predict()")
            coords = _as_coords(coords, X.shape[0])
        with tempfile.TemporaryDirectory(prefix="smelt_r_") as d:
            self._write(os.path.join(d, "train.csv"), names + ["y"], Xtr, ytr)
            self._write(os.path.join(d, "test.csv"), names, X)
            read = ['train <- read.csv("train.csv", check.names = FALSE)',
                    'test <- read.csv("test.csv", check.names = FALSE)']
            if self.uses_coords:
                self._write(os.path.join(d, "train_coords.csv"), ["X", "Y"], ctr)
                self._write(os.path.join(d, "test_coords.csv"), ["X", "Y"], coords)
                read += ['train_coords <- read.csv("train_coords.csv")',
                         'test_coords <- read.csv("test_coords.csv")']
            script = "\n".join(read + [
                self.code,
                'if (!exists("pred")) stop("the R code did not create `pred`")',
                "pred <- as.numeric(pred)",
                "if (length(pred) != nrow(test)) stop(sprintf(",
                '  "`pred` has %d values for %d test rows", length(pred), nrow(test)))',
                'if (anyNA(pred)) stop(sprintf("`pred` has %d missing values", sum(is.na(pred))))',
                'write.table(format(pred, digits = 17), "pred.csv", quote = FALSE,',
                "            row.names = FALSE, col.names = FALSE)",
            ])
            with open(os.path.join(d, "run.R"), "w") as fh:
                fh.write(script + "\n")
            proc = subprocess.run([self.rscript, "--vanilla", "run.R"], cwd=d,
                                  capture_output=True, text=True, timeout=self.timeout)
            if proc.returncode != 0:
                raise RuntimeError("R failed:\n" + proc.stderr.strip()[-2000:])
            pred = np.loadtxt(os.path.join(d, "pred.csv"), dtype=np.float64, ndmin=1)
        return pred


__all__ = [
    "spatial_cv",
    "SpatialCVResult",
    "ConformalizedRegressor",
    "RscriptRegressor",
    "clone_learner",
    "uses_coords",
    "rmse",
]
