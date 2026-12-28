//! Area of applicability (AOA) of a prediction model.
//!
//! Implements the dissimilarity index (DI) and area of applicability of
//! Meyer & Pebesma (2021, *Methods in Ecology and Evolution* 12:1620-1633),
//! following the reference implementation in the R package CAST
//! (`trainDI()` / `aoa()`, versions 1.1.2 and 1.2.0, Euclidean distance).
//!
//! The algorithm, step by step:
//!
//! 1. Predictors are standardized with the mean and (n−1) standard deviation
//!    of the **training** data, then multiplied column-wise by non-negative
//!    variable weights (typically variable importance).
//! 2. For each training point `i`, `avg_i` is its mean distance to all other
//!    training points and `min_i` its distance to the nearest training point
//!    *of the training set of the CV fold in which `i` is a test point* (so the
//!    DI of the training data reflects the cross-validation it is compared
//!    with). Without folds, `min_i` is the distance to the nearest other point.
//! 3. `d̄ = mean(avg_i)`; `trainDI_i = min_i / d̄`.
//! 4. Threshold = `min(Q3 + 1.5·IQR, max(trainDI))` with R's type-7 quantiles.
//!    Note: the 2020 arXiv preprint of the method used the 0.95 quantile; CAST
//!    and the published version use the outlier-removed maximum implemented here.
//! 5. For a new point, `DI = (distance to nearest training point) / d̄`; it is
//!    inside the AOA when `DI <= threshold`.
//!
//! Not (yet) implemented relative to CAST: Mahalanobis distance, the local
//! point density (LPD) and categorical predictors (one-hot encode them first;
//! CAST gives each dummy the weight of its parent variable).

use crate::{Result, SmeltError};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

/// Cross-validation folds as `(train_indices, test_indices)` pairs — the
/// same shape [`crate::resample::Resample::splits`] returns.
pub type Folds = [(Vec<usize>, Vec<usize>)];

/// The fitted dissimilarity-index reference: everything needed to compute
/// the DI and AOA of new data. Equivalent to CAST's `trainDI` object.
#[derive(Debug, Clone)]
pub struct TrainDI {
    /// Training predictors after scaling and weighting (n × p).
    train_sw: Array2<f64>,
    /// Column means of the raw training predictors.
    center: Vec<f64>,
    /// Column (n−1) standard deviations of the raw training predictors.
    scale: Vec<f64>,
    /// Variable weights actually applied (negatives clipped to 0).
    weight: Vec<f64>,
    /// Per training point: mean distance to all other training points.
    pub train_dist_avrg: Vec<f64>,
    /// Per training point: CV-aware nearest-neighbour distance (`NaN` when
    /// the point is never used as a test point in the supplied folds).
    pub train_dist_min: Vec<f64>,
    /// `mean(train_dist_avrg)` — the normalizing constant `d̄`.
    pub train_dist_avrgmean: f64,
    /// DI of the training data (`NaN` where `train_dist_min` is `NaN`).
    pub train_di: Vec<f64>,
    /// AOA threshold on the DI.
    pub threshold: f64,
}

/// DI and AOA of new data.
#[derive(Debug, Clone)]
pub struct AoaResult {
    /// Dissimilarity index per row (`NaN` for rows with any missing predictor).
    pub di: Vec<f64>,
    /// `Some(true)` inside the AOA (`DI <= threshold`), `Some(false)` outside,
    /// `None` for rows with any missing predictor.
    pub aoa: Vec<Option<bool>>,
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Type-7 sample quantile (R's default), over non-NaN values.
pub(crate) fn quantile_type7(values: &[f64], prob: f64) -> f64 {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let h = (n - 1) as f64 * prob;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}

/// CAST's AOA threshold: `min(Q3 + 1.5·IQR, max)` over non-NaN values.
pub fn di_threshold(train_di: &[f64]) -> f64 {
    let q1 = quantile_type7(train_di, 0.25);
    let q3 = quantile_type7(train_di, 0.75);
    let max = train_di
        .iter()
        .copied()
        .filter(|x| !x.is_nan())
        .fold(f64::NEG_INFINITY, f64::max);
    (q3 + 1.5 * (q3 - q1)).min(max)
}

impl TrainDI {
    /// Fit the DI reference on training predictors `train` (n × p).
    ///
    /// * `weight` — one non-negative weight per column (e.g. permutation
    ///   importance); `None` weights all variables equally. Negative weights
    ///   are set to 0; all-zero weights are an error.
    /// * `folds` — the CV folds used to validate the model. Each training
    ///   point must be a test point in at most one fold. `None` ignores CV
    ///   (CAST's `useCV = FALSE`).
    pub fn fit(
        train: ArrayView2<f64>,
        weight: Option<&[f64]>,
        folds: Option<&Folds>,
    ) -> Result<Self> {
        let (n, p) = train.dim();
        if n < 2 {
            return Err(SmeltError::InvalidParameter(
                "TrainDI requires at least two training points".into(),
            ));
        }
        if p == 0 {
            return Err(SmeltError::InvalidParameter(
                "TrainDI requires at least one predictor".into(),
            ));
        }
        if train.iter().any(|x| !x.is_finite()) {
            return Err(SmeltError::InvalidParameter(
                "TrainDI: training predictors must be finite (no NaN/inf)".into(),
            ));
        }

        // Weights.
        let weight: Vec<f64> = match weight {
            None => vec![1.0; p],
            Some(w) => {
                if w.len() != p {
                    return Err(SmeltError::DimensionMismatch {
                        expected: p,
                        got: w.len(),
                    });
                }
                if w.iter().any(|x| x.is_nan()) {
                    return Err(SmeltError::InvalidParameter(
                        "TrainDI: weights must not be NaN".into(),
                    ));
                }
                w.iter().map(|&x| x.max(0.0)).collect()
            }
        };
        if weight.iter().sum::<f64>() == 0.0 {
            return Err(SmeltError::InvalidParameter(
                "TrainDI: weights sum to 0".into(),
            ));
        }

        // Scaling parameters (R's scale(): colMeans, then sqrt(sum(v^2)/(n-1))
        // of the centred column).
        let mut center = vec![0.0; p];
        let mut scale = vec![0.0; p];
        for j in 0..p {
            let col = train.column(j);
            let m = col.sum() / n as f64;
            let ss: f64 = col.iter().map(|x| (x - m) * (x - m)).sum();
            let s = (ss / (n - 1) as f64).sqrt();
            if s == 0.0 {
                return Err(SmeltError::InvalidParameter(format!(
                    "TrainDI: predictor {j} has no variance in the training data"
                )));
            }
            center[j] = m;
            scale[j] = s;
        }
        let mut train_sw = Array2::<f64>::zeros((n, p));
        for i in 0..n {
            for j in 0..p {
                train_sw[[i, j]] = (train[[i, j]] - center[j]) / scale[j] * weight[j];
            }
        }

        // Fold lookup: test fold of each point, and per-fold training mask.
        let fold_of: Option<(Vec<Option<usize>>, Vec<Vec<bool>>)> = match folds {
            None => None,
            Some(folds) => {
                let mut fold_of = vec![None; n];
                let mut train_masks = Vec::with_capacity(folds.len());
                for (f, (tr, te)) in folds.iter().enumerate() {
                    for &i in te {
                        if i >= n {
                            return Err(SmeltError::InvalidParameter(format!(
                                "TrainDI: test index {i} out of range for {n} points"
                            )));
                        }
                        if fold_of[i].is_some() {
                            return Err(SmeltError::InvalidParameter(format!(
                                "TrainDI: point {i} is a test point in more than one fold"
                            )));
                        }
                        fold_of[i] = Some(f);
                    }
                    let mut mask = vec![false; n];
                    for &i in tr {
                        if i >= n {
                            return Err(SmeltError::InvalidParameter(format!(
                                "TrainDI: train index {i} out of range for {n} points"
                            )));
                        }
                        mask[i] = true;
                    }
                    train_masks.push(mask);
                }
                Some((fold_of, train_masks))
            }
        };

        let rows: Vec<Vec<f64>> = (0..n).map(|i| train_sw.row(i).to_vec()).collect();
        let per_point: Vec<(f64, f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut sum = 0.0;
                let mut min = f64::INFINITY;
                let mask = match &fold_of {
                    None => Some(None),
                    Some((fold_of, masks)) => fold_of[i].map(|f| Some(&masks[f])),
                };
                for k in 0..n {
                    if k == i {
                        continue;
                    }
                    let d = sq_dist(&rows[i], &rows[k]).sqrt();
                    sum += d;
                    if let Some(m) = mask
                        && m.is_none_or(|m| m[k])
                        && d < min
                    {
                        min = d;
                    }
                }
                // Never a test point -> NA in CAST. A test point whose fold
                // has no other training point keeps +inf (R's min() of an
                // empty set), which CAST then propagates.
                let min = if mask.is_none() { f64::NAN } else { min };
                (sum / (n - 1) as f64, min)
            })
            .collect();

        let train_dist_avrg: Vec<f64> = per_point.iter().map(|x| x.0).collect();
        let train_dist_min: Vec<f64> = per_point.iter().map(|x| x.1).collect();
        let train_dist_avrgmean = train_dist_avrg.iter().sum::<f64>() / n as f64;
        let train_di: Vec<f64> = train_dist_min
            .iter()
            .map(|d| d / train_dist_avrgmean)
            .collect();
        if train_di.iter().all(|x| x.is_nan()) {
            return Err(SmeltError::InvalidParameter(
                "TrainDI: no training point is a test point in the supplied folds".into(),
            ));
        }
        let threshold = di_threshold(&train_di);

        Ok(Self {
            train_sw,
            center,
            scale,
            weight,
            train_dist_avrg,
            train_dist_min,
            train_dist_avrgmean,
            train_di,
            threshold,
        })
    }

    /// Number of predictors the reference was fitted on.
    pub fn n_features(&self) -> usize {
        self.center.len()
    }

    /// Variable weights actually applied (negatives clipped to 0).
    pub fn weight(&self) -> &[f64] {
        &self.weight
    }

    /// DI and AOA of new data (rows × the same predictors, same order).
    /// Rows with any non-finite value get `DI = NaN` and `aoa = None`.
    pub fn predict(&self, newdata: ArrayView2<f64>) -> Result<AoaResult> {
        let p = self.n_features();
        if newdata.ncols() != p {
            return Err(SmeltError::DimensionMismatch {
                expected: p,
                got: newdata.ncols(),
            });
        }
        let train_rows: Vec<Vec<f64>> = (0..self.train_sw.nrows())
            .map(|i| self.train_sw.row(i).to_vec())
            .collect();
        let di: Vec<f64> = (0..newdata.nrows())
            .into_par_iter()
            .map(|r| {
                let row = newdata.row(r);
                if row.iter().any(|x| !x.is_finite()) {
                    return f64::NAN;
                }
                let q: Vec<f64> = (0..p)
                    .map(|j| (row[j] - self.center[j]) / self.scale[j] * self.weight[j])
                    .collect();
                let min = train_rows
                    .iter()
                    .map(|t| sq_dist(&q, t))
                    .fold(f64::INFINITY, f64::min);
                min.sqrt() / self.train_dist_avrgmean
            })
            .collect();
        let aoa = di
            .iter()
            .map(|&d| {
                if d.is_nan() {
                    None
                } else {
                    Some(d <= self.threshold)
                }
            })
            .collect();
        Ok(AoaResult { di, aoa })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn quantile_matches_r_type7() {
        // quantile(c(1,2,3,4,10), c(.25,.75)) in R -> 2, 4
        let v = [1.0, 2.0, 3.0, 4.0, 10.0];
        assert_eq!(quantile_type7(&v, 0.25), 2.0);
        assert_eq!(quantile_type7(&v, 0.75), 4.0);
        // quantile(c(1,2,3,4), .75) -> 3.25
        assert!((quantile_type7(&[1.0, 2.0, 3.0, 4.0], 0.75) - 3.25).abs() < 1e-15);
    }

    #[test]
    fn threshold_capped_at_max() {
        // Q3 + 1.5 IQR = 4 + 3 = 7 < 10 -> 7
        assert_eq!(di_threshold(&[1.0, 2.0, 3.0, 4.0, 10.0]), 7.0);
        // Uniform values: IQR = 0 -> Q3 = max
        assert_eq!(di_threshold(&[1.0, 1.0, 1.0]), 1.0);
    }

    #[test]
    fn training_point_has_zero_di_and_far_point_is_outside() {
        let train = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
        let t = TrainDI::fit(train.view(), None, None).unwrap();
        let new = array![[0.0, 0.0], [50.0, 50.0], [f64::NAN, 0.0]];
        let r = t.predict(new.view()).unwrap();
        assert_eq!(r.di[0], 0.0);
        assert_eq!(r.aoa[0], Some(true));
        assert_eq!(r.aoa[1], Some(false));
        assert!(r.di[2].is_nan());
        assert_eq!(r.aoa[2], None);
    }

    #[test]
    fn rejects_point_in_two_test_folds_and_zero_variance() {
        let train = array![[0.0, 1.0], [1.0, 2.0], [2.0, 0.0]];
        let folds = vec![(vec![2], vec![0, 1]), (vec![1], vec![0, 2])];
        assert!(TrainDI::fit(train.view(), None, Some(&folds)).is_err());
        let flat = array![[0.0, 1.0], [0.0, 2.0], [0.0, 0.0]];
        assert!(TrainDI::fit(flat.view(), None, None).is_err());
    }

    #[test]
    fn never_tested_point_is_nan() {
        let train = array![[0.0], [1.0], [2.0], [4.0]];
        let folds = vec![(vec![2, 3], vec![0, 1]), (vec![0, 1], vec![2])];
        let t = TrainDI::fit(train.view(), None, Some(&folds)).unwrap();
        assert!(t.train_di[3].is_nan());
        assert!(!t.train_di[0].is_nan());
    }
}
