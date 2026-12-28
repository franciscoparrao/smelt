//! k-fold nearest-neighbour distance matching (kNNDM) cross-validation.
//!
//! Linnenbrink, Milà, Ludwig & Meyer (2024), *kNNDM CV: k-fold
//! nearest-neighbour distance matching cross-validation for map accuracy
//! estimation*, Geoscientific Model Development 17:5897-5912,
//! doi:10.5194/gmd-17-5897-2024. Follows the reference implementation
//! `CAST::knndm()` (geographical space, projected coordinates,
//! hierarchical clustering; CAST 1.1.2 and 1.2.0 agree on every step below).
//!
//! kNNDM searches for k folds whose test→train nearest-neighbour distance
//! (NND) distribution `Gj*` best matches the prediction→train NND
//! distribution `Gij`, measured by the Wasserstein-1 distance `W` between the
//! two empirical CDFs:
//!
//! 1. `Gj` = training-point NNDs (leave-one-out); `Gij` = prediction-point
//!    NNDs to the training points.
//! 2. One-sided two-sample KS test, H1: `Gj` is stochastically smaller than
//!    `Gij` (training data clustered relative to the prediction area). If
//!    p ≥ 0.05, a random k-fold CV is returned.
//! 3. Otherwise the training coordinates are clustered (Ward.D2) and, for
//!    every `q` in a log-spaced grid from `k` to `n − 2`, the `q` clusters are
//!    merged into `k` folds: clusters with at least `n/k` points keep their own
//!    fold; the rest are dealt round-robin to the remaining folds in the order
//!    of their centroids' projection on the first principal component of the
//!    coordinates. Configurations with a fold larger than `maxp · n` are
//!    discarded. The configuration with the smallest `W` is returned.
//!
//! Differences from CAST, on purpose: the random-CV branch uses this crate's
//! RNG (so its folds differ from R's, as any two RNGs would), and the KS
//! p-value is always the asymptotic one — R uses the exact distribution when
//! `n_train · n_pred < 10000` ([`KnndmResult::ks_exact_in_r`] flags those
//! cases). k-means clustering, great-circle distances, feature-space kNNDM
//! and the train/test-split mode are not implemented.

use super::Resample;
use crate::{Result, SmeltError};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

/// kNNDM cross-validation in geographical space (projected coordinates).
///
/// # Examples
///
/// ```
/// use smelt_ml::resample::{Knndm, Resample};
///
/// // Two tight clusters of training points, prediction area spread around.
/// let mut train = Vec::new();
/// for i in 0..20 { train.push((i as f64 * 0.01, 0.0)); }
/// for i in 0..20 { train.push((10.0 + i as f64 * 0.01, 10.0)); }
/// let pred: Vec<(f64, f64)> = (0..400)
///     .map(|i| ((i % 20) as f64 * 0.5, (i / 20) as f64 * 0.5))
///     .collect();
/// // maxp must exceed 1/k, so k = 2 needs more than the 0.5 default.
/// let cv = Knndm::new(2, train, pred).with_maxp(0.6);
/// let splits = cv.splits(40).unwrap();
/// assert_eq!(splits.len(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct Knndm {
    k: usize,
    train: Vec<(f64, f64)>,
    pred: Vec<(f64, f64)>,
    maxp: f64,
    nk_len: usize,
    seed: u64,
}

/// Full output of [`Knndm::fit`], mirroring CAST's `knndm` object.
#[derive(Debug, Clone)]
pub struct KnndmResult {
    /// Fold label (0-based) of every training point.
    pub clusters: Vec<usize>,
    /// `(train_indices, test_indices)` per fold.
    pub folds: Vec<(Vec<usize>, Vec<usize>)>,
    /// Training-point leave-one-out NNDs.
    pub gj: Vec<f64>,
    /// Prediction-point NNDs to the training points.
    pub gij: Vec<f64>,
    /// Test→train NNDs under the selected folds.
    pub gjstar: Vec<f64>,
    /// Wasserstein-1 distance between the ECDFs of `gjstar` and `gij`.
    pub w: f64,
    /// Number of intermediate clusters of the selected configuration;
    /// `None` when the KS test led to a random CV.
    pub q: Option<usize>,
    /// One-sided KS statistic `D+ = max(F_gj − F_gij)`.
    pub ks_statistic: f64,
    /// Asymptotic p-value of the one-sided KS test.
    pub ks_p_value: f64,
    /// `true` when R would have used the exact KS p-value instead
    /// (`n_train · n_pred < 10000`), so the decision may differ near 0.05.
    pub ks_exact_in_r: bool,
    /// Grid of `q` values tried and their `W` (`NaN` for discarded ones).
    pub grid: Vec<(usize, f64)>,
}

impl Knndm {
    /// kNNDM with `k` folds for training coordinates `train` and prediction
    /// locations `pred` (same projected CRS). Defaults: `maxp = 0.5`,
    /// a 100-value grid, seed 42.
    pub fn new(k: usize, train: Vec<(f64, f64)>, pred: Vec<(f64, f64)>) -> Self {
        Self {
            k,
            train,
            pred,
            maxp: 0.5,
            nk_len: 100,
            seed: 42,
        }
    }

    /// Maximum proportion of the training points allowed in one fold
    /// (strictly between `1/k` and 1; CAST default 0.5, which therefore
    /// requires `k >= 3`).
    pub fn with_maxp(mut self, maxp: f64) -> Self {
        self.maxp = maxp;
        self
    }

    /// Length of the log-spaced grid of intermediate cluster counts before
    /// de-duplication (CAST default 100).
    pub fn with_grid_len(mut self, nk_len: usize) -> Self {
        self.nk_len = nk_len;
        self
    }

    /// Seed for the random-CV branch.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Run kNNDM and return the folds with all diagnostics.
    pub fn fit(&self) -> Result<KnndmResult> {
        let n = self.train.len();
        let k = self.k;
        if k < 2 {
            return Err(SmeltError::InvalidParameter("Knndm requires k >= 2".into()));
        }
        if n < k + 3 {
            return Err(SmeltError::InvalidParameter(format!(
                "Knndm requires at least k + 3 = {} training points, got {n}",
                k + 3
            )));
        }
        if self.pred.is_empty() {
            return Err(SmeltError::InvalidParameter(
                "Knndm requires at least one prediction point".into(),
            ));
        }
        if !(self.maxp < 1.0 && self.maxp > 1.0 / k as f64) {
            return Err(SmeltError::InvalidParameter(format!(
                "Knndm: maxp must be strictly between 1/k and 1, got {}",
                self.maxp
            )));
        }
        if self.nk_len < 2 {
            return Err(SmeltError::InvalidParameter(
                "Knndm: grid length must be at least 2".into(),
            ));
        }
        if self
            .train
            .iter()
            .chain(&self.pred)
            .any(|(x, y)| !x.is_finite() || !y.is_finite())
        {
            return Err(SmeltError::InvalidParameter(
                "Knndm: coordinates must be finite".into(),
            ));
        }

        let gj = loo_nnd(&self.train);
        let gij: Vec<f64> = self.pred.iter().map(|p| nnd_to(p, &self.train)).collect();
        let (ks_statistic, ks_p_value) = ks_greater(&gj, &gij);
        let ks_exact_in_r = (n * gij.len()) < 10_000;

        if ks_p_value >= 0.05 {
            // Random k-fold CV: sample(rep(1:k, ceiling(n/k)), n).
            let mut labels: Vec<usize> = (0..n.div_ceil(k)).flat_map(|_| 0..k).collect();
            let mut rng = StdRng::seed_from_u64(self.seed);
            labels.shuffle(&mut rng);
            labels.truncate(n);
            let gjstar = cv_nnd(&self.train, &labels);
            let w = wasserstein1(&gjstar, &gij);
            return Ok(KnndmResult {
                folds: folds_from_labels(&labels),
                clusters: labels,
                gj,
                gij,
                gjstar,
                w,
                q: None,
                ks_statistic,
                ks_p_value,
                ks_exact_in_r,
                grid: Vec::new(),
            });
        }

        let merges = ward_d2(&self.train);
        let grid_q = cluster_grid(k, n, self.nk_len);
        let pc1 = first_pc(&self.train);

        let mut grid = Vec::with_capacity(grid_q.len());
        let mut best: Option<(f64, usize, Vec<usize>)> = None;
        for &q in &grid_q {
            let clust = cutree(&merges, n, q);
            let labels = merge_clusters(&self.train, &clust, q, k, &pc1);
            let mut counts = vec![0usize; k];
            for &l in &labels {
                counts[l] += 1;
            }
            if counts.iter().any(|&c| c as f64 / n as f64 > self.maxp) {
                grid.push((q, f64::NAN));
                continue;
            }
            let gjstar = cv_nnd(&self.train, &labels);
            let w = wasserstein1(&gjstar, &gij);
            grid.push((q, w));
            // which.min: first minimum wins.
            if best.as_ref().is_none_or(|(bw, _, _)| w < *bw) {
                best = Some((w, q, labels));
            }
        }
        let Some((w, q, labels)) = best else {
            return Err(SmeltError::InvalidParameter(
                "Knndm: no fold configuration satisfies maxp; increase maxp".into(),
            ));
        };
        let gjstar = cv_nnd(&self.train, &labels);
        Ok(KnndmResult {
            folds: folds_from_labels(&labels),
            clusters: labels,
            gj,
            gij,
            gjstar,
            w,
            q: Some(q),
            ks_statistic,
            ks_p_value,
            ks_exact_in_r,
            grid,
        })
    }
}

impl Resample for Knndm {
    fn splits(&self, n_samples: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        if self.train.len() != n_samples {
            return Err(SmeltError::DimensionMismatch {
                expected: n_samples,
                got: self.train.len(),
            });
        }
        Ok(self.fit()?.folds)
    }
}

#[inline]
fn dist(a: &(f64, f64), b: &(f64, f64)) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

fn nnd_to(p: &(f64, f64), set: &[(f64, f64)]) -> f64 {
    set.iter().map(|t| dist(p, t)).fold(f64::INFINITY, f64::min)
}

fn loo_nnd(pts: &[(f64, f64)]) -> Vec<f64> {
    (0..pts.len())
        .map(|i| {
            pts.iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, t)| dist(&pts[i], t))
                .fold(f64::INFINITY, f64::min)
        })
        .collect()
}

/// Test→train NND of every point given fold labels.
fn cv_nnd(pts: &[(f64, f64)], labels: &[usize]) -> Vec<f64> {
    (0..pts.len())
        .map(|i| {
            pts.iter()
                .enumerate()
                .filter(|(j, _)| labels[*j] != labels[i])
                .map(|(_, t)| dist(&pts[i], t))
                .fold(f64::INFINITY, f64::min)
        })
        .collect()
}

fn folds_from_labels(labels: &[usize]) -> Vec<(Vec<usize>, Vec<usize>)> {
    let k = labels.iter().copied().max().map_or(0, |m| m + 1);
    (0..k)
        .filter_map(|f| {
            let test: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] == f).collect();
            if test.is_empty() {
                return None;
            }
            let train: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] != f).collect();
            Some((train, test))
        })
        .collect()
}

fn ecdf_at(sorted: &[f64], x: f64) -> f64 {
    sorted.partition_point(|&v| v <= x) as f64 / sorted.len() as f64
}

/// One-sided two-sample KS test (`alternative = "greater"` in R:
/// `D+ = max(F_x − F_y)`), asymptotic p-value `exp(−2·nm/(n+m)·D²)`.
pub(crate) fn ks_greater(x: &[f64], y: &[f64]) -> (f64, f64) {
    let mut xs = x.to_vec();
    let mut ys = y.to_vec();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut pooled: Vec<f64> = xs.iter().chain(&ys).copied().collect();
    pooled.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pooled.dedup();
    let d = pooled
        .iter()
        .map(|&v| ecdf_at(&xs, v) - ecdf_at(&ys, v))
        .fold(0.0_f64, f64::max);
    let (n, m) = (x.len() as f64, y.len() as f64);
    let ne = n * m / (n + m);
    // R: 1 - (-expm1(-2 n q^2))
    let p = 1.0 - (-(-2.0 * ne * d * d).exp_m1());
    (d, p)
}

/// Wasserstein-1 distance between two empirical distributions:
/// `∫ |F_a − F_b| dx` (equals `twosamples::wass_stat(a, b)` with power 1).
pub(crate) fn wasserstein1(a: &[f64], b: &[f64]) -> f64 {
    let mut av = a.to_vec();
    let mut bv = b.to_vec();
    av.sort_by(|x, y| x.partial_cmp(y).unwrap());
    bv.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mut pooled: Vec<f64> = av.iter().chain(&bv).copied().collect();
    pooled.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mut w = 0.0;
    for i in 0..pooled.len() - 1 {
        let dx = pooled[i + 1] - pooled[i];
        if dx > 0.0 {
            w += (ecdf_at(&av, pooled[i]) - ecdf_at(&bv, pooled[i])).abs() * dx;
        }
    }
    w
}

/// `as.integer(round(exp(seq(log(k), log(n - 2), length.out = len))))`,
/// de-duplicated in order (R rounds half to even).
fn cluster_grid(k: usize, n: usize, len: usize) -> Vec<usize> {
    let from = (k as f64).ln();
    let to = ((n - 2) as f64).ln();
    let by = (to - from) / (len - 1) as f64;
    let mut out: Vec<usize> = Vec::with_capacity(len);
    for i in 0..len {
        let v = if i == len - 1 {
            to
        } else {
            from + i as f64 * by
        };
        let q = v.exp().round_ties_even() as usize;
        if !out.contains(&q) {
            out.push(q);
        }
    }
    out
}

/// Agglomerative clustering with Ward.D2 linkage on Euclidean distances, as
/// `hclust(dist(x), "ward.D2")`: Lance–Williams updates on squared
/// dissimilarities, merging the closest pair at each step. Returns the merge
/// sequence as (kept, absorbed) original-index pairs.
fn ward_d2(pts: &[(f64, f64)]) -> Vec<(usize, usize)> {
    let n = pts.len();
    // Squared Euclidean dissimilarities (ward.D2 squares the input).
    let mut d = vec![0.0f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let v = dist(&pts[i], &pts[j]).powi(2);
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }
    let mut size = vec![1.0f64; n];
    let mut active = vec![true; n];
    // Nearest neighbour among higher indices (as R's hclust.f).
    let mut nn = vec![usize::MAX; n];
    let mut nnd = vec![f64::INFINITY; n];
    let recompute = |i: usize, d: &[f64], active: &[bool], nn: &mut [usize], nnd: &mut [f64]| {
        let mut best = f64::INFINITY;
        let mut bj = usize::MAX;
        for j in (i + 1)..n {
            if active[j] && d[i * n + j] < best {
                best = d[i * n + j];
                bj = j;
            }
        }
        nn[i] = bj;
        nnd[i] = best;
    };
    for i in 0..n {
        recompute(i, &d, &active, &mut nn, &mut nnd);
    }
    let mut merges = Vec::with_capacity(n - 1);
    for _ in 0..(n - 1) {
        // Closest pair: first minimum in index order.
        let mut best = f64::INFINITY;
        let mut im = usize::MAX;
        for i in 0..n {
            if active[i] && nn[i] != usize::MAX && nnd[i] < best {
                best = nnd[i];
                im = i;
            }
        }
        let (i2, j2) = (im, nn[im]);
        merges.push((i2, j2));
        let (si, sj) = (size[i2], size[j2]);
        let dij = d[i2 * n + j2];
        for kk in 0..n {
            if !active[kk] || kk == i2 || kk == j2 {
                continue;
            }
            let sk = size[kk];
            let v = ((si + sk) * d[i2 * n + kk] + (sj + sk) * d[j2 * n + kk] - sk * dij)
                / (si + sj + sk);
            d[i2 * n + kk] = v;
            d[kk * n + i2] = v;
        }
        size[i2] = si + sj;
        active[j2] = false;
        for i in 0..n {
            if !active[i] {
                continue;
            }
            if i == i2 || nn[i] == i2 || nn[i] == j2 {
                recompute(i, &d, &active, &mut nn, &mut nnd);
            } else if i < i2 && d[i * n + i2] < nnd[i] {
                nn[i] = i2;
                nnd[i] = d[i * n + i2];
            }
        }
    }
    merges
}

/// Cut the merge sequence into `q` clusters. Labels are assigned in order of
/// first appearance of the observations, as `cutree()` does.
fn cutree(merges: &[(usize, usize)], n: usize, q: usize) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for &(a, b) in merges.iter().take(n - q) {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        parent[rb] = ra;
    }
    let mut label_of_root = vec![usize::MAX; n];
    let mut next = 0;
    (0..n)
        .map(|i| {
            let r = find(&mut parent, i);
            if label_of_root[r] == usize::MAX {
                label_of_root[r] = next;
                next += 1;
            }
            label_of_root[r]
        })
        .collect()
}

/// First principal axis of the coordinates: (centre, unit direction).
fn first_pc(pts: &[(f64, f64)]) -> ((f64, f64), (f64, f64)) {
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for p in pts {
        let (dx, dy) = (p.0 - mx, p.1 - my);
        a += dx * dx;
        b += dx * dy;
        c += dy * dy;
    }
    let l1 = (a + c) / 2.0 + (((a - c) / 2.0).powi(2) + b * b).sqrt();
    let (vx, vy) = if b.abs() > 0.0 {
        (b, l1 - a)
    } else if a >= c {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let norm = (vx * vx + vy * vy).sqrt();
    ((mx, my), (vx / norm, vy / norm))
}

/// Merge `q` clusters into `k` fold labels (CAST's `knndm_geo` inner step).
/// When `k` clusters are "large" (≥ n/k points each) they cover every point,
/// so each simply becomes a fold — CAST handles that case the same way
/// (`rep(integer(0), Inf)` is empty in R, not an error).
fn merge_clusters(
    pts: &[(f64, f64)],
    clust: &[usize],
    q: usize,
    k: usize,
    pc1: &((f64, f64), (f64, f64)),
) -> Vec<usize> {
    let n = pts.len();
    let mut cnt = vec![0usize; q];
    let mut sx = vec![0.0; q];
    let mut sy = vec![0.0; q];
    for (i, &c) in clust.iter().enumerate() {
        cnt[c] += 1;
        sx[c] += pts[i].0;
        sy[c] += pts[i].1;
    }
    let ((mx, my), (vx, vy)) = *pc1;
    let proj: Vec<f64> = (0..q)
        .map(|c| (sx[c] / cnt[c] as f64 - mx) * vx + (sy[c] / cnt[c] as f64 - my) * vy)
        .collect();
    // Stable sort of clusters (table order = label order) by projection.
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &b| proj[a].partial_cmp(&proj[b]).unwrap());
    let mut fold_of = vec![usize::MAX; q];
    let mut next = 0;
    for &c in &order {
        if cnt[c] as f64 >= n as f64 / k as f64 {
            fold_of[c] = next;
            next += 1;
        }
    }
    let free: Vec<usize> = (next..k).collect();
    let mut r = 0;
    for &c in &order {
        if fold_of[c] == usize::MAX {
            // Unreachable with `free` empty: k large clusters hold all n points.
            debug_assert!(!free.is_empty());
            fold_of[c] = free[r % free.len()];
            r += 1;
        }
    }
    clust.iter().map(|&c| fold_of[c]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasserstein_matches_hand_cases() {
        // twosamples::wass_stat(c(0,1), 0.5) == 0.5; (c(0,2), c(1,1,3)) == 1
        assert!((wasserstein1(&[0.0, 1.0], &[0.5]) - 0.5).abs() < 1e-15);
        assert!((wasserstein1(&[0.0, 2.0], &[1.0, 1.0, 3.0]) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn grid_is_log_spaced_and_deduplicated() {
        let g = cluster_grid(10, 100, 100);
        assert_eq!(g.first(), Some(&10));
        assert_eq!(g.last(), Some(&98));
        assert!(g.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn cutree_extremes() {
        let pts = vec![(0.0, 0.0), (0.1, 0.0), (5.0, 5.0), (5.1, 5.0)];
        let m = ward_d2(&pts);
        assert_eq!(cutree(&m, 4, 4), vec![0, 1, 2, 3]);
        assert_eq!(cutree(&m, 4, 2), vec![0, 0, 1, 1]);
        assert_eq!(cutree(&m, 4, 1), vec![0, 0, 0, 0]);
    }

    #[test]
    fn k_large_clusters_each_become_a_fold() {
        // Two tight groups of exactly n/k = 10 points: at q = k = 2 both are
        // "large"; CAST keeps that configuration (each group is a fold).
        let mut train = Vec::new();
        for i in 0..10 {
            train.push((10.0 + (i % 3) as f64 * 0.3, 10.0 + (i / 3) as f64 * 0.3));
        }
        for i in 0..10 {
            train.push((90.0 + (i % 3) as f64 * 0.3, 90.0 + (i / 3) as f64 * 0.3));
        }
        let clust = cutree(&ward_d2(&train), 20, 2);
        let labels = merge_clusters(&train, &clust, 2, 2, &first_pc(&train));
        assert!(labels[..10].iter().all(|&l| l == labels[0]));
        assert!(labels[10..].iter().all(|&l| l == labels[10]));
        assert_ne!(labels[0], labels[10]);
        let pred: Vec<(f64, f64)> = (0..1600)
            .map(|i| ((i % 40) as f64 * 2.5, (i / 40) as f64 * 2.5))
            .collect();
        let res = Knndm::new(2, train, pred).with_maxp(0.6).fit().unwrap();
        let q2 = res.grid.iter().find(|(q, _)| *q == 2).unwrap();
        assert!(q2.1.is_finite(), "q = 2 must be a valid configuration");
    }

    #[test]
    fn rejects_bad_maxp() {
        let t: Vec<(f64, f64)> = (0..20).map(|i| (i as f64, 0.0)).collect();
        let cv = Knndm::new(5, t.clone(), t).with_maxp(0.1);
        assert!(cv.fit().is_err());
    }
}
