//! Spatial cross-validation strategies for geospatial data.

use super::Resample;
use crate::{Result, SmeltError};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

/// Spatial block cross-validation.
///
/// Divides the spatial extent into a grid of cells and assigns cells to folds,
/// ensuring spatial separation between train and test sets. Prevents spatial
/// autocorrelation leakage.
///
/// Folds that end up with an empty train or test side (possible when
/// `n_folds` exceeds the number of populated grid cells) are dropped, so
/// `splits()` can return fewer than `n_folds` splits; it errors if no
/// usable fold remains.
///
/// # Examples
///
/// ```
/// use smelt_ml::resample::{Resample, SpatialBlockCV};
///
/// let coords = vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0),
///                   (2.0, 2.0), (3.0, 2.0), (2.0, 3.0), (3.0, 3.0)];
/// let cv = SpatialBlockCV::new(2, coords);
/// let splits = cv.splits(8).unwrap();
/// assert_eq!(splits.len(), 2);
/// ```
pub struct SpatialBlockCV {
    n_folds: usize,
    coords: Vec<(f64, f64)>,
    /// When set, grid cells have this fixed side length instead of being
    /// derived from `n_folds` — decouples block size from fold count (see
    /// `with_block_size`).
    block_size: Option<f64>,
}

impl SpatialBlockCV {
    /// Create a spatial block CV splitting `coords` into `n_folds` grid
    /// cells, with the grid resolution (`ceil(sqrt(n_folds))` per side)
    /// derived from `n_folds` itself.
    ///
    /// This couples block size to fold count: requesting many folds over a
    /// large extent implies small cells, and vice versa. To pick a physical
    /// block size (e.g. "2 km blocks") independently of how many folds it's
    /// split into, use [`Self::with_block_size`] instead.
    pub fn new(n_folds: usize, coords: Vec<(f64, f64)>) -> Self {
        Self {
            n_folds,
            coords,
            block_size: None,
        }
    }

    /// Create a spatial block CV with a fixed cell side length
    /// (`block_size`, in the same units as `coords`), independent of
    /// `n_folds`. Cells are grouped into `n_folds` folds by cell id modulo
    /// `n_folds` — matching the common "fixed block size, then distribute
    /// blocks across folds" workflow (e.g. blockCV-style spatial CV), where
    /// block size and fold count are separate, independently chosen
    /// parameters.
    pub fn with_block_size(n_folds: usize, coords: Vec<(f64, f64)>, block_size: f64) -> Self {
        Self {
            n_folds,
            coords,
            block_size: Some(block_size),
        }
    }
}

impl Resample for SpatialBlockCV {
    fn splits(&self, n_samples: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        if self.coords.len() != n_samples {
            return Err(SmeltError::DimensionMismatch {
                expected: n_samples,
                got: self.coords.len(),
            });
        }
        if self.n_folds < 1 {
            return Err(SmeltError::InvalidParameter(
                "SpatialBlockCV requires at least 1 fold".into(),
            ));
        }
        if let Some(bs) = self.block_size
            && bs <= 0.0
        {
            return Err(SmeltError::InvalidParameter(format!(
                "SpatialBlockCV block_size must be positive, got {bs}"
            )));
        }

        // Compute bounding box
        let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
        let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &(x, y) in &self.coords {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }

        // Grid dimensions: either a fixed cell size (block_size) or
        // ceil(sqrt(n_folds)) × ceil(sqrt(n_folds)) derived from n_folds.
        let (cell_w, cell_h, grid_cols) = match self.block_size {
            Some(bs) => {
                let cols = (((max_x - min_x + f64::EPSILON) / bs).ceil() as usize).max(1);
                (bs, bs, cols)
            }
            None => {
                let grid_size = (self.n_folds as f64).sqrt().ceil() as usize;
                let cw = (max_x - min_x + f64::EPSILON) / grid_size as f64;
                let ch = (max_y - min_y + f64::EPSILON) / grid_size as f64;
                (cw, ch, grid_size)
            }
        };

        // Assign each sample to a cell, then cell to fold
        let cell_assignments: Vec<usize> = self
            .coords
            .iter()
            .map(|&(x, y)| {
                let col = ((x - min_x) / cell_w).floor() as usize;
                let row = ((y - min_y) / cell_h).floor() as usize;
                let cell_id = row * grid_cols + col;
                cell_id % self.n_folds
            })
            .collect();

        // A fold whose cells received no samples would yield an empty test
        // set, and measures over it produce 0/0 = NaN that poisons
        // `mean_scores` for the whole run -- drop such folds instead of
        // emitting them. Realistic whenever n_folds exceeds the number of
        // populated grid cells (clustered points, coarse block_size).
        let splits: Vec<(Vec<usize>, Vec<usize>)> = (0..self.n_folds)
            .map(|fold| {
                let test: Vec<usize> = (0..n_samples)
                    .filter(|&i| cell_assignments[i] == fold)
                    .collect();
                let train: Vec<usize> = (0..n_samples)
                    .filter(|&i| cell_assignments[i] != fold)
                    .collect();
                (train, test)
            })
            .filter(|(train, test)| !train.is_empty() && !test.is_empty())
            .collect();
        if splits.is_empty() {
            return Err(SmeltError::InvalidParameter(format!(
                "SpatialBlockCV produced no usable folds ({} requested): every fold had an \
                 empty train or test side -- all samples fall in a single grid cell? Use more \
                 samples, a smaller block_size, or fewer folds",
                self.n_folds
            )));
        }
        Ok(splits)
    }
}

/// Spatial buffer cross-validation.
///
/// Performs k-fold splitting, then removes training samples within
/// `buffer_distance` of any test sample. This creates a spatial gap
/// between train and test sets, reducing autocorrelation leakage. The test
/// set of every fold is left intact: only training samples are excluded
/// (as in blockCV and mlr3spatiotempcv's `spcv_buffer`).
///
/// **Units.** By default coordinates are planar (projected) and distances are
/// Euclidean, in the units of `coords`. For longitude/latitude in degrees, call
/// [`Self::geographic`]: coordinates are then read as `(lon, lat)`, distances
/// are great-circle (haversine) distances, and `buffer_distance` is in metres.
/// Passing lon/lat without it would measure the buffer in degrees, which is
/// anisotropic away from the equator (at 70° N a degree of longitude is about
/// a third of a degree of latitude).
///
/// `splits` returns an error if `buffer_distance` is not a finite,
/// non-negative number, or if the buffer leaves any fold without training
/// samples.
///
/// # Examples
///
/// ```
/// use smelt_ml::resample::{Resample, SpatialBufferCV};
///
/// let coords = vec![(0.0, 0.0), (0.1, 0.0), (10.0, 10.0), (10.1, 10.0)];
/// let cv = SpatialBufferCV::new(2, coords, 1.0).with_seed(42);
/// let splits = cv.splits(4).unwrap();
///
/// // Longitude/latitude in degrees, buffer of 2 km (neighbours are ~3.7 km apart).
/// let lonlat = vec![(25.0, 70.0), (25.1, 70.0), (26.0, 70.5), (26.1, 70.5)];
/// let cv = SpatialBufferCV::new(2, lonlat, 2_000.0).geographic();
/// let splits = cv.splits(4).unwrap();
/// ```
pub struct SpatialBufferCV {
    n_folds: usize,
    coords: Vec<(f64, f64)>,
    buffer_distance: f64,
    seed: u64,
    geographic: bool,
}

impl SpatialBufferCV {
    /// Create a spatial buffer CV with `n_folds` folds and the given
    /// exclusion buffer distance around each test sample, in the units of
    /// `coords` (planar coordinates; see [`Self::geographic`] for lon/lat).
    pub fn new(n_folds: usize, coords: Vec<(f64, f64)>, buffer_distance: f64) -> Self {
        Self {
            n_folds,
            coords,
            buffer_distance,
            seed: 42,
            geographic: false,
        }
    }

    /// Set the RNG seed used for the initial k-fold assignment.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Read `coords` as `(longitude, latitude)` in degrees and measure
    /// distances along the great circle (haversine, mean Earth radius), with
    /// `buffer_distance` in metres.
    pub fn geographic(mut self) -> Self {
        self.geographic = true;
        self
    }

    fn distance(&self, a: (f64, f64), b: (f64, f64)) -> f64 {
        if self.geographic {
            haversine_m(a, b)
        } else {
            euclidean_dist(a, b)
        }
    }
}

fn euclidean_dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

/// Mean Earth radius (IUGG), metres.
const EARTH_RADIUS_M: f64 = 6_371_008.8;

/// Great-circle distance in metres between two `(lon, lat)` points in degrees.
fn haversine_m(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (lon1, lat1) = (a.0.to_radians(), a.1.to_radians());
    let (lon2, lat2) = (b.0.to_radians(), b.1.to_radians());
    let h = ((lat2 - lat1) / 2.0).sin().powi(2)
        + lat1.cos() * lat2.cos() * ((lon2 - lon1) / 2.0).sin().powi(2);
    2.0 * EARTH_RADIUS_M * h.sqrt().min(1.0).asin()
}

impl Resample for SpatialBufferCV {
    fn splits(&self, n_samples: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        if self.coords.len() != n_samples {
            return Err(SmeltError::DimensionMismatch {
                expected: n_samples,
                got: self.coords.len(),
            });
        }
        if self.n_folds < 1 || n_samples < self.n_folds {
            return Err(SmeltError::InvalidParameter(format!(
                "SpatialBufferCV requires n_folds in 1..=n_samples, got n_folds={}, n_samples={n_samples}",
                self.n_folds
            )));
        }
        if !self.buffer_distance.is_finite() || self.buffer_distance < 0.0 {
            return Err(SmeltError::InvalidParameter(format!(
                "SpatialBufferCV buffer_distance must be finite and non-negative, got {}",
                self.buffer_distance
            )));
        }
        if self.geographic {
            if let Some(&(lon, lat)) = self
                .coords
                .iter()
                .find(|&&(lon, lat)| !(-180.0..=180.0).contains(&lon) || !(-90.0..=90.0).contains(&lat))
            {
                return Err(SmeltError::InvalidParameter(format!(
                    "SpatialBufferCV::geographic expects (lon, lat) in degrees, got ({lon}, {lat}); \
                     drop .geographic() for projected coordinates"
                )));
            }
        }

        // Standard k-fold shuffle
        let mut indices: Vec<usize> = (0..n_samples).collect();
        let mut rng = StdRng::seed_from_u64(self.seed);
        indices.shuffle(&mut rng);

        let fold_size = n_samples / self.n_folds;

        let splits: Vec<(Vec<usize>, Vec<usize>)> = (0..self.n_folds)
            .map(|fold| {
                let test_start = fold * fold_size;
                let test_end = if fold == self.n_folds - 1 {
                    n_samples
                } else {
                    test_start + fold_size
                };
                let test: Vec<usize> = indices[test_start..test_end].to_vec();

                // Remove train samples within buffer_distance of any test
                // sample. The test set itself is never reduced.
                let train: Vec<usize> = indices[..test_start]
                    .iter()
                    .chain(indices[test_end..].iter())
                    .copied()
                    .filter(|&train_idx| {
                        !test.iter().any(|&test_idx| {
                            self.distance(self.coords[train_idx], self.coords[test_idx])
                                < self.buffer_distance
                        })
                    })
                    .collect();

                (train, test)
            })
            .collect();

        // A buffer that swallows a whole training set would make every
        // downstream fit fail or, worse, be skipped silently. The usual cause
        // is a buffer given in metres on lon/lat coordinates.
        if let Some(fold) = splits.iter().position(|(train, _)| train.is_empty()) {
            let hint = if self.geographic {
                ""
            } else {
                "; if the coordinates are longitude/latitude in degrees, use \
                 .geographic() and give buffer_distance in metres"
            };
            return Err(SmeltError::InvalidParameter(format!(
                "SpatialBufferCV: buffer_distance {} removes every training sample in fold {fold}{hint}",
                self.buffer_distance
            )));
        }
        Ok(splits)
    }
}
