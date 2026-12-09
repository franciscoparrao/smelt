//! Regression tests for `SpatialBufferCV` (2026-12-09 audit against MLPY, its
//! Python predecessor, whose buffer removed TEST points and measured
//! lon/lat in degrees).
//!
//! The correct buffer (blockCV; mlr3spatiotempcv `spcv_buffer`; Le Rest et al.
//! 2014; Roberts et al. 2017) leaves every test set intact and removes from the
//! training set exactly the points closer than `d` to some test point.

use smelt_ml::resample::{Resample, SpatialBufferCV};

/// Training set the buffer must produce: everything outside `test` that is at
/// least `d` away from every test point.
fn expected_train(
    coords: &[(f64, f64)],
    test: &[usize],
    d: f64,
    dist: fn((f64, f64), (f64, f64)) -> f64,
) -> Vec<usize> {
    (0..coords.len())
        .filter(|j| !test.contains(j))
        .filter(|&j| test.iter().all(|&t| dist(coords[j], coords[t]) >= d))
        .collect()
}

fn euclid(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

fn haversine(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (l1, p1, l2, p2) = (a.0.to_radians(), a.1.to_radians(), b.0.to_radians(), b.1.to_radians());
    let h = ((p2 - p1) / 2.0).sin().powi(2) + p1.cos() * p2.cos() * ((l2 - l1) / 2.0).sin().powi(2);
    2.0 * 6_371_008.8 * h.sqrt().asin()
}

fn sorted(mut v: Vec<usize>) -> Vec<usize> {
    v.sort_unstable();
    v
}

/// Two clusters 10 units apart and one isolated point between them.
fn two_clusters_and_isolated() -> Vec<(f64, f64)> {
    vec![
        (0.0, 0.0),
        (0.5, 0.0),
        (1.0, 0.0),
        (9.0, 0.0),
        (9.5, 0.0),
        (10.0, 0.0),
        (5.0, 0.0),
    ]
}

#[test]
fn buffer_never_removes_test_points_leave_one_out() {
    let coords = two_clusters_and_isolated();
    let n = coords.len();
    for d in [0.6, 4.6] {
        let splits = SpatialBufferCV::new(n, coords.clone(), d).splits(n).unwrap();
        assert_eq!(splits.len(), n);
        for (train, test) in &splits {
            assert_eq!(test.len(), 1, "LOO test set must keep its point");
            assert_eq!(sorted(train.clone()), expected_train(&coords, test, d, euclid));
        }
    }
}

#[test]
fn isolated_test_point_drops_exactly_the_neighbours_within_d() {
    let coords = two_clusters_and_isolated();
    let n = coords.len();
    let splits = SpatialBufferCV::new(n, coords, 4.6).splits(n).unwrap();
    let (train, _) = splits.iter().find(|(_, te)| te == &vec![6]).unwrap();
    // 0.5, 1.0, 9.0 and 9.5 are within 4.6 of x = 5; 0.0 and 10.0 are exactly 5 away.
    assert_eq!(sorted(train.clone()), vec![0, 5]);
}

#[test]
fn buffer_never_removes_test_points_k_fold() {
    let coords = two_clusters_and_isolated();
    let n = coords.len();
    // With 3 folds a 4.6 buffer can empty a training set (covered by the
    // error test below), so use buffers that leave training points.
    for d in [0.6, 2.0] {
        let splits = SpatialBufferCV::new(3, coords.clone(), d).with_seed(7).splits(n).unwrap();
        let mut all_test: Vec<usize> = splits.iter().flat_map(|(_, te)| te.clone()).collect();
        all_test.sort_unstable();
        assert_eq!(all_test, (0..n).collect::<Vec<_>>(), "test sets must partition the data");
        for (train, test) in &splits {
            assert_eq!(sorted(train.clone()), expected_train(&coords, test, d, euclid));
        }
    }
}

#[test]
fn geographic_buffer_is_in_metres_near_70n() {
    // (lon, lat): east neighbour 0.1 deg (~3.8 km), north neighbour 0.05 deg
    // (~5.6 km), far point 3 deg (~114 km).
    let coords = vec![(0.0, 70.0), (0.1, 70.0), (0.0, 70.05), (3.0, 70.0)];
    let n = coords.len();
    assert!((haversine(coords[0], coords[1]) - 3_803.0).abs() < 5.0);
    assert!((haversine(coords[0], coords[2]) - 5_560.0).abs() < 5.0);

    let splits = SpatialBufferCV::new(n, coords.clone(), 5_000.0)
        .geographic()
        .splits(n)
        .unwrap();
    for (train, test) in &splits {
        assert_eq!(sorted(train.clone()), expected_train(&coords, test, 5_000.0, haversine));
    }
    // Point 0 as test: the 3.8 km neighbour goes, the 5.6 km one stays.
    let (train0, _) = splits.iter().find(|(_, te)| te == &vec![0]).unwrap();
    assert_eq!(sorted(train0.clone()), vec![2, 3]);
}

#[test]
fn metres_on_lonlat_without_geographic_fails_explicitly() {
    // The MLPY failure mode: d meant as metres, coordinates in degrees. The
    // buffer then covers the whole study area; it must error, not return
    // empty training sets.
    let coords = vec![(0.0, 70.0), (0.1, 70.0), (0.0, 70.05), (3.0, 70.0)];
    let err = SpatialBufferCV::new(4, coords, 1_000.0).splits(4).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("removes every training sample"), "{msg}");
    assert!(msg.contains("geographic"), "error should point to .geographic(): {msg}");
}

#[test]
fn geographic_rejects_coordinates_out_of_range() {
    let coords = vec![(500_000.0, 7_700_000.0), (500_100.0, 7_700_000.0), (501_000.0, 7_701_000.0)];
    assert!(SpatialBufferCV::new(3, coords, 100.0).geographic().splits(3).is_err());
}

#[test]
fn invalid_buffer_distance_is_rejected() {
    let coords = two_clusters_and_isolated();
    for d in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(
            SpatialBufferCV::new(3, coords.clone(), d).splits(coords.len()).is_err(),
            "buffer_distance {d} must be rejected"
        );
    }
    // Zero is a valid "no buffer".
    let splits = SpatialBufferCV::new(3, coords.clone(), 0.0).splits(coords.len()).unwrap();
    for (train, test) in &splits {
        assert_eq!(train.len() + test.len(), coords.len());
    }
}

#[test]
fn buffer_larger_than_the_area_errors_instead_of_empty_train() {
    let coords = two_clusters_and_isolated();
    assert!(SpatialBufferCV::new(3, coords.clone(), 100.0).splits(coords.len()).is_err());
}
