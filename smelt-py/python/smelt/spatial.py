"""Spatial ML components: GeoXGBoost + spatial cross-validation strategies."""

from smelt._smelt import GeoXGBoost, SpatialBlockCV, SpatialBufferCV


def spatial_leave_one_out(coords, buffer_distance, seed=42, geographic=False):
    """Spatial Leave-One-Out with a buffer exclusion zone.

    Each fold tests a single sample; training samples within ``buffer_distance``
    of the test sample are excluded, reducing spatial autocorrelation leakage.

    Appropriate for small datasets (n < 100) where SpatialBlockCV removes
    too much training data per fold.

    Parameters
    ----------
    coords : array-like (n_samples, 2)
        (x, y) coordinates for each sample. Accepts numpy array, list of
        tuples, or list of [x, y] lists.
    buffer_distance : float
        Distance threshold: in the units of ``coords`` (Euclidean), or in
        metres when ``geographic=True``.
    seed : int, optional (default 42)
        Seed for internal shuffling.
    geographic : bool, optional (default False)
        Read ``coords`` as (lon, lat) in degrees and use great-circle
        distances, with ``buffer_distance`` in metres.

    Returns
    -------
    SpatialBufferCV
        A CV splitter with ``n_folds = n_samples``.
    """
    try:
        n = len(coords)
    except TypeError:
        n = coords.shape[0]
    return SpatialBufferCV(n, coords, buffer_distance, seed, geographic)


__all__ = ["GeoXGBoost", "SpatialBlockCV", "SpatialBufferCV", "spatial_leave_one_out"]
