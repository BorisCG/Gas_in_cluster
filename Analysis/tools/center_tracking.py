"""Track cluster centres over a list of snapshots."""

import numpy as np
from amuse.units import units
from scipy.interpolate import UnivariateSpline

from tools.density_center import compute_density_center_velocity
from tools.snapshot_processing import _normalize_snapshot_indices

import multiprocessing as mp


def _raw_center(stars, method, length_unit, k_neighbors=6):
    if method == 'com':
        center = stars.center_of_mass()
    elif method == 'bound_com':
        bound = stars[stars.escaped == False]
        if len(bound) == 0:
            raise ValueError('No bound stars available for bound_com')
        center = bound.center_of_mass()
    elif method == 'density_center':
        center, _ = compute_density_center_velocity(
            stars.x, stars.y, stars.z,
            stars.vx, stars.vy, stars.vz,
            stars.mass,
            k_neighbors=k_neighbors,
            unit=length_unit,
        )
    else:
        raise ValueError(
            "method must be 'com', 'bound_com' or 'density_center'"
        )

    return np.asarray(center.value_in(length_unit), dtype=float)


def _smooth_centers(times, centers, smoothing_factor=None):
    """Smooth each centre coordinate with a cubic smoothing spline."""
    
    if len(times) < 2:
        return centers

    degree = min(3, len(times) - 1)
    smoothed = np.empty_like(centers)

    for axis in range(3):
        spline = UnivariateSpline(
            times,
            centers[:, axis],
            k=degree,
            s=smoothing_factor,
        )
        smoothed[:, axis] = spline(times)
    return smoothed


def _compute_center_and_time(args):
    """Compute raw center and timestamp for one snapshot in a worker."""
    snapshot_reader, snapshot_index, method, k_neighbors, length_unit = args

    stars = snapshot_reader.get_stars_snapshot(snapshot_index)
    timestamp = stars.get_timestamp().value_in(units.yr)
    center = _raw_center(
        stars,
        method=method,
        length_unit=length_unit,
        k_neighbors=k_neighbors,
    )

    return int(snapshot_index), timestamp, center


def compute_snapshot_centers(
    snapshot_reader,
    snapshot_indices,
    method='density_center',
    k_neighbors=6,
    length_unit=units.pc,
    smooth=False,
    smoothing_factor=None,
    use_parallel=False,
    n_workers=1,
    chunk_size=10,
):
    """Compute 3D centres for a sequence of snapshots.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader for the simulation.
    snapshot_indices : array_like or None
        Snapshot indices to process. Negative indices are normalized;
        duplicates are removed and indices are sorted.
    method : {'density_center', 'com', 'bound_com'}, optional
        Centre definition. Default is ``'density_center'``.
    k_neighbors : int, optional
        Neighbour order for the density-centre calculation. Default is 6.
    length_unit : amuse.units.unit or Quantity, optional
        Unit in which each returned centre coordinate is expressed.
        Default is ``units.pc``.
    smooth : bool, optional
        If ``True``, smooth each coordinate with a cubic spline. Default is
        ``False``.
    smoothing_factor : float or None, optional
        Smoothing parameter ``s`` passed to
        ``scipy.interpolate.UnivariateSpline``. Default is ``None``.
    use_parallel : bool, optional
        If ``True``, calculate raw centres in parallel. Default is ``False``.
    n_workers : int, optional
        Number of worker processes. Used only when ``use_parallel=True``.
        Default is 1.
    chunk_size : int, optional
        Number of snapshots per parallel chunk. Default is 10.

    Returns
    -------
    list of tuple of float
        Three-dimensional centres ``(x, y, z)`` in ``length_unit``, ordered
        by ascending normalized snapshot index.
    """
    length_unit = getattr(length_unit, 'unit', length_unit)
    indices = _normalize_snapshot_indices(snapshot_reader, snapshot_indices)

    if len(indices) == 0:
        return []

    if use_parallel:
        n_workers = max(1, min(int(n_workers), mp.cpu_count() - 1))
        chunk_size = max(1, int(chunk_size))
        chunks = [
            indices[i:i + chunk_size]
            for i in range(0, len(indices), chunk_size)
        ]

        results = []
        with mp.Pool(processes=n_workers) as pool:
            for chunk in chunks:
                args_list = [
                    (snapshot_reader, int(snapshot_index),
                     method, k_neighbors, length_unit)
                    for snapshot_index in chunk
                ]
                results.extend(pool.map(_compute_center_and_time, args_list))

    else:
        results = [
            _compute_center_and_time((
                snapshot_reader,
                int(snapshot_index),
                method,
                k_neighbors,
                length_unit,
            ))
            for snapshot_index in indices
        ]

    times = np.asarray([result[1] for result in results], dtype=float)
    centers = np.asarray(
        [result[2] for result in results], dtype=float
    ).reshape(-1, 3)

    if smooth:
        centers = _smooth_centers(
            times,
            centers,
            smoothing_factor=smoothing_factor,
        )

    return [tuple(center) for center in centers]