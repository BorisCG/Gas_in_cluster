"""Density-weighted centre and velocity of a particle distribution.

The module provides the nearest-neighbour distance calculation and the
density-weighted centre/velocity estimator used by Lagrangian-radius and
profile calculations. It operates on coordinate arrays and optional AMUSE
quantities; it does not read or write snapshot files.

Inputs
------
Particle coordinates, velocity components and masses. With ``unit=None``
numeric arrays are used; with an AMUSE unit, coordinate and velocity inputs
must be AMUSE quantities.

Outputs
-------
The density centre coordinates and the mass- and density-weighted centre
velocity. In unit-aware mode the centre carries the requested coordinate unit
and the velocity is returned in ``km/s``.

Dependencies
------------
``scipy.spatial.cKDTree``, AMUSE units and ``numpy``.
"""

from scipy.spatial import cKDTree
from amuse.units import units
import numpy as np


def get_kth_nearest_distance(x_coords, y_coords, z_coords, k_neighbors=7):
    """Return the distance to the k-th nearest other particle.

    Parameters
    ----------
    x_coords, y_coords, z_coords : array_like
        Numeric particle coordinates in a common length unit.
    k_neighbors : int, optional
        Neighbour order to query (``k_neighbors=6`` means the sixth nearest
        particle other than the particle itself). Default is 7.

    Returns
    -------
    numpy.ndarray
        One-dimensional array with the distance to the k-th nearest neighbour
        for each particle, in the coordinate unit of the input arrays.

    Notes
    -----
    A ``cKDTree`` is built from the positions. The query requests
    ``k_neighbors + 1`` neighbours because the particle itself appears at
    distance zero; the returned column is the requested neighbour excluding
    self. The input arrays should contain numeric values, not AMUSE quantities.
    """
    # Create position array of shape [N, 3]
    positions = np.column_stack([x_coords, y_coords, z_coords])

    # Build KDTree for efficient nearest neighbor queries
    position_tree = cKDTree(positions)

    # Query k+1 neighbors (includes the particle itself at distance 0)
    distances, _ = position_tree.query(positions, k=k_neighbors + 1)

    # The first column (index 0) is self-distance (0)
    # The k-th column contains the distance to the k-th nearest neighbor
    kth_distances = distances[:, k_neighbors]

    return kth_distances


def compute_density_center_velocity(x_coords, y_coords, z_coords,
                                    vx_coords, vy_coords, vz_coords,
                                    particle_masses, k_neighbors=6, unit=None):
    """Compute the density-weighted centre and its velocity.

    The centre is the inverse distance-cubed weighted average of the particle
    positions. The velocity is weighted by both particle mass and the inverse
    distance-cubed density factor.

    Parameters
    ----------
    x_coords, y_coords, z_coords : array_like or amuse.units.quantity.Quantity
        Particle coordinates. With ``unit=None`` these must be numeric arrays;
        with a unit they must be AMUSE quantities compatible with that unit.
    vx_coords, vy_coords, vz_coords : array_like or amuse.units.quantity.Quantity
        Particle velocity components.
    particle_masses : array_like or amuse.units.quantity.Quantity
        Particle masses.
    k_neighbors : int, optional
        Neighbour order passed to :func:`get_kth_nearest_distance`. Default is
        6.
    unit : amuse.units.unit, optional
        Coordinate unit for unit-aware mode. If ``None``, inputs and outputs
        are treated as raw numeric arrays. Default is ``None``.

    Returns
    -------
    density_center : numpy.ndarray or amuse.units.quantity.Quantity
        Density-weighted centre coordinates ``[x, y, z]``. It carries ``unit``
        in unit-aware mode.
    center_velocity : numpy.ndarray or amuse.units.quantity.Quantity
        Mass- and density-weighted centre velocity ``[vx, vy, vz]``. In
        unit-aware mode it is returned in ``km/s``.

    Notes
    -----
    The centre is computed from the k-th-neighbour distances converted to
    ``unit``. In unit-aware mode, the velocity result is initialized in
    ``km/s`` and AMUSE converts the weighted mean into that unit.
    """
    if unit is None:
        # Raw array mode (no units)
        kth_distances = get_kth_nearest_distance(x_coords, y_coords, z_coords, k_neighbors=k_neighbors)
        density_center = np.array([0., 0., 0.])
        center_velocity = np.array([0., 0., 0.])
        inverse_cube_distance = 1.0 / (kth_distances ** 3)
    else:
        # Unit-aware mode: convert coordinates to the specified unit
        kth_distances = get_kth_nearest_distance(
            x_coords.value_in(unit),
            y_coords.value_in(unit),
            z_coords.value_in(unit),
            k_neighbors=k_neighbors
        )
        density_center = np.array([0., 0., 0.]) | unit
        center_velocity = np.array([0., 0., 0.]) | (units.km * units.s ** -1)
        inverse_cube_distance = 1.0 / (kth_distances ** 3) | (unit ** -3)

    # Compute density-weighted center
    density_center[0] = (x_coords * inverse_cube_distance).sum() / inverse_cube_distance.sum()
    density_center[1] = (y_coords * inverse_cube_distance).sum() / inverse_cube_distance.sum()
    density_center[2] = (z_coords * inverse_cube_distance).sum() / inverse_cube_distance.sum()

    # Compute mass and density-weighted velocity at the center
    mass_weighted_weights = particle_masses * inverse_cube_distance
    center_velocity[0] = (vx_coords * mass_weighted_weights).sum() / mass_weighted_weights.sum()
    center_velocity[1] = (vy_coords * mass_weighted_weights).sum() / mass_weighted_weights.sum()
    center_velocity[2] = (vz_coords * mass_weighted_weights).sum() / mass_weighted_weights.sum()

    return density_center, center_velocity