from scipy.spatial import cKDTree
from amuse.units import units
import numpy as np


def get_kth_nearest_distance(x_coords, y_coords, z_coords, k_neighbors=7):
    """
    Computes the distance to the k-th nearest neighbor for each particle.

    This optimized version uses a cKDTree for fast nearest neighbor queries.

    Parameters:
    ----------
    x_coords, y_coords, z_coords : array_like
        Arrays of particle coordinates.
    k_neighbors : int, optional
        The neighbor order to query (e.g., k=6 gives the 6th nearest neighbor).
        Default is 7.

    Returns:
    -------
    numpy.ndarray
        Array containing the distance to the k-th nearest neighbor for each particle.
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


def core_center_vel(x_coords, y_coords, z_coords,
                    vx_coords, vy_coords, vz_coords,
                    particle_masses, k_neighbors=6, unit=None):
    """
    Computes the density-weighted center and its velocity for a particle distribution.

    The center is calculated as the inverse distance-cubed weighted average
    of particle positions. The velocity is mass-weighted and density-weighted
    at the center.

    Parameters:
    ----------
    x_coords, y_coords, z_coords : array_like or Amuse quantity
        Particle coordinates. Can be raw arrays or quantities with units.
    vx_coords, vy_coords, vz_coords : array_like or Amuse quantity
        Particle velocities. Can be raw arrays or quantities with units.
    particle_masses : array_like or Amuse quantity
        Masses of particles.
    k_neighbors : int, optional
        Number of neighbors to use for distance calculation.
        Default is 6.
    unit : Amuse unit, optional
        The unit of the coordinates. If provided, inputs are assumed to be
        quantities with this unit. If None, inputs are treated as raw arrays.

    Returns:
    -------
    tuple
        A tuple containing:
        - density_center: The density-weighted center coordinates [x, y, z].
        - center_velocity: The mass and density-weighted velocity [vx, vy, vz].
        Returns quantities if unit is provided, otherwise raw numpy arrays.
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
        inverse_cube_distance = 1.0 / (kth_distances ** 3)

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