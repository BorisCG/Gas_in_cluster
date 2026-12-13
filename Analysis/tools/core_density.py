from scipy.spatial import distance_matrix
from scipy.spatial import cKDTree
from amuse.units import units
import numpy as np
from snapshot.snapshot_reader import SnapshotReader
from amuse.datamodel import Particles, Particle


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


def compute_density_center(x_coords, y_coords, z_coords, k_neighbors=6, unit=None):
    """
    Computes the density-weighted center of a particle distribution.

    The center is calculated as the inverse distance-cubed weighted average
    of particle positions, which emphasizes the densest region.

    Parameters:
    ----------
    x_coords, y_coords, z_coords : array_like or Amuse quantity
        Particle coordinates. Can be raw arrays or quantities with units.
    k_neighbors : int, optional
        Number of neighbors to use for distance calculation.
        Default is 6.
    unit : Amuse unit, optional
        The unit of the coordinates. If provided, inputs are assumed to be
        quantities with this unit. If None, inputs are treated as raw arrays.

    Returns:
    -------
    numpy.ndarray or Amuse quantity
        The density center coordinates [x, y, z]. Returns a quantity if unit
        is provided, otherwise a raw numpy array.
    """
    if unit is None:
        # Raw array mode (no units)
        kth_distances = get_kth_nearest_distance(x_coords, y_coords, z_coords, k_neighbors=k_neighbors)
        density_center = np.array([0., 0., 0.])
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
        inverse_cube_distance = 1.0 / (kth_distances ** 3) | (unit ** -3)

    # Weighted average using inverse cube distance weights
    density_center[0] = (x_coords * inverse_cube_distance).sum() / inverse_cube_distance.sum()
    density_center[1] = (y_coords * inverse_cube_distance).sum() / inverse_cube_distance.sum()
    density_center[2] = (z_coords * inverse_cube_distance).sum() / inverse_cube_distance.sum()

    return density_center


def compute_density_center_with_velocity(x_coords, y_coords, z_coords,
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


def store_density_centers(simulation_path, stars_prefix, gas_prefix, r_scale, total_mass,
                          output_particles=None, snapshot_indices=None, k_neighbors=6, use_bound_only=False):
    """
    Computes and stores density centers for multiple snapshots from a simulation.

    This function processes snapshots sequentially, calculates the density center
    and its velocity for each, and stores the results in a particle set for later use.

    Parameters:
    ----------
    simulation_path : str
        Path to the directory containing snapshot files.
    stars_prefix : str
        Prefix string that identifies star files (e.g., "stars_").
    gas_prefix : str
        Prefix string that identifies gas files (e.g., "gas_").
    r_scale : Amuse quantity
        Virial radius scale for unit conversion.
    total_mass : Amuse quantity
        Total mass of the system for unit conversion.
    output_particles : Particles, optional
        Existing particle set to append results to. If None, a new particle set
        is created. Default is None.
    snapshot_indices : array_like, optional
        List of snapshot indices to process. If None, all available snapshots
        are processed. Default is None.
    k_neighbors : int, optional
        Number of neighbors to use for density center calculation.
        Default is 6.
    use_bound_only : bool, optional
        If True, only bound stars (escaped=False) are used in the calculation.
        Default is False.

    Returns:
    -------
    Particles
        Particle set containing the computed density centers. Each particle
        stores: index, denscent_x/y/z, denscent_vx/vy/vz, and timestamp.
    """
    # Initialize SnapshotReader with updated class name
    snapshot_reader = SnapshotReader(
        path=simulation_path,
        stars_prefix=stars_prefix,
        gas_prefix=gas_prefix,
        r_scale=r_scale,
        total_mass=total_mass
    )
    num_snapshots = len(snapshot_reader.stars_filenames)

    # Create new particle set if none provided
    if output_particles is None:
        output_particles = Particles(0)

    # Use all snapshots if no specific indices provided
    if snapshot_indices is None:
        snapshot_indices = np.arange(len(snapshot_reader.stars_filenames))

    # Track existing indices to avoid reprocessing
    if 'index' in output_particles.stored_attributes() and len(output_particles) > 0:
        processed_indices = set(output_particles.index)
    else:
        processed_indices = set()

    # Process each snapshot
    for snapshot_index in snapshot_indices:

        # Handle negative indexing (count from end)
        if snapshot_index < 0:
            snapshot_index = num_snapshots + snapshot_index

        # Skip already processed snapshots
        if snapshot_index in processed_indices:
            continue

        # Load star particles for this snapshot
        stars = snapshot_reader.get_stars_snapshot(snapshot_index)

        # Filter to bound stars if requested
        if use_bound_only:
            stars = stars[stars.escaped == False]

        # Compute density center and center velocity
        density_center, center_velocity = compute_density_center_with_velocity(
            x_coords=stars.x, y_coords=stars.y, z_coords=stars.z,
            vx_coords=stars.vx, vy_coords=stars.vy, vz_coords=stars.vz,
            particle_masses=stars.mass,
            k_neighbors=k_neighbors,
            unit=units.pc
        )

        # Create particle entry for this snapshot
        new_particle = Particle(key=snapshot_index)
        new_particle.index = snapshot_index
        new_particle.denscent_x, new_particle.denscent_y, new_particle.denscent_z = density_center
        new_particle.denscent_vx, new_particle.denscent_vy, new_particle.denscent_vz = center_velocity
        new_particle.timestamp = stars.get_timestamp()
        output_particles.add_particle(new_particle)

        processed_indices.add(snapshot_index)

    return output_particles