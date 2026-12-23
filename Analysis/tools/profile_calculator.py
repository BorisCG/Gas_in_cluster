import numpy as np
from amuse.units import units

from snapshot.snapshot_reader import SnapshotReader
from Analysis.tools.density_center import compute_density_center


def radial_profile(particles, quantity, n_particles=10, use_center_of_mass=False):
    """
    Generate radial profiles from particle data with equal number of particles per bin.

    Parameters:
    -----------
    particles : ParticleSet
        The set of particles to analyze.
    quantity : Quantity array
        The quantity to profile (e.g., density, velocity).
    n_particles : int, optional
        Number of particles per radial bin. Default is 10.
    use_center_of_mass : bool, optional
        If True, use center of mass; if False, use density center. Default is False.

    Returns:
    --------
    tuple of Quantity arrays
        (radial_positions, profile_values) with proper units.

    Raises:
    -------
    ValueError
        If particles and quantity arrays have different lengths.
    """
    if len(particles) != len(quantity):
        raise ValueError("Particles and quantity arrays must have same length")

    # Calculate center
    if use_center_of_mass:
        center = particles.center_of_mass()
    else:
        center = compute_density_center(
            particles.x, particles.y, particles.z, k_neighbors=7, unit=units.pc
        )

    # Calculate radii from center
    radius = (particles.position - center).lengths()

    # Sort particles by radius
    sort_indices = radius.argsort()
    radius_sorted = radius[sort_indices]
    quantity_sorted = quantity[sort_indices]

    # Calculate number of bins
    num_particles = len(particles)
    num_bins = num_particles // n_particles + (1 if num_particles % n_particles else 0)

    # Pre-allocate arrays
    profile_values = np.zeros(num_bins) | quantity_sorted.unit
    radial_positions = np.zeros(num_bins) | radius_sorted.unit

    # Compute binned averages
    for bin_idx, start_idx in enumerate(range(0, num_particles, n_particles)):
        end_idx = min(start_idx + n_particles, num_particles)
        radial_positions[bin_idx] = radius_sorted[start_idx:end_idx].mean()
        profile_values[bin_idx] = quantity_sorted[start_idx:end_idx].mean()

    return radial_positions, profile_values


def radial_density_profile(particles, quantity, n_particles=10, use_center_of_mass=False):
    """
    Generate radial density profiles (quantity per unit volume) with equal number of particles per bin.

    Parameters:
    -----------
    particles : ParticleSet
        The set of particles to analyze.
    quantity : Quantity array
        The quantity to profile (e.g., mass, energy).
    n_particles : int, optional
        Number of particles per radial bin. Default is 10.
    use_center_of_mass : bool, optional
        If True, use center of mass; if False, use density center. Default is False.

    Returns:
    --------
    tuple of Quantity arrays
        (radial_positions, density_profile_values) with proper units.
        Density units are quantity units per volume (e.g., mass/volume).

    Raises:
    -------
    ValueError
        If particles and quantity arrays have different lengths.
    """
    if len(particles) != len(quantity):
        raise ValueError("Particles and quantity arrays must have same length")

    # Calculate center
    if use_center_of_mass:
        center = particles.center_of_mass()
    else:
        center = compute_density_center(
            particles.x, particles.y, particles.z, k_neighbors=7, unit=units.pc
        )

    # Calculate radii from center
    radius = (particles.position - center).lengths()

    # Sort particles by radius
    sort_indices = radius.argsort()
    radius_sorted = radius[sort_indices]
    quantity_sorted = quantity[sort_indices]

    # Calculate number of bins
    num_particles = len(particles)
    num_bins = num_particles // n_particles + (1 if num_particles % n_particles else 0)

    # Pre-allocate arrays
    density_profile = np.zeros(num_bins) | (quantity_sorted.unit / radius_sorted.unit ** 3)
    radial_positions = np.zeros(num_bins) | radius_sorted.unit

    # Compute binned density
    for bin_idx, start_idx in enumerate(range(0, num_particles, n_particles)):
        end_idx = min(start_idx + n_particles, num_particles)
        bin_size = end_idx - start_idx

        # Verify bin has enough particles
        if bin_size <= max(3, n_particles // 2):
            return radial_positions[:bin_idx], density_profile[:bin_idx]

        # Calculate shell volume
        inner_radius = radius_sorted[start_idx - 1] if start_idx > 0 else 0 | radius_sorted.unit
        outer_radius = radius_sorted[end_idx - 1]
        shell_volume = (4.0 / 3.0) * np.pi * (outer_radius ** 3 - inner_radius ** 3)

        radial_positions[bin_idx] = radius_sorted[start_idx:end_idx].mean()
        density_profile[bin_idx] = quantity_sorted[start_idx:end_idx].sum() / shell_volume

    return radial_positions, density_profile


def radial_mass_profile(particles, quantity, mass_fraction=0.01, use_center_of_mass=False):
    """
    Generate radial profiles with equal mass fractions per bin.

    Parameters:
    -----------
    particles : ParticleSet
        The set of particles to analyze (must have mass attribute).
    quantity : Quantity array
        The quantity to profile (e.g., density, velocity).
    mass_fraction : float, optional
        Fraction of total mass per bin. Default is 0.01 (1% bins).
    use_center_of_mass : bool, optional
        If True, use center of mass; if False, use density center. Default is False.

    Returns:
    --------
    tuple of Quantity arrays
        (radial_positions, profile_values) with proper units.

    Raises:
    -------
    ValueError
        If particles and quantity arrays have different lengths, or if mass_fraction
        is too small relative to the most massive particle.
    """
    if len(particles) != len(quantity):
        raise ValueError("Particles and quantity arrays must have same length")

    # Check that mass_fraction is not too small
    max_particle_mass_fraction = (particles.mass.max() / particles.total_mass()).value
    if max_particle_mass_fraction >= mass_fraction:
        raise ValueError(
            f"Mass fraction ({mass_fraction}) should be larger than the most massive "
            f"particle fraction ({max_particle_mass_fraction:.3f})"
        )

    # Calculate center
    if use_center_of_mass:
        center = particles.center_of_mass()
    else:
        center = compute_density_center(
            particles.x, particles.y, particles.z, k_neighbors=7, unit=units.pc
        )

    # Calculate radii and sort
    radius = (particles.position - center).lengths()
    sort_indices = radius.argsort()
    radius_sorted = radius[sort_indices]
    quantity_sorted = quantity[sort_indices]
    mass_sorted = particles.mass[sort_indices]

    # Calculate cumulative mass and bin edges
    cumulative_mass = mass_sorted.cumsum()
    total_mass = cumulative_mass[-1]

    num_bins = int(1.0 / mass_fraction)
    mass_edges = np.linspace(0, total_mass.value_in(units.MSun), num_bins + 1) | units.MSun

    # Pre-allocate arrays
    profile_values = np.zeros(num_bins) | quantity_sorted.unit
    radial_positions = np.zeros(num_bins) | radius_sorted.unit
    valid_bins = 0

    for bin_idx in range(num_bins):
        # Find particles in this mass bin
        mask = (cumulative_mass >= mass_edges[bin_idx]) & (cumulative_mass < mass_edges[bin_idx + 1])
        if bin_idx == num_bins - 1:  # Include edge case for last bin
            mask = (cumulative_mass >= mass_edges[bin_idx])

        if np.any(mask):
            radial_positions[valid_bins] = radius_sorted[mask].mean()
            profile_values[valid_bins] = quantity_sorted[mask].mean()
            valid_bins += 1

    return radial_positions[:valid_bins], profile_values[:valid_bins]


def radial_mass_density_profile(particles, quantity, mass_fraction=0.01, use_center_of_mass=False):
    """
    Generate radial density profiles (quantity per unit volume) using equal-mass bins.

    Parameters:
    -----------
    particles : ParticleSet
        The set of particles to analyze (must have mass attribute).
    quantity : Quantity array
        The quantity to profile (e.g., mass, energy).
    mass_fraction : float, optional
        Fraction of total mass per bin. Default is 0.01 (1% bins).
    use_center_of_mass : bool, optional
        If True, use center of mass; if False, use density center. Default is False.

    Returns:
    --------
    tuple of Quantity arrays
        (radial_positions, density_profile_values) with proper units.
        Density units are quantity units per volume (e.g., mass/volume).

    Raises:
    -------
    ValueError
        If particles and quantity arrays have different lengths, or if mass_fraction
        is too small relative to the most massive particle.
    """
    if len(particles) != len(quantity):
        raise ValueError("Particles and quantity arrays must have same length")

    # Check that mass_fraction is not too small
    max_particle_mass_fraction = (particles.mass.max() / particles.total_mass()).value
    if max_particle_mass_fraction >= mass_fraction:
        raise ValueError(
            f"Mass fraction ({mass_fraction}) should be larger than the most massive "
            f"particle fraction ({max_particle_mass_fraction:.3f})"
        )

    # Calculate center
    if use_center_of_mass:
        center = particles.center_of_mass()
    else:
        center = compute_density_center(
            particles.x, particles.y, particles.z, k_neighbors=7, unit=units.pc
        )

    # Calculate radii and sort
    radius = (particles.position - center).lengths()
    sort_indices = radius.argsort()
    radius_sorted = radius[sort_indices]
    quantity_sorted = quantity[sort_indices]
    mass_sorted = particles.mass[sort_indices]

    # Calculate cumulative mass and bin edges
    cumulative_mass = mass_sorted.cumsum()
    total_mass = cumulative_mass[-1]

    num_bins = int(1.0 / mass_fraction)
    mass_edges = np.linspace(0, total_mass.value_in(total_mass.unit), num_bins + 1) | total_mass.unit

    # Pre-allocate arrays
    density_profile = np.zeros(num_bins) | (quantity_sorted.unit / radius_sorted.unit ** 3)
    radial_positions = np.zeros(num_bins) | radius_sorted.unit
    valid_bins = 0

    inner_radius = 0 | radius_sorted.unit

    for bin_idx in range(num_bins):
        # Find particles in this mass bin
        mask = (cumulative_mass >= mass_edges[bin_idx]) & (cumulative_mass < mass_edges[bin_idx + 1])
        if bin_idx == num_bins - 1:  # Include edge case for last bin
            mask = (cumulative_mass >= mass_edges[bin_idx])

        if np.any(mask):
            outer_radius = radius_sorted[mask][-1]
            shell_volume = (4.0 / 3.0) * np.pi * (outer_radius ** 3 - inner_radius ** 3)

            radial_positions[valid_bins] = radius_sorted[mask].mean()
            density_profile[valid_bins] = quantity_sorted[mask].sum() / shell_volume
            valid_bins += 1

            # Update inner radius for next iteration
            inner_radius = outer_radius

    return radial_positions[:valid_bins], density_profile[:valid_bins]
