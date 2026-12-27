"""Radial density estimators for loaded particle sets.

The module provides two shell-density estimators:

- equal-number particle bins for a quantity per unit volume;
- equal-mass-fraction bins for a quantity per unit volume.

Inputs
------
An AMUSE ``ParticleSet`` with ``position`` and ``mass`` attributes, a
per-particle AMUSE quantity array to sum in each shell, and the binning
parameters. The centre is either the particle-set centre of mass or the
density-weighted centre.

Outputs
-------
Two AMUSE quantity arrays: radial positions (shell mean radius) and the
density profile (quantity sum divided by spherical shell volume). Radial
positions carry the particle length unit; densities carry the quantity unit
divided by length cubed.

Dependencies
------------
``numpy``, AMUSE units, and ``tools.density_center``.

Known limitations
-----------------
``radial_density_profile`` currently requires ``n_particles >= 3``; a trailing
partial bin is still included and may contain fewer than three particles.
Zero-thickness shells (``outer_radius <= inner_radius``) are protected in both
functions by keeping the bin and marking its radial position and density with
``NaN`` instead of dividing by zero. See ``docs/analysis/radial_profiles.md``
for details.
"""

import numpy as np
from amuse.units import units

from tools.density_center import compute_density_center_velocity

def radial_density_profile(particles, quantity, n_particles=10, use_center_of_mass=False):
    """Compute a shell-volume density in equal-number radial bins.

    Parameters
    ----------
    particles : amuse.datamodel.particles.ParticleSet
        Particle set to analyze.
    quantity : amuse.units.quantity.Quantity
        Per-particle quantity to sum in each shell (for example mass or
        energy). Must have the same length as ``particles``.
    n_particles : int, optional
        Number of particles per radial bin. Default is 10.
    use_center_of_mass : bool, optional
        If ``True``, use the centre of mass; if ``False``, use the
        density-weighted centre. Default is ``False``.

    Returns
    -------
    radial_positions : amuse.units.quantity.Quantity
        Mean particle radius in each bin.
    density_profile : amuse.units.quantity.Quantity
        Sum of ``quantity`` in each shell divided by the spherical shell
        volume, with units of ``quantity / length**3``.

    Raises
    ------
    ValueError
        If ``n_particles < 3`` or if ``particles`` and ``quantity`` have
        different lengths.

    Notes
    -----
    For each bin, the inner boundary is the previous particle radius (zero
    for the first bin) and the outer boundary is the largest radius in the
    bin, so the shell volume is
    ``4*pi/3 * (r_outer**3 - r_inner**3)``. The last bin may be shorter than
    ``n_particles``. If several particles share a radius at a bin boundary,
    ``outer_radius <= inner_radius`` and the corresponding output entries are
    marked with ``NaN`` instead of dividing by zero.
    """

    if n_particles < 3:
        raise ValueError(f'n_particles must be at least {3}')

    if len(particles) != len(quantity):
        raise ValueError("Particles and quantity arrays must have same length")

    # Calculate center
    if use_center_of_mass:
        center = particles.center_of_mass()
    else:
        center, _ = compute_density_center_velocity(particles.x, particles.y, particles.z,
                                                    particles.vx, particles.vy, particles.vz,
                                                    particles.mass, k_neighbors=7, unit=units.pc)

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

        # Calculate shell volume
        inner_radius = radius_sorted[start_idx - 1] if start_idx > 0 else 0 | radius_sorted.unit
        outer_radius = radius_sorted[end_idx - 1]
        if outer_radius <= inner_radius:
            radial_positions[bin_idx] = np.nan | radius_sorted.unit
            density_profile[bin_idx] = np.nan | density_profile.unit
            continue

        shell_volume = (4.0 / 3.0) * np.pi * (outer_radius ** 3 - inner_radius ** 3)

        radial_positions[bin_idx] = radius_sorted[start_idx:end_idx].mean()
        density_profile[bin_idx] = quantity_sorted[start_idx:end_idx].sum() / shell_volume

    return radial_positions, density_profile

def radial_mass_density_profile(particles, quantity, mass_fraction=0.01, use_center_of_mass=False):
    """Compute shell-volume density in equal-mass-fraction bins.

    Parameters
    ----------
    particles : amuse.datamodel.particles.ParticleSet
        Particle set to analyze; must provide ``mass`` and ``position``.
    quantity : amuse.units.quantity.Quantity
        Per-particle quantity to sum in each shell. Must have the same length
        as ``particles``.
    mass_fraction : float, optional
        Target fraction of total mass per bin. Default is 0.01 (1% bins).
    use_center_of_mass : bool, optional
        If ``True``, use the centre of mass; if ``False``, use the
        density-weighted centre. Default is ``False``.

    Returns
    -------
    radial_positions : amuse.units.quantity.Quantity
        Mean particle radius in each non-empty mass bin.
    density_profile : amuse.units.quantity.Quantity
        Sum of ``quantity`` in each shell divided by its spherical shell
        volume, with units of ``quantity / length**3``.

    Raises
    ------
    ValueError
        If ``particles`` and ``quantity`` have different lengths, or if
        ``mass_fraction`` is not larger than the most massive particle's mass
        fraction.

    Notes
    -----
    Bin edges are linearly spaced in cumulative mass with
    ``num_bins = round(1 / mass_fraction)``. Particles are assigned by the
    midpoint of their cumulative mass interval and the bin indices are clipped
    to the valid range, so equal-mass particles are distributed evenly across
    bins. Empty bins are omitted and the shell inner radius advances only for
    non-empty bins, using the previous outer radius. The quantity is summed
    without mass weighting beyond the binning itself. Bins with zero shell
    thickness (``outer_radius <= inner_radius``) are retained and marked with
    ``NaN`` in both output arrays; their inner radius does not change.
    """
    if len(particles) != len(quantity):
        raise ValueError("Particles and quantity arrays must have same length")

    # Check that mass_fraction is not too small
    max_particle_mass_fraction = (particles.mass.max() / particles.total_mass())
    if max_particle_mass_fraction >= mass_fraction:
        raise ValueError(
            f"Mass fraction ({mass_fraction}) should be larger than the most massive "
            f"particle fraction ({max_particle_mass_fraction:.3f})"
        )
    
    # Calculate center
    if use_center_of_mass:
        center = particles.center_of_mass()
    else:
        center, _ = compute_density_center_velocity(particles.x, particles.y, particles.z,
                                                    particles.vx, particles.vy, particles.vz,
                                                    particles.mass, k_neighbors=7, unit=units.pc)

    # Calculate radii and sort
    radius = (particles.position - center).lengths()
    sort_indices = radius.argsort()
    radius_sorted = radius[sort_indices]
    quantity_sorted = quantity[sort_indices]
    mass_sorted = particles.mass[sort_indices]

    # Calculate cumulative mass and bin edges
    cumulative_mass = mass_sorted.cumsum()
    total_mass = cumulative_mass[-1]

    num_bins = max(1, int(round(1.0 / mass_fraction)))
    mass_edges = np.linspace(0, total_mass.value_in(total_mass.unit), num_bins + 1) | total_mass.unit

    # Pre-allocate arrays
    density_profile = np.zeros(num_bins) | (quantity_sorted.unit / radius_sorted.unit ** 3)
    radial_positions = np.zeros(num_bins) | radius_sorted.unit
    valid_bins = 0

    inner_radius = 0 | radius_sorted.unit

    cumulative_midpoint = cumulative_mass - 0.5 * mass_sorted
    cumulative_values = cumulative_midpoint.value_in(total_mass.unit)
    mass_edge_values = mass_edges.value_in(total_mass.unit)
    
    bin_indices = np.searchsorted(mass_edge_values, cumulative_values, side='right') - 1
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)

    for bin_idx in range(num_bins):
        
        # Find particles in this mass bin
        mask = bin_indices == bin_idx
        if not np.any(mask):
            continue

        if np.any(mask):
            outer_radius = radius_sorted[mask][-1]
            if outer_radius <= inner_radius:
                radial_positions[valid_bins] = np.nan | radial_positions.unit
                density_profile[valid_bins] = np.nan | density_profile.unit
                valid_bins += 1
                inner_radius = outer_radius
                continue
            shell_volume = (4.0 / 3.0) * np.pi * (outer_radius ** 3 - inner_radius ** 3)

            radial_positions[valid_bins] = radius_sorted[mask].mean()
            density_profile[valid_bins] = quantity_sorted[mask].sum() / shell_volume
            valid_bins += 1

            # Update inner radius for next iteration
            inner_radius = outer_radius

    return radial_positions[:valid_bins], density_profile[:valid_bins]