"""Utilities for quantities derived from already-loaded star particles.

These helpers operate on an AMUSE ``ParticleSet`` that has already been read
from a snapshot. They do not open files, so several quantities can be
computed from the same in-memory snapshot without repeating disk I/O.

Expected particle attributes
----------------------------
``vx``, ``vy``, ``vz``
    Velocity components, used by :func:`velocity_dispersion`.
``mass``, ``escaped``
    Particle mass and escape flag, used by :func:`get_black_hole_mass` and
    :func:`get_escaped_mass`.

All outputs are AMUSE quantities in the units carried by the input particle
set; this module does not perform unit conversion.
"""


def velocity_dispersion(star_particles):
    """Compute the three-dimensional velocity dispersion.

    Parameters
    ----------
    star_particles : amuse.datamodel.particles.ParticleSet
        Star particles with ``vx``, ``vy`` and ``vz`` attributes.

    Returns
    -------
    amuse.units.quantity.Quantity
        Velocity dispersion, computed from the particle velocities relative to
        their component-wise means. It carries the velocity units of the input
        components.

    Notes
    -----
    The mean is subtracted independently for each Cartesian component before
    averaging the squared magnitude.
    """
    vx = star_particles.vx
    vy = star_particles.vy
    vz = star_particles.vz

    mean_vx = vx.mean()
    mean_vy = vy.mean()
    mean_vz = vz.mean()

    v2_centered = (vx - mean_vx) ** 2 + (vy - mean_vy) ** 2 + (vz - mean_vz) ** 2
    return v2_centered.mean().sqrt()


def get_black_hole_mass(star_particles):
    """Return the mass of the most massive bound particle.

    The most massive particle with ``escaped == False`` is treated as the
    black hole candidate.

    Parameters
    ----------
    star_particles : amuse.datamodel.particles.ParticleSet
        Star particles with ``mass`` and ``escaped`` attributes.

    Returns
    -------
    amuse.units.quantity.Quantity
        Maximum mass among the bound particles, in the mass units of the
        particle set.

    Notes
    -----
    The selection requires at least one bound particle because it calls
    ``max()`` on the bound subset.
    """
    bound_stars = star_particles[star_particles.escaped == False]
    return bound_stars.mass.max()

def get_NSC_mass(star_particles):
    """Return the mass of the bound stars excluding the massive object.

    Parameters
    ----------
    star_particles : amuse.datamodel.particles.ParticleSet
        Star particles with ``mass`` and ``escaped`` attributes.

    Returns
    -------
    amuse.units.quantity.Quantity
        Total mass of particles with ``escaped == False`` minus the maximum
        mass among them, in the mass units of the particle set. This is the
        nuclear star cluster mass estimate.
    """
    bound_stars = star_particles[star_particles.escaped == False]
    return bound_stars.total_mass() - bound_stars.mass.max()


def get_escaped_mass(star_particles):
    """Return the total mass of escaped particles.

    Parameters
    ----------
    star_particles : amuse.datamodel.particles.ParticleSet
        Star particles with ``mass`` and ``escaped`` attributes.

    Returns
    -------
    amuse.units.quantity.Quantity
        Total mass of particles with ``escaped == True``, in the mass units of
        the particle set.
    """
    escaped_stars = star_particles[star_particles.escaped == True]
    return escaped_stars.total_mass()

def extract_mass_components(star_particles):
    """Extract total, cluster, escaped and massive-object masses.

    Parameters
    ----------
    star_particles : amuse.datamodel.particles.ParticleSet
        Star particles with ``mass`` and ``escaped`` attributes.

    Returns
    -------
    total_mass : amuse.units.quantity.Quantity
        Total mass of all stars.
    nsc_mass : amuse.units.quantity.Quantity
        Mass of bound stars minus the maximum bound-particle mass.
    cmo_mass : amuse.units.quantity.Quantity
        Total mass of bound stars (``escaped == False``).
    escaped_mass : amuse.units.quantity.Quantity
        Total mass of escaped stars (``escaped == True``).
    black_hole_mass : amuse.units.quantity.Quantity
        Maximum mass among bound stars, treated as the BH candidate.

    Notes
    -----
    All masses carry the mass units of the input particle set. This function
    delegates to :func:`get_black_hole_mass`, :func:`get_NSC_mass` and
    :func:`get_escaped_mass`.
    """
    total_mass = star_particles.total_mass()
    cmo_mass = star_particles[star_particles.escaped == False].total_mass()
    escaped_mass = get_escaped_mass(star_particles)
    black_hole_mass = get_black_hole_mass(star_particles)
    nsc_mass = get_NSC_mass(star_particles)

    return total_mass, nsc_mass, cmo_mass, escaped_mass, black_hole_mass
