"""
Module for calculating critical masses, relaxation masses, and BH efficiency.

This module provides functions to compute theoretical critical masses for
black hole formation and compare with simulation results.
"""

from amuse.units import units, constants
import numpy as np

from snapshot.snapshot_reader import SnapshotReader
from tools.mass_info import extract_mass_components
from scipy.special import lambertw

def compute_velocity_dispersion(star_particles):
    """
    Calculate velocity dispersion from star particles.

    Parameters:
    ----------
    star_particles : ParticleSet
        Star particles with vx, vy, vz attributes.

    Returns:
    -------
    Amuse quantity
        Velocity dispersion in units of velocity.
    """
    vx = star_particles.vx
    vy = star_particles.vy
    vz = star_particles.vz

    mean_vx = vx.mean()
    mean_vy = vy.mean()
    mean_vz = vz.mean()

    v2_centered = (vx - mean_vx) ** 2 + (vy - mean_vy) ** 2 + (vz - mean_vz) ** 2
    return v2_centered.mean().sqrt()


def compute_critical_mass(virial_radius, star_mass, star_radius, velocity_dispersion,
                          target_time, gas_fraction=None, verbose=False):
    """
    Calculate the critical mass for black hole formation.

    Parameters:
    ----------
    virial_radius : Amuse quantity
        Virial radius of the system.
    star_mass : Amuse quantity
        Typical stellar mass.
    star_radius : Amuse quantity
        Typical stellar radius.
    velocity_dispersion : Amuse quantity
        Velocity dispersion of the system.
    target_time : Amuse quantity
        Hubble time or simulation time.
    gas_fraction : float, optional
        Gas fraction (0.05, 0.1, 0.2). Default is None (0% gas).
    verbose : bool, optional
        If True, print results. Default is False.

    Returns:
    -------
    Amuse quantity
        Critical mass in solar masses.
    """
    # Safronov number and cross section
    A = (star_mass.value_in(units.MSun)) / (star_radius.value_in(units.RSun))
    B = ((100 | units.km * units.s ** -1) / velocity_dispersion) ** 2
    safronov_number = 9.54 * A * B
    cross_section = 16 * np.sqrt(np.pi) * (star_radius ** 2) * (1 + safronov_number)

    # Gas fraction parameter
    q = gas_fraction if gas_fraction is not None else 0

    # Critical mass calculation
    b = (4 * np.pi * star_mass) / (3 * cross_section * target_time * constants.G ** (1 / 2))
    c = (1 + q)
    m_crit = (virial_radius.value_in(units.pc) ** (7 / 3)) * \
             (b.value_in(units.MSun ** 1.5 * units.pc ** -3.5) ** (2 / 3)) * \
             (c ** (-2 / 3))

    if verbose:
        print(f'Critical mass: {m_crit:.2e} M_sun | q = {q}', flush=True)

    return m_crit | units.MSun

def compute_critical_mass_corrected(virial_radius, star_mass, star_radius,
                                    target_time, gas_fraction=None, verbose=False):
    """
    Calculate the corrected critical mass for collision time criteria.

    Parameters:
    ----------
    virial_radius : Amuse quantity
        Virial radius of the system.
    star_mass : Amuse quantity
        Typical stellar mass.
    star_radius : Amuse quantity
        Typical stellar radius.
    target_time : Amuse quantity
        Hubble time or simulation time.
    gas_fraction : float, optional
        Gas fraction (0.05, 0.1, 0.2). Default is None (0% gas).
    verbose : bool, optional
        If True, print results. Default is False.

    Returns:
    -------
    Amuse quantity
        Critical mass in solar masses.
    """
    # Some constants
    Rsun = 1 | units.RSun
    Msun = 1 | units.MSun
    v_100 = 100 | units.km*units.s**(-1)
    G = constants.G

    # Gas fraction parameter
    q = gas_fraction if gas_fraction is not None else 0

    # Alpha and beta
    alpha = (9.54*star_mass*Rsun*v_100**2)/(star_radius*G*Msun*(1+q))
    beta = (np.sqrt(np.pi*(1+q))*star_mass)/(12*G.sqrt()*target_time*(star_radius**2))

    # Determinant and solutions
    det = ((beta**2)*(virial_radius**7)/4 + (alpha**3)*(virial_radius**3)/27).sqrt()

    u1 = ((beta*(virial_radius**(7/2))/2 + det)**2).value_in(units.MSun**3)
    u1 = np.cbrt(u1) | units.MSun

    u2 = ((beta*(virial_radius**(7/2))/2 - det)**2).value_in(units.MSun**3)
    u2 = np.cbrt(u2) | units.MSun

    m_crit = u1 + u2 - ((2*alpha*virial_radius)/3).in_(units.MSun)

    if verbose:
        print(f'Critical mass: {m_crit:.2e} M_sun | q = {q}', flush=True)

    return m_crit.in_(units.MSun)


def compute_relaxation_mass(virial_radius, star_mass, target_time,
                            gas_fraction=None, verbose=False, k=-1):
    """
    Calculate the relaxation mass for two-body relaxation effects.

    Parameters:
    ----------
    virial_radius : Amuse quantity
        Virial radius of the system.
    star_mass : Amuse quantity
        Typical stellar mass.
    target_time : Amuse quantity
        Hubble time or simulation time.
    gas_fraction : float, optional
        Gas fraction (0.05, 0.1, 0.2). Default is None (0% gas).
    verbose : bool, optional
        If True, print results. Default is False.
    k : int, optional
        Branches of solutions for lambert function (-1, 0). Default is -1.

    Returns:
    -------
    Amuse quantity
        Relaxation mass in solar masses.
    """
    q = gas_fraction if gas_fraction is not None else 0

    R = virial_radius.value_in(units.pc)
    m = star_mass.value_in(units.MSun)
    t_H = target_time.value_in(units.yr)
    G = constants.G.value_in((units.pc**3)*(units.MSun**-1)*(units.yr**-2))
    lbda = (-0.1*(R**(3/2))*(1+q)**2) / (2*t_H*((m*G)**(1/2)))

    W0 = lambertw(lbda, k=k).real
    exp = np.exp(-2*W0)
    m_relax = m*exp/((1+q))

    if verbose:
        print(f'Relaxation mass: {m_relax:.2e} M_sun | q = {q}', flush=True)

    return m_relax | units.MSun


def get_black_hole_mass(star_particles):
    """
    Get the mass of the most massive bound object (black hole candidate).

    Parameters:
    ----------
    star_particles : ParticleSet
        Star particles with mass and escaped attributes.

    Returns:
    -------
    Amuse quantity
        Black hole mass in solar masses.
    """
    bound_stars = star_particles[star_particles.escaped == False]
    return bound_stars.mass.max()


def get_escaped_mass(star_particles):
    """
    Get the total mass of escaped stars.

    Parameters:
    ----------
    star_particles : ParticleSet
        Star particles with mass and escaped attributes.

    Returns:
    -------
    Amuse quantity
        Escaped mass in solar masses.
    """
    escaped_stars = star_particles[star_particles.escaped == True]
    return escaped_stars.total_mass()


def compute_model_statistics(models_dict, model_names, virial_radii, total_masses, target_time):
    """
    Compute critical mass, relaxation mass, BH mass, and efficiency for multiple models.

    Parameters:
    ----------
    models_dict : list
        List of model dictionaries (from directories_dict).
    model_names : list
        List of model names (e.g., ['A', 'B', 'C']).
    virial_radii : list
        List of virial radii for each model.
    total_masses : list
        List of total masses for each model.
    target_time : Amuse quantity
        Hubble time or simulation time to evaluate.

    Returns:
    -------
    tuple
        (critical_masses, relaxation_masses, bh_efficiencies, bh_masses, escaped_masses)
        Each is a dictionary keyed by model name with sub-dictionaries for gas fractions.
    """
    critical_masses = {}
    relaxation_masses = {}
    bh_efficiencies = {}
    bh_masses = {}
    escaped_masses = {}
    timestamp = {}

    for model_dict, model_name, virial_radius, total_mass in zip(
            models_dict, model_names, virial_radii, total_masses):

        print('--------------------------------------------------', flush=True)
        print(f'Processing model {model_name}...', flush=True)
        print('', flush=True)

        critical_masses[model_name] = {}
        relaxation_masses[model_name] = {}
        bh_masses[model_name] = {}
        escaped_masses[model_name] = {}
        bh_efficiencies[model_name] = {}
        timestamp[model_name] = {}

        # Create snapshot readers for each gas fraction
        sim_0 = SnapshotReader(
            path=model_dict['Ph4']['sim_1'],
            stars_prefix='stars_',
            gas_prefix='stars_',  # No gas in pure stellar simulation
            r_scale=virial_radius,
            total_mass=total_mass
        )
        sim_5 = SnapshotReader(
            path=model_dict['Bridge']['sim_5'],
            stars_prefix='stars_',
            gas_prefix='gas_',
            r_scale=virial_radius,
            total_mass=total_mass
        )
        sim_10 = SnapshotReader(
            path=model_dict['Bridge']['sim_10'],
            stars_prefix='stars_',
            gas_prefix='gas_',
            r_scale=virial_radius,
            total_mass=total_mass
        )
        sim_20 = SnapshotReader(
            path=model_dict['Bridge']['sim_20'],
            stars_prefix='stars_',
            gas_prefix='gas_',
            r_scale=virial_radius,
            total_mass=total_mass
        )
        gas_fractions = [None, 0.05, 0.1, 0.2]
        gas_labels = ['0%', '5%', '10%', '20%']

        # Get initial stellar properties
        initial_stars = sim_0.get_stars_snapshot(0)
        initial_total_mass = initial_stars.total_mass().in_(units.MSun)
        star_mass = initial_stars.mass.min()
        star_radius = initial_stars.radius.min()

        # Store initial total mass
        critical_masses[model_name]['Initial_mass'] = initial_total_mass

        # Compute velocity dispersion from initial snapshot
        velocity_disp = compute_velocity_dispersion(initial_stars)

        for gas_frac, gas_label in zip(gas_fractions, gas_labels):

            if gas_label == '0%':
                sim_ = sim_0
            elif gas_label == '5%':
                sim_ = sim_5
            elif gas_label == '10%':
                sim_ = sim_10
            else:
                sim_ = sim_20

            # Get snapshots at target time
            snap_idx = sim_.get_snapshot_index_at_time(target_time)
            stars_at_time = sim_.get_stars_snapshot(snap_idx)

            # Critical mass
            critical_masses[model_name][gas_label] = compute_critical_mass_corrected(
                virial_radius=virial_radius,
                star_mass=star_mass,
                star_radius=star_radius,
                target_time=target_time,
                gas_fraction=gas_frac
            )
            # Relaxation mass
            relaxation_masses[model_name][gas_label] = compute_relaxation_mass(
                virial_radius=virial_radius,
                star_mass=star_mass,
                target_time=target_time,
                gas_fraction=gas_frac,
                k=-1
            )

            # Get BH and escaped masses at target time
            bh_masses[model_name][gas_label] = get_black_hole_mass(stars_at_time).in_(units.MSun)
            escaped_masses[model_name][gas_label] = get_escaped_mass(stars_at_time).in_(units.MSun)

            # Calculate BH efficiency
            nsc_mass = (critical_masses[model_name]['Initial_mass'] -
                        escaped_masses[model_name][gas_label] -
                        bh_masses[model_name][gas_label])
            bh_efficiencies[model_name][gas_label] = 1 / (1 + nsc_mass / bh_masses[model_name][gas_label])

            # Timestamp
            timestamp[model_name][gas_label] = stars_at_time.get_timestamp().in_(units.yr)

        print(f'Model {model_name} completed', flush=True)
        print('', flush=True)

    return critical_masses, relaxation_masses, bh_efficiencies, bh_masses, escaped_masses, timestamp
