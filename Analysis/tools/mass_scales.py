"""Analytical mass scales for black-hole formation in a star cluster.

The module provides two critical-mass expressions for black-hole formation
(an approximate expression and its corrected version) and the relaxation mass
associated with two-body relaxation effects.

Inputs
------
Cluster virial radius, representative stellar mass and radius, target time,
and optional gas fraction. All dimensional inputs are AMUSE quantities.

Outputs
-------
Mass scales returned as AMUSE quantities in solar masses.

Dependencies
------------
AMUSE units and constants, ``numpy`` and ``scipy.special.lambertw``.
"""

from amuse.units import units, constants
import numpy as np

from scipy.special import lambertw


def compute_critical_mass(virial_radius, star_mass, star_radius, velocity_dispersion,
                          target_time, gas_fraction=None, verbose=False):
    """Compute the approximate critical mass for black-hole formation.

    The calculation uses a Safronov number, a gravitational-focusing cross
    section and the gas fraction.

    Parameters
    ----------
    virial_radius : amuse.units.quantity.Quantity
        Virial radius of the system.
    star_mass : amuse.units.quantity.Quantity
        Representative stellar mass.
    star_radius : amuse.units.quantity.Quantity
        Representative stellar radius.
    velocity_dispersion : amuse.units.quantity.Quantity
        Velocity dispersion of the system.
    target_time : amuse.units.quantity.Quantity
        Target time (for example, a Hubble time or simulation time).
    gas_fraction : float, optional
        Gas fraction (for example, 0.05, 0.1 or 0.2). ``None`` is treated as
        zero gas.
    verbose : bool, optional
        If ``True``, print the critical mass and gas fraction. Default is
        ``False``.

    Returns
    -------
    amuse.units.quantity.Quantity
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
    """Compute the corrected critical mass for black-hole formation.

    This is the corrected version of the approximate expression in
    :func:`compute_critical_mass`, using the collision-time criterion and the
    gas fraction.

    Parameters
    ----------
    virial_radius : amuse.units.quantity.Quantity
        Virial radius of the system.
    star_mass : amuse.units.quantity.Quantity
        Representative stellar mass.
    star_radius : amuse.units.quantity.Quantity
        Representative stellar radius.
    target_time : amuse.units.quantity.Quantity
        Target time (for example, a Hubble time or simulation time).
    gas_fraction : float, optional
        Gas fraction (for example, 0.05, 0.1 or 0.2). ``None`` is treated as
        zero gas.
    verbose : bool, optional
        If ``True``, print the critical mass and gas fraction. Default is
        ``False``.

    Returns
    -------
    amuse.units.quantity.Quantity
        Corrected critical mass in solar masses.

    Notes
    -----
    The expression forms ``alpha`` and ``beta`` and evaluates the cube-root
    combination ``u1 + u2 - 2*alpha*R/3``. Unlike
    :func:`compute_critical_mass`, this function does not take the velocity
    dispersion as an argument.
    """
    # Some constants
    Rsun = 1 | units.RSun
    Msun = 1 | units.MSun
    v_100 = 100 | units.km*units.s**(-1)
    G = constants.G

    # Gas fraction parameter
    q = gas_fraction if gas_fraction is not None else 0

    # Alpha and beta
    alpha = (9.54*star_mass*Rsun*v_100**2)/(star_radius*G*Msun*(1+q)**2)
    beta = (np.sqrt(np.pi)*star_mass)/(12*G.sqrt()*target_time*(star_radius**2)*(1+q))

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
    """Compute the relaxation mass scale from two-body relaxation.

    Parameters
    ----------
    virial_radius : amuse.units.quantity.Quantity
        Virial radius of the system.
    star_mass : amuse.units.quantity.Quantity
        Representative stellar mass.
    target_time : amuse.units.quantity.Quantity
        Target time (for example, a Hubble time or simulation time).
    gas_fraction : float, optional
        Gas fraction (for example, 0.05, 0.1 or 0.2). ``None`` is treated as
        zero gas.
    verbose : bool, optional
        If ``True``, print the relaxation mass and gas fraction. Default is
        ``False``.
    k : int, optional
        Branch of the Lambert W function (``-1`` or ``0``). Default is
        ``-1``.

    Returns
    -------
    amuse.units.quantity.Quantity
        Relaxation mass in solar masses.

    Notes
    -----
    The calculation evaluates the Lambert W function at the argument
    ``-1/(2*lambda)``, where
    ``lambda = t_H * sqrt(m*G) / (0.1 * R**(3/2) * (1+q)**2)``, uses the
    selected branch ``k`` (default ``-1``), and returns
    ``m * exp(-2*W) / (1+q)**2``. The real part of ``W`` is taken.
    """
    q = gas_fraction if gas_fraction is not None else 0

    R = virial_radius.value_in(units.pc)
    m = star_mass.value_in(units.MSun)
    t_H = target_time.value_in(units.yr)
    G = constants.G.value_in((units.pc**3)*(units.MSun**-1)*(units.yr**-2))
    lbda = (-0.1*(R**(3/2))*(1+q)**2) / (2*t_H*((m*G)**(1/2)))

    W0 = lambertw(lbda, k=k).real
    exp = np.exp(-2*W0)
    m_relax = m*exp/((1+q)**2)

    if verbose:
        print(f'Relaxation mass: {m_relax:.2e} M_sun | q = {q}', flush=True)

    return m_relax | units.MSun
