"""Mass components and mass-scale statistics for simulation snapshots.

This module combines the mass-scale calculations from
``tools.mass_scales`` with particle properties from
``tools.particle_properties``. The main entry point,
:func:`compute_models_statistics`, accepts already configured
:class:`~snapshot.snapshot_reader.SnapshotReader` instances together with
labels and gas fractions, so callers can assemble the model-independent input
they need.

Inputs
------
Snapshot readers, target time, per-reader labels and gas fractions.

Outputs
-------
Masses as AMUSE quantities in solar masses, BH efficiencies as dimensionless
numbers, and timestamps as AMUSE quantities in years.

Known limitations
-----------------
Results from :func:`compute_models_statistics` are keyed directly by label,
so labels must be unique for every snapshot. Mass components use the
``total_mass`` attribute stored by the snapshot reader rather than a mass
recomputed from the selected snapshot.
"""

from amuse.units import units

from tools.particle_properties import get_black_hole_mass, get_escaped_mass
from tools.mass_scales import compute_critical_mass_corrected, compute_relaxation_mass


def get_mass_components(snapshot, target_time):
    """Compute mass components and BH efficiency for one snapshot reader.

    Parameters
    ----------
    snapshot : snapshot.snapshot_reader.SnapshotReader
        Reader configured for one simulation. Its ``total_mass`` attribute is
        used as the reference total mass.
    target_time : amuse.units.quantity.Quantity
        Target simulation time. The reader selects the snapshot at or after
        this time.

    Returns
    -------
    bh_mass : amuse.units.quantity.Quantity
        Mass of the most massive bound particle in solar masses.
    escaped_mass : amuse.units.quantity.Quantity
        Total mass of escaped particles in solar masses.
    nsc_mass : amuse.units.quantity.Quantity
        Nuclear star cluster mass estimate,
        ``total_mass - escaped_mass - bh_mass``, in solar masses.
    bh_efficiency : float or amuse.units.quantity.Quantity
        Black-hole efficiency ``1 / (1 + nsc_mass / bh_mass)``.
    timestamp : amuse.units.quantity.Quantity
        Timestamp of the selected snapshot in years.

    Notes
    -----
    ``snapshot.total_mass`` is the mass scale stored by the reader's
    constructor, not the total mass recomputed from the selected particle
    set. The selected star snapshot is read once and passed to both
    :func:`tools.particle_properties.get_black_hole_mass` and
    :func:`tools.particle_properties.get_escaped_mass`.
    """
    total_mass = snapshot.total_mass

    # Get snapshots at target time
    snap_idx = snapshot.get_snapshot_index_at_time(target_time)
    stars_at_time = snapshot.get_stars_snapshot(snap_idx)

    # Get BH and escaped masses at target time
    bh_mass = get_black_hole_mass(stars_at_time).in_(units.MSun)
    escaped_mass = get_escaped_mass(stars_at_time).in_(units.MSun)

    # Calculate BH efficiency
    nsc_mass = total_mass - escaped_mass - bh_mass
    bh_efficiency = 1 / (1 + nsc_mass / bh_mass)

    timestamp = stars_at_time.get_timestamp().in_(units.yr)

    return bh_mass, escaped_mass, nsc_mass, bh_efficiency, timestamp


def get_collision_relaxation_mass_scales(snapshot, gas_fraction, target_time):
    """Compute collision and relaxation mass scales for one reader.

    Parameters
    ----------
    snapshot : snapshot.snapshot_reader.SnapshotReader
        Reader configured for one simulation. The virial radius is taken from
        ``snapshot.r_scale`` and the representative stellar mass and radius
        from the minimum mass and radius in star snapshot 0.
    gas_fraction : float or None
        Gas fraction passed to the mass-scale functions; ``None`` means zero
        gas.
    target_time : amuse.units.quantity.Quantity
        Target time for the mass-scale calculations.

    Returns
    -------
    M_coll : amuse.units.quantity.Quantity
        Critical mass from
        :func:`tools.mass_scales.compute_critical_mass_corrected`, in solar
        masses.
    M_relax : amuse.units.quantity.Quantity
        Relaxation mass from
        :func:`tools.mass_scales.compute_relaxation_mass`, in solar masses.
    """
    r_scale = snapshot.r_scale
    initial_stars = snapshot.get_stars_snapshot(0)
    star_radius = initial_stars.radius.min()
    star_mass = initial_stars.mass.min()

    M_relax = compute_relaxation_mass(virial_radius = r_scale, 
                                      star_mass=star_mass,
                                      target_time=target_time,
                                      gas_fraction=gas_fraction, 
                                      verbose=False, k=-1)
    M_coll = compute_critical_mass_corrected(virial_radius = r_scale, 
                                             star_mass = star_mass, 
                                             star_radius = star_radius,
                                             target_time = target_time, 
                                             gas_fraction=gas_fraction, verbose=False)
    return M_coll, M_relax


def compute_models_statistics(snapshot_list, labels_list, gas_fraction_list, target_time):
    """Compute mass-scale and mass-component statistics for several readers.

    Parameters
    ----------
    snapshot_list : list of snapshot.snapshot_reader.SnapshotReader
        Readers to evaluate, one per entry in the returned dictionaries.
    labels_list : list of str
        Labels used as keys in the returned dictionaries.
    gas_fraction_list : list of float or None
        Gas fraction corresponding to each reader. ``None`` means zero gas.
    target_time : amuse.units.quantity.Quantity
        Target simulation time used for the snapshot selection and
        mass-scale calculations.

    Returns
    -------
    critical_masses : dict
        Critical collision mass per label, in solar masses.
    relaxation_masses : dict
        Relaxation mass per label, in solar masses.
    bh_efficiencies : dict
        Black-hole efficiency per label.
    bh_masses : dict
        Black-hole mass per label, in solar masses.
    escaped_masses : dict
        Escaped mass per label, in solar masses.
    timestamp : dict
        Snapshot timestamp per label, in years.

    Notes
    -----
    The three input lists are traversed with ``zip``, so they should have the
    same length. Results are keyed directly by each label; labels must be
    unique if the caller wants to avoid overwriting earlier entries. The
    function does not construct readers or depend on model-specific directory
    dictionaries.
    """

    critical_masses = {}
    relaxation_masses = {}
    bh_efficiencies = {}
    bh_masses = {}
    escaped_masses = {}
    timestamp = {}
    
    for snapshot, label, gas_f in zip(snapshot_list, labels_list, gas_fraction_list):
        bh_mass, escaped_mass, nsc_mass, bh_efficiency, tstamp = get_mass_components(snapshot = snapshot, 
                                                                                     target_time = target_time)
        
        M_crit, M_relax = get_collision_relaxation_mass_scales(snapshot=snapshot, 
                                                               gas_fraction=gas_f, 
                                                               target_time=target_time)
        critical_masses[label] = M_crit
        relaxation_masses[label] = M_relax
        bh_efficiencies[label] = bh_efficiency
        bh_masses[label] = bh_mass
        escaped_masses[label] = escaped_mass 
        timestamp[label] = tstamp
    
    return critical_masses, relaxation_masses, bh_efficiencies, bh_masses, escaped_masses, timestamp
