"""Collision history and statistics from the collision log.

Both functions read ``sim_data/collision_info.csv`` from the simulation
directory. Each collision is stored as two rows with the same timestamp: one
``conserved`` row for the surviving particle and one ``deleted`` row for the
absorbed particle. All returned times are AMUSE quantities in years and
masses are AMUSE quantities in solar masses.

The collision log is written by ``Codes/Gravity.py``. The functions assume
that the ``conserved`` and ``deleted`` rows are paired in file order and that
the ``conserved`` particle is the more massive member of the pair (ties are
kept by the writer).

Dependencies
------------
``numpy``, ``pandas``, AMUSE units and
:class:`~snapshot.snapshot_reader.SnapshotReader`.
"""

import numpy as np
import pandas as pd
from amuse.units import units


def get_collision_history(snapshot_reader):
    """Extract cumulative collision histories from the collision log.

    Parameters
    ----------
    snapshot_reader : SnapshotReader
        Reader configured for the simulation.

    Returns
    -------
    history_times : amuse.units.quantity.Quantity
        Times in years, starting at 0 and ending at the final snapshot time.
    cumulative_collision_counts : numpy.ndarray
        Cumulative number of collisions at each time in ``history_times``.
    mmo_history_times : amuse.units.quantity.Quantity
        Times in years for collisions involving the final most massive bound
        object, starting at 0 and ending at the final snapshot time.
    mmo_cumulative_collision_counts : numpy.ndarray
        Cumulative number of direct MMO collisions at each time in
        ``mmo_history_times``.
    mmo_collision_tree_counts : numpy.ndarray
        Cumulative number of original stellar masses contained in the MMO
        after each collision, in units of the minimum stellar mass. This
        includes stars that had already been merged into the object colliding
        with the MMO.

    Raises
    ------
    ValueError
        If the collision log does not contain paired ``conserved`` and
        ``deleted`` rows with matching timestamps.

    Notes
    -----
    The MMO is identified as the most massive bound star in the final
    snapshot. The history arrays include an initial point at ``t = 0`` and a
    final point at the last snapshot timestamp; the final cumulative value is
    repeated at the last time. If the log is empty, all returned arrays have
    length two, with zero collision counts and an MMO tree count of one.
    """
    final_stars = snapshot_reader.get_stars_snapshot(-1)
    final_bound_stars = final_stars[final_stars.escaped == False]
    mmo_index = int(final_bound_stars[final_bound_stars.mass.argmax()].index)
    final_time_yr = final_stars.get_timestamp().value_in(units.yr)

    # Only these columns are needed for the cumulative history
    collision_log = pd.read_csv(
        snapshot_reader.path + 'sim_data/collision_info.csv',
        usecols=['Sim_time_yr', 'mass_MSun', 'index', 'status'],
    )

    # Handle simulations without any recorded collision
    if collision_log.empty:
        times = np.array([0.0, final_time_yr])
        no_collisions = np.zeros(2, dtype=int)
        mmo_tree = np.ones(2, dtype=float)
        return (times | units.yr, no_collisions,
                times | units.yr, no_collisions.copy(), mmo_tree)

    conserved_rows = collision_log[
        collision_log['status'] == 'conserved'
    ].reset_index(drop=True)
    deleted_rows = collision_log[
        collision_log['status'] == 'deleted'
    ].reset_index(drop=True)

    if len(conserved_rows) != len(deleted_rows):
        raise ValueError(
            'collision_info.csv must contain one conserved and one deleted '
            'row per collision'
        )

    event_times = conserved_rows['Sim_time_yr'].to_numpy()
    if not np.allclose(event_times, deleted_rows['Sim_time_yr'].to_numpy()):
        raise ValueError(
            'conserved and deleted collision rows are not paired in time'
        )

    # Mass of the merged object immediately after each collision
    merged_event_masses = (
        conserved_rows['mass_MSun'].to_numpy()
        + deleted_rows['mass_MSun'].to_numpy()
    )

    # Reference mass for counting original stars in the collision tree
    min_stellar_mass = collision_log['mass_MSun'].min()

    mmo_mask = conserved_rows['index'].to_numpy() == mmo_index
    mmo_event_times = event_times[mmo_mask]
    mmo_event_masses = merged_event_masses[mmo_mask]

    history_times = np.concatenate(([0.0], event_times, [final_time_yr]))
    n_collisions = len(event_times)
    cumulative_collision_counts = np.concatenate((
        np.arange(n_collisions + 1, dtype=int),
        [n_collisions],
    ))

    mmo_history_times = np.concatenate((
        [0.0], mmo_event_times, [final_time_yr]
    ))
    n_mmo_collisions = len(mmo_event_times)
    mmo_cumulative_collision_counts = np.concatenate((
        np.arange(n_mmo_collisions + 1, dtype=int),
        [n_mmo_collisions],
    ))

    mmo_collision_tree_counts = np.ones(len(mmo_history_times), dtype=float)
    if n_mmo_collisions > 0:
        mmo_collision_tree_counts[1:-1] = (
            mmo_event_masses / min_stellar_mass
        )
        mmo_collision_tree_counts[-1] = mmo_collision_tree_counts[-2]

    return (
        history_times | units.yr,
        cumulative_collision_counts,
        mmo_history_times | units.yr,
        mmo_cumulative_collision_counts,
        mmo_collision_tree_counts,
    )


def get_collision_statistics(snapshot_reader):
    """Extract per-collision times and particle masses from the log.

    Parameters
    ----------
    snapshot_reader : SnapshotReader
        Reader configured for the simulation.

    Returns
    -------
    collision_numbers : numpy.ndarray
        Cumulative collision numbers ``1, 2, 3, ...`` in file order.
    collision_times : amuse.units.quantity.Quantity
        Collision times in years.
    conserved_masses : amuse.units.quantity.Quantity
        Masses before the collision of the particles that survived, in solar
        masses. These are the masses recorded in the ``conserved`` rows, not
        the post-merge masses.
    deleted_masses : amuse.units.quantity.Quantity
        Masses before the collision of the particles that were deleted, in
        solar masses.

    Raises
    ------
    AssertionError
        If the number or timestamps of ``conserved`` and ``deleted`` rows do
        not match.

    Notes
    -----
    Returns arrays of length zero if the collision log contains no events.
    The function assumes the rows are ordered consistently with the
    ``conserved`` and ``deleted`` pairs and compares timestamps element by
    element.
    """
    # Load collision information
    collision_data = pd.read_csv(snapshot_reader.path + 'sim_data/collision_info.csv')

    mask_conserved = collision_data['status'] == 'conserved'
    mask_deleted = collision_data['status'] == 'deleted'

    # Extract data for conserved and deleted particles in file order
    conserved_times = collision_data[mask_conserved]['Sim_time_yr'].to_numpy()
    deleted_times = collision_data[mask_deleted]['Sim_time_yr'].to_numpy()

    conserved_masses = collision_data[mask_conserved]['mass_MSun'].to_numpy()
    deleted_masses = collision_data[mask_deleted]['mass_MSun'].to_numpy()

    # Generate cumulative collision numbers
    collision_numbers = np.ones(len(conserved_times)).cumsum()

    # Consistency checks: one conserved and one deleted row per collision
    assert len(conserved_times) == len(deleted_times)
    assert np.all(conserved_times == deleted_times)

    return (collision_numbers, conserved_times | units.yr,
            conserved_masses | units.MSun, deleted_masses | units.MSun)