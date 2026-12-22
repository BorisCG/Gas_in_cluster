"""Snapshot access for gas and star simulations.

This module reads the HDF5 particle snapshots written by the simulation codes
in ``Codes/`` and exposes them as AMUSE particle sets. It also provides the
conversion between simulation time and snapshot index and density-centre
properties used by the analysis scripts.

Inputs
------
A simulation directory containing ``stars_*`` and/or ``gas_*`` particle files.
The directory path must end with ``/`` because paths are concatenated directly
in the current implementation.

Files read
----------
``stars_<N>``, ``gas_<N>``
    Particle snapshots (no zero padding in ``N``).
``sim_data/snapshot_info.csv``
    Snapshot table used by :meth:`SnapshotReader.get_snapshot_index_at_time`.
    It must contain ``N_Snap`` and either ``time_nbody_yr`` or
    ``Time_nbody_yr``.

Files written
-------------
None. The module only reads simulation files.

Units
-----
Particle properties are AMUSE quantities. Mass and length scales passed to the
constructor are AMUSE quantities; the N-body converter is built with
``nbody_system.nbody_to_si(total_mass, r_scale)``. Methods that convert through
the converter return quantities in SI units.

Dependencies
------------
AMUSE (``read_set_from_file``, ``units``, ``nbody_system``), ``numpy``,
``pandas`` and ``os``. ``constants`` is still imported by the module but is
not currently used.

Known limitations
-----------------
The path concatenation assumes a trailing slash. File ordering is based on
filename length and assumes unpadded integer suffixes without unrelated files
sharing the same prefix. :meth:`SnapshotReader.get_snapshot_index_at_time`
requires the N-body time column and star snapshots.
"""

# Libraries for reading data
from amuse.lab import read_set_from_file

# Tools libraries
from amuse.units import nbody_system, units, constants
import numpy as np
import pandas as pd
import os


def sort_files(directory_path, stars_prefix, gas_prefix):
    """List and sort gas and star snapshot filenames in a directory.

    Files are filtered by prefix and then ordered first alphabetically and
    then by filename length. This reproduces numerical snapshot ordering for
    unpadded indices (for example ``stars_2`` before ``stars_10``).

    Parameters
    ----------
    directory_path : str
        Path to the directory containing the snapshot files.
    stars_prefix : str
        Prefix identifying star snapshot files, for example ``'stars_'``.
    gas_prefix : str
        Prefix identifying gas snapshot files, for example ``'gas_'``.

    Returns
    -------
    gas_files : list of str
        Gas snapshot filenames in the ordering described above.
    stars_files : list of str
        Star snapshot filenames in the ordering described above.

    Notes
    -----
    The filter is a literal prefix check on every directory entry; it does not
    verify that an entry is a regular file or that the suffix is numeric.
    """
    # Get all files in the directory
    all_files = os.listdir(directory_path)

    # Filter gas files by prefix
    gas_files = list(filter(lambda x: x[:len(gas_prefix)] == gas_prefix, all_files))

    # Filter star files by prefix
    stars_files = list(filter(lambda x: x[:len(stars_prefix)] == stars_prefix, all_files))

    # Sort: first alphabetically, then by length to maintain numerical order
    return (sorted(sorted(gas_files), key=len),
            sorted(sorted(stars_files), key=len))


#--------------------------------------- Class SnapshotReader ---------------------------------------#
class SnapshotReader:
    """Read and index gas and star snapshots for one simulation.

    The reader owns the sorted snapshot file lists, the N-body converter built
    from the global mass and length scales, and the time-index lookup used by
    the analysis scripts.

    Parameters
    ----------
    path : str
        Simulation directory path. It must end with ``/``.
    stars_prefix : str
        Prefix identifying star snapshot files, for example ``'stars_'``.
    gas_prefix : str
        Prefix identifying gas snapshot files, for example ``'gas_'``.
    r_scale : amuse.units.quantity.Quantity
        Virial radius scale used to build the N-body converter.
    total_mass : amuse.units.quantity.Quantity
        Total system mass used to build the N-body converter.

    Attributes
    ----------
    path : str
        Simulation directory path.
    gas_filenames : list of str
        Sorted gas snapshot filenames.
    stars_filenames : list of str
        Sorted star snapshot filenames.
    gas_prefix : str
        Prefix used to identify gas files.
    stars_prefix : str
        Prefix used to identify star files.
    r_scale : amuse.units.quantity.Quantity
        Virial radius scale, in length units.
    total_mass : amuse.units.quantity.Quantity
        Total system mass, in mass units.
    converter : amuse.units.nbody_system.nbody_to_si
        Converter between N-body and SI units built from ``total_mass`` and
        ``r_scale``.

    Notes
    -----
    The constructor only reads the directory listing and builds the filename
    lists. The prefix order is positional: star prefix before gas prefix,
    matching the existing callers throughout ``Analysis/``.
    """

    def __init__(self, path, stars_prefix, gas_prefix, r_scale, total_mass):
        """Initialize the reader and sort the available snapshot files.

        Parameters
        ----------
        path : str
            Simulation directory containing the particle snapshot files. It
            must end with ``/``.
        stars_prefix : str
            Prefix identifying star snapshot files, for example ``'stars_'``.
        gas_prefix : str
            Prefix identifying gas snapshot files, for example ``'gas_'``.
        r_scale : amuse.units.quantity.Quantity
            Virial radius scale for unit conversion.
        total_mass : amuse.units.quantity.Quantity
            Total system mass for unit conversion.

        Raises
        ------
        ValueError
            If both the gas and star filename lists are empty.

        """
        self.path = path
        self.gas_filenames, self.stars_filenames = sort_files(
            self.path, stars_prefix, gas_prefix
        )
        self.gas_prefix = gas_prefix
        self.stars_prefix = stars_prefix
        self.r_scale = r_scale
        self.total_mass = total_mass

        if len(self.gas_filenames) == 0 and len(self.stars_filenames) == 0:
            raise ValueError('Gas and Stars particles lists are both empty')

        self.converter = nbody_system.nbody_to_si(total_mass, r_scale)

    # Return stars particles of certain index
    def get_stars_snapshot(self, snapshot_index):
        """Read one star snapshot.

        Parameters
        ----------
        snapshot_index : int
            Index into ``stars_filenames``. Negative indices follow Python
            sequence indexing and are used, for example, for the last snapshot.

        Returns
        -------
        amuse.datamodel.particles.ParticleSet
            Star particle set read from the snapshot. If the set has an ``id``
            attribute, ``id`` is also assigned as the particle index.

        Notes
        -----
        The snapshot is read in HDF5 format with ``compression_opts=7`` and
        ``close_file=True``.
        """
        stars = read_set_from_file(
            self.path + self.stars_filenames[snapshot_index],
            compression_opts=7,
            close_file=True
        )
        if hasattr(stars, 'id'):
            stars.index = stars.id
        return stars
    
    # Return gas particles of certain index
    def get_gas_snapshot(self, snapshot_index):
        """Read one gas snapshot.

        Parameters
        ----------
        snapshot_index : int
            Index into ``gas_filenames``. Negative indices follow Python
            sequence indexing.

        Returns
        -------
        amuse.datamodel.particles.ParticleSet
            Gas particle set read from the snapshot.

        Notes
        -----
        The snapshot is read in HDF5 format with ``compression_opts=7`` and
        ``close_file=True``. Unlike :meth:`get_stars_snapshot`, this method
        does not reassign the particle index from ``id``.
        """
        gas = read_set_from_file(
            self.path + self.gas_filenames[snapshot_index],
            compression_opts=7,
            close_file=True
        )
        return gas

    # density centre
    def compute_core_properties(self, particles, n_neighbors=7):
        """Compute the density centre, core radius and core density.

        The calculation delegates to AMUSE's
        ``densitycentre_coreradius_coredens`` method, using the reader's
        N-body-to-SI converter and the requested neighbour count.

        Parameters
        ----------
        particles : amuse.datamodel.particles.ParticleSet
            Particle set to analyze.
        n_neighbors : int, optional
            Number of neighbours used for the local density estimate.
            Default is 7.

        Returns
        -------
        core_center : amuse.units.quantity.Quantity
            Density-centre coordinates converted to SI length units.
        core_radius : amuse.units.quantity.Quantity
            Characteristic core radius converted to SI length units.
        core_density : amuse.units.quantity.Quantity
            Density at the core centre converted to SI units.
        """
        center, core_radius, core_density = particles.densitycentre_coreradius_coredens(
            self.converter, n_neighbors
        )
        return (self.converter.to_si(center),
                self.converter.to_si(core_radius),
                self.converter.to_si(core_density))

    # Index at time
    def get_snapshot_index_at_time(self, target_time):
        """Find the first snapshot at or after a target time.

        Parameters
        ----------
        target_time : amuse.units.quantity.Quantity
            Target simulation time; any AMUSE time unit is accepted.

        Returns
        -------
        int
            Snapshot number selected from ``N_Snap``, or the last available
            star snapshot index when the selected number exceeds the star
            filename list.

        Notes
        -----
        The lookup reads ``sim_data/snapshot_info.csv`` and converts
        ``target_time`` to years. It accepts either ``time_nbody_yr`` or
        ``Time_nbody_yr`` as the time column. It selects the first snapshot
        with ``snapshot_time >= target_time``, so an exact time match returns
        that snapshot. If no snapshot is at or after the target, the row with
        the maximum snapshot number is selected. When the selected index is
        beyond the available star files, the last star file is used and its
        timestamp is read back. The selected index and time are printed to
        stdout.

        The implementation assumes ``N_Snap`` values correspond to the
        zero-based positions used to index ``stars_filenames`` and that star
        snapshots are available.
        """
        # Convert target time to years for comparison
        target_time_yr = target_time.value_in(units.yr)

        # Load snapshot information from CSV
        snapshot_data = pd.read_csv(self.path + 'sim_data/snapshot_info.csv')
        snapshot_numbers = snapshot_data['N_Snap'].to_numpy()

        # Handle column name variations for time
        if 'time_nbody_yr' in snapshot_data.columns:
            snapshot_times_yr = snapshot_data['time_nbody_yr'].to_numpy()
        else:
            snapshot_times_yr = snapshot_data['Time_nbody_yr'].to_numpy()

        # Find the first snapshot at or after the target time
        mask = snapshot_times_yr >= target_time_yr
        if mask.sum() == 0:
            snapshot_index = np.max(snapshot_numbers)
            snapshot_time_yr = np.max(snapshot_times_yr)
        else:
            snapshot_index = np.min(snapshot_numbers[mask])
            snapshot_time_yr = np.min(snapshot_times_yr[mask])

        # Ensure index is within available star snapshots
        if snapshot_index >= len(self.stars_filenames):
            snapshot_index = len(self.stars_filenames) - 1
            snapshot_time_yr = self.get_stars_snapshot(snapshot_index).get_timestamp().value_in(units.yr)

        print(f'index {snapshot_index} | time snapshot {snapshot_time_yr} yr')

        return snapshot_index
