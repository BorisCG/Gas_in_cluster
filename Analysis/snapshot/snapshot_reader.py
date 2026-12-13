# Libraries for reading data
from amuse.lab import read_set_from_file

# Tools libraries
from amuse.units import nbody_system, units, constants
import numpy as np
import pandas as pd
import os


def sort_files(directory_path, stars_prefix, gas_prefix):
    '''
    Sorts gas and star particle files from a directory into ordered lists.

    The function filters files that start with the given prefixes, then sorts them
    alphabetically and by filename length to ensure correct numerical ordering
    (e.g., star_0, star_1, ..., star_10).

    Parameters:
    ----------
    directory_path : str
        Path to the directory containing the snapshot files.
    stars_prefix : str
        Prefix string that identifies star files (e.g., "stars_").
    gas_prefix : str
        Prefix string that identifies gas files (e.g., "gas_").

    Returns:
    -------
    tuple of (list, list)
        A tuple containing two sorted lists:
        - gas_files: Sorted list of gas snapshot filenames.
        - stars_files: Sorted list of star snapshot filenames.
    '''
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
    """
    Main class for managing and reading snapshot data from simulations.

    This class provides methods to access individual gas and star snapshots,
    compute core properties, and retrieve snapshot indices based on simulation time.

    Attributes:
    ----------
    path : str
        Path to the directory containing snapshot files.
    gas_filenames : list
        Sorted list of gas snapshot filenames.
    stars_filenames : list
        Sorted list of star snapshot filenames.
    gas_prefix : str
        Prefix used to identify gas files.
    stars_prefix : str
        Prefix used to identify star files.
    r_scale : Amuse quantity
        Virial radius scale.
    total_mass : Amuse quantity
        Total mass of the system.
    converter : nbody_system.nbody_to_si
        Converter for N-body to SI units.
    """

    def __init__(self, path, stars_prefix, gas_prefix, r_scale, total_mass):
        '''
        Initializes the SnapshotReader with paths and simulation parameters.

        Parameters:
        ----------
        path : str
            Path to the directory containing particle snapshot files.
        stars_prefix : str
            Prefix string that identifies star files (e.g., "stars_").
        gas_prefix : str
            Prefix string that identifies gas files (e.g., "gas_").
        r_scale : Amuse quantity
            Virial radius scale for unit conversion.
        total_mass : Amuse quantity
            Total mass of the system for unit conversion.

        Raises:
        ------
        ValueError
            If both gas and star file lists are empty.
        '''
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

        # Create analysis output directory if it doesn't exist
        if 'analysis' not in os.listdir(self.path):
            os.mkdir(self.path + 'analysis')

    # Return stars particles of certain index
    def get_stars_snapshot(self, snapshot_index):
        """
        Retrieves the star particles snapshot at the specified index.

        Parameters:
        ----------
        snapshot_index : int
            The index of the desired stars snapshot in self.stars_filenames.

        Returns:
        -------
        ParticleSet
            The particle set corresponding to the star snapshot at the given index.
            If the particles have an 'id' attribute, it is set as the particle index.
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
        """
        Retrieves the gas particles snapshot at the specified index.

        Parameters:
        ----------
        snapshot_index : int
            The index of the desired gas snapshot in self.gas_filenames.

        Returns:
        -------
        ParticleSet
            The particle set corresponding to the gas snapshot at the given index.
        """
        gas = read_set_from_file(
            self.path + self.gas_filenames[snapshot_index],
            compression_opts=7,
            close_file=True
        )
        return gas

    # density centre
    def compute_core_properties(self, particles, n_neighbors=7):
        """
        Computes the core center, core radius, and core density for a particle set.

        This method uses the density centre algorithm to find the densest region
        of the particle distribution.

        Parameters:
        ----------
        particles : ParticleSet
            The AMUSE particle set to analyze.
        n_neighbors : int, optional
            Number of neighbors to use for particle density calculation.
            Default is 7.

        Returns:
        -------
        tuple
            A tuple containing three quantities in SI units:
            - core_center: The coordinates of the density center.
            - core_radius: The characteristic radius of the core.
            - core_density: The density at the core center.
        """
        center, core_radius, core_density = particles.densitycentre_coreradius_coredens(
            self.converter, n_neighbors
        )
        return (self.converter.to_si(center),
                self.converter.to_si(core_radius),
                self.converter.to_si(core_density))

    # Index at time
    def get_snapshot_index_at_time(self, target_time):
        """
        Finds the snapshot index corresponding to a given simulation time.

        Parameters:
        ----------
        target_time : Amuse quantity
            The target simulation time in SI units (e.g., units.yr).

        Returns:
        -------
        int
            The index of the snapshot closest to or just after the target time.

        Prints:
        ------
        The selected snapshot index and its corresponding time in years.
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

        # Find snapshot just after target time
        mask = snapshot_times_yr > target_time_yr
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

    def collisional_timescale(self):
        """
        Computes the collisional timescale for the stellar system.

        This method uses the initial stellar properties (minimum mass and radius)
        assuming equal-mass stars at the beginning of the simulation.

        Returns:
        -------
        Amuse quantity
            The collisional timescale in SI units.
        """
        # Velocity dispersion estimate
        velocity_dispersion = (constants.G * self.total_mass / self.r_scale).sqrt()

        # Initial stellar properties (pre-collision values)
        star_mass = self.get_stars_snapshot(0).mass.min()
        star_radius = self.get_stars_snapshot(0).radius.min()

        # Number density
        number_density = (3 * self.total_mass / star_mass) / (4 * np.pi * self.r_scale ** 3)

        # Mean free path calculation with gravitational focusing
        theta = 9.54 * (star_mass * (1 | units.RSun) / ((1 | units.MSun) * star_radius)) * \
                ((100 | units.km * units.s ** -1) / velocity_dispersion) ** 2
        cross_section = 16 * np.sqrt(np.pi) * (star_radius ** 2) * (1 + theta)
        mean_free_path = 1 / (number_density * cross_section)

        return mean_free_path / velocity_dispersion

    def crossing_timescale(self):
        """
        Computes the dynamical crossing timescale of the system.

        The crossing time is the characteristic time for a star to traverse
        the system's virial radius.

        Returns:
        -------
        Amuse quantity
            The crossing timescale in SI units.
        """
        return (self.r_scale ** 3 / (constants.G * self.total_mass)).sqrt()

    def relaxation_timescale(self):
        """
        Computes the two-body relaxation timescale for the stellar system.

        This is the time over which stellar orbits are significantly altered
        by gravitational encounters.

        Returns:
        -------
        Amuse quantity
            The relaxation timescale in SI units.
        """
        # Estimate number of stars from initial snapshot
        star_mass = self.get_stars_snapshot(0).mass.min()
        number_of_stars = int(self.total_mass / star_mass)

        crossing_time = self.crossing_timescale()
        return 0.1 * number_of_stars * crossing_time / np.log(number_of_stars)
