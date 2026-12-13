import numpy as np
from amuse.units import units
from multiprocessing import Pool, cpu_count

from tools.hdf5_loader import load_and_center_hdf5

def _get_envelope_indices(center_index, particles_per_envelope):
    """
    Returns the indices of particles within an envelope around a central index.

    This is a helper function for creating symmetric index ranges.

    Parameters:
    ----------
    center_index : int
        Central index around which to create the envelope.
    particles_per_envelope : int
        Total number of particles to include in the envelope.

    Returns:
    -------
    numpy.ndarray
        Array of indices forming the envelope.
    """
    half_envelope = particles_per_envelope // 2
    if particles_per_envelope % 2 == 1:
        start_idx = center_index - half_envelope
        end_idx = center_index + half_envelope
    else:
        start_idx = center_index - half_envelope + 1
        end_idx = center_index + half_envelope
    indices = np.arange(start_idx, end_idx + 1)
    return indices


def compute_velocity_dispersion(vx, vy, vz):
    """
    Calculate the velocity dispersion from velocity components.

    Parameters:
    ----------
    vx : array_like
        X-component of velocities.
    vy : array_like
        Y-component of velocities.
    vz : array_like
        Z-component of velocities.

    Returns:
    -------
    float
        Velocity dispersion calculated as the square root of the mean squared
        centered velocities.
    """
    sigma_x = np.std(vx)
    sigma_y = np.std(vy)
    sigma_z = np.std(vz)
    return np.sqrt(sigma_x ** 2 + sigma_y ** 2 + sigma_z ** 2)


def cumulative_velocity_dispersion(filename, mass_fractions, velocity_unit=units.km / units.s, use_bound_only=False):
    """
    Calculate cumulative velocity dispersion at increasing mass fractions.

    Parameters:
    ----------
    filename : str
        Path to the data file.
    mass_fractions : array_like
        Array of mass fractions (0-1) at which to calculate velocity dispersion.
    velocity_unit : units, optional
        Velocity unit for output. Default is units.km/units.s.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.

    Returns:
    -------
    tuple
        (velocity_dispersions, timestamp)
        - velocity_dispersions: Array of velocity dispersions at each mass fraction.
        - timestamp: Timestamp of the snapshot.
    """
    # Get centered data
    x, y, z, vx, vy, vz, masses, timestamp = load_and_center_hdf5(
        filename, center_pos=True, center_vel=False, use_ligated=use_bound_only
    )

    velocity_factor = (1 | units.m / units.s).value_in(velocity_unit)

    # Calculate cumulative mass fractions
    sigma_arr = np.zeros(len(mass_fractions))
    cumulative_mass_fraction = np.cumsum(masses) / np.sum(masses)

    # Get minimum meaningful mass fraction (first particle)
    min_valid_mf = cumulative_mass_fraction[0]

    for idx, mf in enumerate(mass_fractions):
        # Skip invalid mass fractions
        if mf < min_valid_mf or mf > 1.0:
            sigma_arr[idx] = np.nan
            continue

        # Mask for particles up to this mass fraction
        indices = np.where(cumulative_mass_fraction <= mf)[0]

        if len(indices) < 1:
            sigma_arr[idx] = np.nan
            continue

        sigma_arr[idx] = compute_velocity_dispersion(
            vx[indices], vy[indices], vz[indices]
        )

    return sigma_arr * velocity_factor, timestamp


def cumulative_momentum(filename, mass_fractions, velocity_unit=units.km / units.s,
                        mass_unit=units.MSun, use_bound_only=False, use_density=False):
    """
    Calculate cumulative momentum at increasing mass fractions.

    Parameters:
    ----------
    filename : str
        Path to the data file.
    mass_fractions : array_like
        Array of mass fractions (0-1) at which to calculate momentum.
    velocity_unit : units, optional
        Velocity unit for output. Default is units.km/units.s.
    mass_unit : units, optional
        Mass unit for output. Default is units.MSun.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_density : bool, optional
        If True, divide by total mass to get specific momentum. Default is False.

    Returns:
    -------
    tuple
        (momentum_values, timestamp)
    """
    # Get centered data
    x, y, z, vx, vy, vz, masses, timestamp = load_and_center_hdf5(
        filename, center_pos=True, center_vel=False, use_ligated=use_bound_only
    )

    if use_density:
        unit_factor = (1 | units.m / units.s).value_in(velocity_unit)
    else:
        unit_factor = (1 | units.kg).value_in(mass_unit) * (1 | units.m / units.s).value_in(velocity_unit)

    # Calculate cumulative mass fractions
    momentum_arr = np.zeros(len(mass_fractions))
    cumulative_mass_fraction = np.cumsum(masses) / np.sum(masses)

    # Get minimum meaningful mass fraction (first particle)
    min_valid_mf = cumulative_mass_fraction[0]

    for idx, mf in enumerate(mass_fractions):
        # Skip invalid mass fractions
        if mf < min_valid_mf or mf > 1.0:
            momentum_arr[idx] = np.nan
            continue

        # Mask for particles up to this mass fraction
        indices = np.where(cumulative_mass_fraction <= mf)[0]

        if len(indices) < 1:
            momentum_arr[idx] = np.nan
            continue

        momentum_x = np.sum(vx[indices] * masses[indices])
        momentum_y = np.sum(vy[indices] * masses[indices])
        momentum_z = np.sum(vz[indices] * masses[indices])
        momentum_arr[idx] = np.sqrt(momentum_x ** 2 + momentum_y ** 2 + momentum_z ** 2)

        if use_density:
            momentum_arr[idx] = momentum_arr[idx] / np.sum(masses[indices])

    return momentum_arr * unit_factor, timestamp


def cumulative_kinetic_energy(filename, mass_fractions, velocity_unit=units.km / units.s,
                              mass_unit=units.MSun, use_bound_only=False, use_density=False):
    """
    Calculate cumulative kinetic energy at increasing mass fractions.

    Parameters:
    ----------
    filename : str
        Path to the data file.
    mass_fractions : array_like
        Array of mass fractions (0-1) at which to calculate kinetic energy.
    velocity_unit : units, optional
        Velocity unit for output. Default is units.km/units.s.
    mass_unit : units, optional
        Mass unit for output. Default is units.MSun.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_density : bool, optional
        If True, divide by total mass to get specific kinetic energy. Default is False.

    Returns:
    -------
    tuple
        (kinetic_energy_values, timestamp)
    """
    # Get centered data
    x, y, z, vx, vy, vz, masses, timestamp = load_and_center_hdf5(
        filename, center_pos=True, center_vel=False, use_ligated=use_bound_only
    )

    kinetic_energy = (vx ** 2 + vy ** 2 + vz ** 2) * masses / 2

    if use_density:
        unit_factor = (1 | units.m / units.s).value_in(velocity_unit) ** 2
    else:
        unit_factor = (1 | units.kg).value_in(mass_unit) * ((1 | units.m / units.s).value_in(velocity_unit) ** 2)

    # Calculate cumulative mass fractions
    ek_arr = np.zeros(len(mass_fractions))
    cumulative_mass_fraction = np.cumsum(masses) / np.sum(masses)

    # Get minimum meaningful mass fraction (first particle)
    min_valid_mf = cumulative_mass_fraction[0]

    for idx, mf in enumerate(mass_fractions):
        # Skip invalid mass fractions
        if mf < min_valid_mf or mf > 1.0:
            ek_arr[idx] = np.nan
            continue

        # Mask for particles up to this mass fraction
        indices = np.where(cumulative_mass_fraction <= mf)[0]

        if len(indices) < 1:
            ek_arr[idx] = np.nan
            continue

        ek_arr[idx] = np.sum(kinetic_energy[indices])

        if use_density:
            ek_arr[idx] = ek_arr[idx] / np.sum(masses[indices])

    return ek_arr * unit_factor, timestamp


def apply_function_to_snapshots(snapshot_reader, analysis_function, function_kwargs=None,
                                index_spacing=1, use_parallel=False, n_workers=1, chunk_size=10):
    """
    Apply a function to multiple snapshots and collect the results.

    This function applies the given function to a series of snapshot files,
    collecting the results in a structured format. It's designed to work with
    functions that analyze snapshot data and return values with timestamps.

    Parameters:
    ----------
    snapshot_reader : SnapshotReader
        Instance of SnapshotReader containing stars_filenames and path.
    analysis_function : callable
        Function to apply to each snapshot. Should accept a filename as first argument
        and return (values, timestamp) where values can be an array or scalar.
    function_kwargs : dict, optional
        Keyword arguments to pass to the function. Default is None.
    index_spacing : int, optional
        Spacing between snapshot indices to process. Default is 1.
    use_parallel : bool, optional
        If True, enables parallel processing using multiple cores. Default is False.
    n_workers : int, optional
        Number of CPU cores to use for parallel processing. Default is 1.
    chunk_size : int, optional
        Size of chunks for parallel processing. Default is 10.

    Returns:
    -------
    tuple
        - values_matrix: 2D array where each column contains results from one snapshot
        - timestamps: array of timestamps for each processed snapshot

    Raises:
    ------
    AssertionError
        If n_workers is not greater than 1 when use_parallel is True.

    Notes:
    -----
    - For parallel processing, the function divides snapshots into chunks and processes
      each chunk in parallel while maintaining output order.
    - The function automatically determines the data structure based on whether the
      applied function returns scalar or array values.
    """
    # Create list of snapshot indices to process
    snapshot_indices = np.arange(0, len(snapshot_reader.stars_filenames), index_spacing)

    # Initialize timestamps array
    timestamps = np.zeros(len(snapshot_indices))

    # Prepare function arguments
    if function_kwargs is None:
        function_kwargs = {}

    # Parallel processing
    if use_parallel:
        # Ensure mf_arr exists in kwargs for array shape determination
        mass_fractions = function_kwargs.get('mass_fractions')
        if mass_fractions is None:
            raise ValueError("mass_fractions must be provided in function_kwargs for parallel processing")

        # Initialize data array
        data = np.zeros((len(mass_fractions), len(snapshot_indices)))

        assert n_workers > 1, "n_workers must be > 1 when use_parallel is True"

        # Set number of cores
        n_workers = min(n_workers, cpu_count() - 1)

        # Divide into ordered chunks
        chunks = [snapshot_indices[i:i + chunk_size]
                  for i in range(0, len(snapshot_indices), chunk_size)]

        print('Using parallel version with sequential output...')
        print(f'Number of cores: {n_workers}')
        print(f'Chunk size: {chunk_size}')
        print(f'Total chunks: {len(chunks)}')
        print('-------------------------')

        current_index = 0

        # Process chunks sequentially but with parallel processing within each chunk
        for chunk_num, chunk in enumerate(chunks):
            print(f'Processing chunk {chunk_num + 1}/{len(chunks)} '
                  f'(snapshots {chunk[0]}-{chunk[-1]})...')

            with Pool(processes=n_workers) as pool:
                # Prepare arguments for this chunk
                args_list = []
                for snapshot_idx in chunk:
                    filename = snapshot_reader.path + snapshot_reader.stars_filenames[snapshot_idx]
                    args_list.append((filename,))

                # Process chunk in parallel - starmap preserves order
                chunk_results = pool.starmap(analysis_function, args_list)

                # Store results in correct order
                for i, (data_i, timestamp) in enumerate(chunk_results):
                    global_index = current_index + i
                    timestamps[global_index] = timestamp
                    data[:, global_index] = data_i

                current_index += len(chunk)

                # Cleanup
                del chunk_results, args_list

        return data, timestamps

    # Sequential processing
    else:
        print('Using sequential version...')
        # Initialize list to collect results
        all_values = []

        # Process each snapshot
        for snapshot_idx in snapshot_indices:
            filename = snapshot_reader.path + snapshot_reader.stars_filenames[snapshot_idx]

            # Apply the function to current snapshot
            values, timestamp = analysis_function(filename, **function_kwargs)

            # Store results
            all_values.append(values)
            timestamps[snapshot_idx] = timestamp

        # Convert to numpy array for consistent output
        if np.isscalar(all_values[0]):
            values_matrix = np.array(all_values)
        else:
            # For array outputs, create 2D matrix where columns are snapshots
            values_matrix = np.column_stack(all_values)

        return values_matrix, timestamps

