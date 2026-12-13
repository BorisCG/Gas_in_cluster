# Amuse libraries
from amuse.io import read_set_from_file, write_set_to_file
from amuse.units import units
from amuse.datamodel import Particles, Particle

# Tools libraries
import numpy as np
import multiprocessing as mp
import os

import sys

sys.path.append('/home/bcuevas/Analysis/')
from snapshot.snapshot_reader import SnapshotReader
from tools.core_density import compute_density_center_with_velocity


def compute_lagrangian_radii(x_coords, y_coords, z_coords, particle_masses, mass_fractions, center, length_unit):
    """
    Calculates Lagrangian radii for given mass fractions.

    Lagrangian radii are the radii enclosing specified fractions of the total mass,
    computed from a given center.

    Parameters:
    ----------
    x_coords, y_coords, z_coords : array_like
        Particle coordinates.
    particle_masses : array_like
        Masses of particles.
    mass_fractions : array_like
        Mass fractions at which to calculate Lagrangian radii (e.g., [0.1, 0.3, 0.5, 0.9]).
    center : array_like
        Center coordinates [x, y, z] from which distances are calculated.
    length_unit : Amuse unit
        Unit for the output radii (e.g., units.pc).

    Returns:
    -------
    tuple
        (mass_fractions, lagrangian_radii) where lagrangian_radii is an array
        with the same length as mass_fractions, containing the corresponding radii.
    """
    # Compute distances from center
    distances = np.sqrt((x_coords - center[0]) ** 2 +
                        (y_coords - center[1]) ** 2 +
                        (z_coords - center[2]) ** 2)

    # Sort particles by distance
    sorted_indices = np.argsort(distances)
    masses_sorted = particle_masses[sorted_indices]
    distances_sorted = distances[sorted_indices]

    # Cumulative mass fraction
    cumulative_mass_fraction = np.cumsum(masses_sorted) / np.sum(masses_sorted)

    # Compute Lagrangian radii for each mass fraction
    lagrangian_radii = np.zeros(len(mass_fractions)) | length_unit

    for idx, mass_fraction in enumerate(mass_fractions):
        indices = np.where(cumulative_mass_fraction >= mass_fraction)[0]
        if len(indices) > 0:
            first_index = indices[0]
        else:
            print(f'No mass fraction found for {mass_fraction}', flush=True)
            first_index = -1
        lagrangian_radii[idx] = distances_sorted[first_index]

    return mass_fractions, lagrangian_radii


def store_lagrangian_radii_from_simulation(simulation_path, stars_prefix, gas_prefix, r_scale, total_mass,
                                           output_particles=None, snapshot_indices=None, k_neighbors=6,
                                           mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]), length_unit=units.pc,
                                           verbose=False, particle_type='stars', use_bound_only=False):
    """
    Computes and stores Lagrangian radii for multiple snapshots from a simulation.

    This function processes snapshots sequentially, calculates the density center
    and Lagrangian radii for each, and stores the results in a particle set.

    Parameters:
    ----------
    simulation_path : str
        Path to the directory containing snapshot files.
    stars_prefix : str
        Prefix string that identifies star files (e.g., "stars_").
    gas_prefix : str
        Prefix string that identifies gas files (e.g., "gas_").
    r_scale : Amuse quantity
        Virial radius scale for unit conversion.
    total_mass : Amuse quantity
        Total mass of the system for unit conversion.
    output_particles : Particles, optional
        Existing particle set to append results to. If None, a new particle set
        is created. Default is None.
    snapshot_indices : array_like, optional
        List of snapshot indices to process. If None, all available snapshots
        are processed. Default is None.
    k_neighbors : int, optional
        Number of neighbors to use for density center calculation.
        Default is 6.
    mass_fractions : array_like, optional
        Mass fractions at which to calculate Lagrangian radii.
        Default is [0.1, 0.3, 0.5, 0.9].
    length_unit : Amuse unit, optional
        Unit for Lagrangian radii output. Default is units.pc.
    verbose : bool, optional
        If True, prints progress information. Default is False.
    particle_type : str, optional
        Type of particles to analyze. Options: 'stars', 'gas', 'all'.
        Default is 'stars'.
    use_bound_only : bool, optional
        If True, only bound stars (escaped=False) are used. Default is False.

    Returns:
    -------
    Particles
        Particle set containing the computed Lagrangian radii. Each particle
        stores: index, denscent_x/y/z, denscent_vx/vy/vz, timestamp, and
        Lrad_XX attributes for each mass fraction.
    """
    # Initialize SnapshotReader
    snapshot_reader = SnapshotReader(
        path=simulation_path,
        stars_prefix=stars_prefix,
        gas_prefix=gas_prefix,
        r_scale=r_scale,
        total_mass=total_mass
    )
    num_snapshots = len(snapshot_reader.stars_filenames)

    # Create new particle set if none provided
    if output_particles is None:
        if verbose:
            print('Creating new particle set...')
        output_particles = Particles(0)

    # Use all snapshots if no specific indices provided
    if snapshot_indices is None:
        snapshot_indices = np.arange(0, len(snapshot_reader.stars_filenames))

    # Process each snapshot
    for snapshot_index in snapshot_indices:

        # Handle negative indexing (count from end)
        if snapshot_index < 0:
            snapshot_index = num_snapshots + snapshot_index

        # Load star particles for this snapshot
        stars = snapshot_reader.get_stars_snapshot(snapshot_index)
        gas = snapshot_reader.get_gas_snapshot(snapshot_index)

        # Filter bound stars if requested
        if use_bound_only:
            stars = stars[stars.escaped == False]

        # Select particles based on type
        if particle_type == 'stars':
            particles = stars
        elif particle_type == 'gas':
            particles = gas
        elif particle_type == 'all':
            particles = stars.copy()
            particles.add_particles(gas)
        else:
            raise ValueError('particle_type should be one of "stars", "gas" or "all"')

        # Compute density center (using stars for center calculation)
        density_center, center_velocity = compute_density_center_with_velocity(
            x_coords=stars.x, y_coords=stars.y, z_coords=stars.z,
            vx_coords=stars.vx, vy_coords=stars.vy, vz_coords=stars.vz,
            particle_masses=stars.mass,
            k_neighbors=k_neighbors,
            unit=units.pc
        )

        # Compute Lagrangian radii
        _, lagrangian_radii = compute_lagrangian_radii(
            x_coords=particles.x, y_coords=particles.y, z_coords=particles.z,
            particle_masses=particles.mass,
            mass_fractions=mass_fractions,
            center=density_center,
            length_unit=length_unit
        )

        # Create particle entry for this snapshot
        new_particle = Particle(key=snapshot_index)
        new_particle.index = snapshot_index
        new_particle.denscent_x, new_particle.denscent_y, new_particle.denscent_z = density_center
        new_particle.denscent_vx, new_particle.denscent_vy, new_particle.denscent_vz = center_velocity
        new_particle.timestamp = stars.get_timestamp()

        # Add Lagrangian radii as attributes
        for mass_fraction, lag_radius in zip(mass_fractions, lagrangian_radii):
            attribute_name = f'Lrad_{int(100 * mass_fraction)}'
            setattr(new_particle, attribute_name, lag_radius)

        output_particles.add_particle(new_particle)

    return output_particles


def save_lagrangian_radii_sequential(simulation_path, stars_prefix, gas_prefix, r_scale, total_mass,
                                     output_particles=None, k_neighbors=6,
                                     mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]), length_unit=units.pc,
                                     save_directory='', particle_type='stars', use_bound_only=False, max_files=None):
    """
    Computes Lagrangian radii for snapshots sequentially and saves results to a file.

    This function wraps store_lagrangian_radii_from_simulation and writes the
    results to an HDF5 file.

    Parameters:
    ----------
    simulation_path : str
        Path to the directory containing snapshot files.
    stars_prefix : str
        Prefix string that identifies star files (e.g., "stars_").
    gas_prefix : str
        Prefix string that identifies gas files (e.g., "gas_").
    r_scale : Amuse quantity
        Virial radius scale for unit conversion.
    total_mass : Amuse quantity
        Total mass of the system for unit conversion.
    output_particles : Particles, optional
        Existing particle set to append results to. If None, a new particle set
        is created. Default is None.
    k_neighbors : int, optional
        Number of neighbors to use for density center calculation.
        Default is 6.
    mass_fractions : array_like, optional
        Mass fractions at which to calculate Lagrangian radii.
        Default is [0.1, 0.3, 0.5, 0.9].
    length_unit : Amuse unit, optional
        Unit for Lagrangian radii output. Default is units.pc.
    save_directory : str, optional
        Directory where the output file will be saved. Default is empty string
        (current directory).
    particle_type : str, optional
        Type of particles to analyze. Options: 'stars', 'gas', 'all'.
        Default is 'stars'.
    use_bound_only : bool, optional
        If True, only bound stars (escaped=False) are used. Default is False.
    max_files : int, optional
        Maximum number of files to process, if None use the total files. Default is None.

    Returns:
    -------
    Particles
        Particle set containing the computed Lagrangian radii.
    """
    if max_files is None:
        snapshot_indices = None
    else:
        assert type(max_files) is int
        all_files = os.listdir(simulation_path)
        number_of_output_files = len(list(filter(lambda x: x[:len(stars_prefix)] == stars_prefix, all_files)))

        if max_files >= number_of_output_files:
            snapshot_indices = None
        else:
            snapshot_indices = np.linspace(0, number_of_output_files-1, max_files, dtype=int)

    # Compute Lagrangian radii
    results_particles = store_lagrangian_radii_from_simulation(
        simulation_path=simulation_path,
        stars_prefix=stars_prefix,
        gas_prefix=gas_prefix,
        r_scale=r_scale,
        total_mass=total_mass,
        output_particles=output_particles,
        snapshot_indices=snapshot_indices,
        k_neighbors=k_neighbors,
        mass_fractions=mass_fractions,
        length_unit=length_unit,
        particle_type=particle_type,
        use_bound_only=use_bound_only
    )

    # Construct filename
    if use_bound_only:
        filename = f'{save_directory}LagrangianRadii_Ligated_{particle_type}.hdf5'
    else:
        filename = f'{save_directory}LagrangianRadii_{particle_type}.hdf5'

    # Save to file
    write_set_to_file(results_particles, filename, format='hdf5', close_file=True,
                      overwrite_file=True, compression=True, compression_opts=7)

    print(f'File saved as {filename}')

    return results_particles


def process_snapshot_chunk(args):
    """
    Processes a chunk of snapshots to compute Lagrangian radii.

    This is a helper function for parallel processing. It computes Lagrangian
    radii for a subset of snapshots and saves the results to a temporary file.

    Parameters:
    ----------
    args : tuple
        A tuple containing:
        - chunk_indices : array_like
            Snapshot indices to process in this chunk.
        - simulation_path : str
            Path to the directory containing snapshot files.
        - stars_prefix : str
            Prefix string that identifies star files.
        - gas_prefix : str
            Prefix string that identifies gas files.
        - r_scale : Amuse quantity
            Virial radius scale for unit conversion.
        - total_mass : Amuse quantity
            Total mass of the system.
        - k_neighbors : int
            Number of neighbors for density center calculation.
        - mass_fractions : array_like
            Mass fractions for Lagrangian radii.
        - length_unit : Amuse unit
            Unit for Lagrangian radii output.
        - temp_directory : str
            Directory for temporary file storage.
        - particle_type : str
            Type of particles to analyze ('stars', 'gas', 'all').
        - use_bound_only : bool
            If True, only bound stars are used.

    Returns:
    -------
    tuple
        (temp_file_path, processed_indices, success_flag)
        - temp_file_path: Path to the temporary HDF5 file containing results.
        - processed_indices: The indices that were processed.
        - success_flag: True if processing was successful.
    """
    (chunk_indices, simulation_path, stars_prefix, gas_prefix,
     r_scale, total_mass, k_neighbors, mass_fractions, length_unit,
     temp_directory, particle_type, use_bound_only) = args

    # Create temporary file name for this chunk
    chunk_id = f"{chunk_indices[0]}_{chunk_indices[-1]}"
    temp_file_path = f"{temp_directory}/lagrangian_radii_chunk_{chunk_id}.hdf5"

    print(f"  Processing chunk {chunk_indices[0]}-{chunk_indices[-1]}...", flush=True)

    # Compute Lagrangian radii for this chunk
    result_set = store_lagrangian_radii_from_simulation(
        simulation_path=simulation_path,
        stars_prefix=stars_prefix,
        gas_prefix=gas_prefix,
        r_scale=r_scale,
        total_mass=total_mass,
        output_particles=None,
        snapshot_indices=chunk_indices,
        k_neighbors=k_neighbors,
        mass_fractions=mass_fractions,
        length_unit=length_unit,
        particle_type=particle_type,
        use_bound_only=use_bound_only
    )

    # Verify chunk was processed successfully
    if result_set is None:
        raise ValueError(
            f"store_lagrangian_radii_from_simulation returned None for chunk "
            f"{chunk_indices[0]}-{chunk_indices[-1]}")

    if len(result_set) == 0:
        raise ValueError(
            f"No particles processed for chunk {chunk_indices[0]}-{chunk_indices[-1]}")

    # Save chunk to temporary file
    write_set_to_file(result_set, temp_file_path, format='hdf5',
                      close_file=True, overwrite_file=True,
                      compression=True, compression_opts=7)

    return temp_file_path, chunk_indices, True


def parallel_lagrangian_radii(simulation_path, stars_prefix, gas_prefix, r_scale, total_mass,
                              n_workers=8, k_neighbors=6,
                              mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]),
                              length_unit=units.pc, save_directory='',
                              chunk_size=None, particle_type='stars', use_bound_only=False,
                              max_files=None):
    """
    Parallel version of save_lagrangian_radii_sequential.

    Processes snapshots in parallel chunks, then combines results into a single file.
    If a partial results file exists, processing resumes from the last completed snapshot.

    Parameters:
    ----------
    simulation_path : str
        Path to the directory containing snapshot files.
    stars_prefix : str
        Prefix string that identifies star files (e.g., "stars_").
    gas_prefix : str
        Prefix string that identifies gas files (e.g., "gas_").
    r_scale : Amuse quantity
        Virial radius scale for unit conversion.
    total_mass : Amuse quantity
        Total mass of the system for unit conversion.
    n_workers : int, optional
        Number of parallel workers to use. Default is 8.
    k_neighbors : int, optional
        Number of neighbors to use for density center calculation.
        Default is 6.
    mass_fractions : array_like, optional
        Mass fractions at which to calculate Lagrangian radii.
        Default is [0.1, 0.3, 0.5, 0.9].
    length_unit : Amuse unit, optional
        Unit for Lagrangian radii output. Default is units.pc.
    save_directory : str, optional
        Directory where the output file will be saved. Default is empty string
        (current directory).
    chunk_size : int, optional
        Number of snapshots per chunk. If None, automatically determined based
        on number of workers. Default is None.
    particle_type : str, optional
        Type of particles to analyze. Options: 'stars', 'gas', 'all'.
        Default is 'stars'.
    use_bound_only : bool, optional
        If True, only bound stars (escaped=False) are used. Default is False.
    max_files : int, optional
        Maximum number of files to process, if None use the total files. Default is None.

    Returns:
    -------
    Particles
        Particle set containing the computed Lagrangian radii for all snapshots.
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_directory, exist_ok=True)

    # Initialize SnapshotReader to get total number of snapshots
    snapshot_reader = SnapshotReader(
        path=simulation_path,
        stars_prefix=stars_prefix,
        gas_prefix=gas_prefix,
        r_scale=r_scale,
        total_mass=total_mass
    )

    if max_files is None:
        snapshot_indices = None
    else:
        assert type(max_files) is int
        number_of_output_files = len(snapshot_reader.stars_filenames)

        if max_files >= number_of_output_files:
            snapshot_indices = None
        else:
            snapshot_indices = np.linspace(0, number_of_output_files-1, max_files, dtype=int)

    # Determine indices to process
    if snapshot_indices is None:
        snapshot_indices = np.arange(0, len(snapshot_reader.stars_filenames))

    # Construct output filename
    if use_bound_only:
        output_filename = f'{save_directory}LagrangianRadii_Ligated_{particle_type}.hdf5'
    else:
        output_filename = f'{save_directory}LagrangianRadii_{particle_type}.hdf5'

    # Check for existing partial results
    if os.path.exists(output_filename):
        existing_results = read_set_from_file(output_filename, format='hdf5')
        if int(np.max(existing_results.index) + 1) == len(snapshot_reader.stars_filenames):
            print('File up to date')
            return existing_results
        # Resume from last completed snapshot
        snapshot_indices = np.arange(np.max(existing_results.index) + 1,
                                     len(snapshot_reader.stars_filenames)-1)
        output_particles = existing_results
    else:
        output_particles = Particles(0)

    # Determine chunk size
    if chunk_size is None:
        chunk_size = max(len(snapshot_indices) // (n_workers * 2), 100)
        chunk_size = min(chunk_size, 5000)

    # Divide indices into chunks
    chunks = [snapshot_indices[i:i + chunk_size]
              for i in range(0, len(snapshot_indices), chunk_size)]

    print(f"======= Lagrangian Radii ===============", flush=True)
    print(f"Simulation path: {simulation_path}", flush=True)
    print(f"Processing {len(snapshot_indices)} snapshots", flush=True)
    print(f"Workers: {n_workers}", flush=True)
    print(f"Chunks: {len(chunks)}", flush=True)
    print(f"========================================", flush=True)

    # Prepare arguments for each chunk
    args_list = []
    for chunk in chunks:
        args_list.append((
            chunk, simulation_path, stars_prefix, gas_prefix,
            r_scale, total_mass, k_neighbors, mass_fractions,
            length_unit, save_directory, particle_type, use_bound_only
        ))

    print(f"Initializing multiprocessing...", flush=True)

    successful_chunks = []
    failed_chunks = []

    with mp.Pool(processes=n_workers) as pool:
        results = pool.imap_unordered(process_snapshot_chunk, args_list)
        print("Processing chunks...", flush=True)

        for result in results:
            temp_file_path, chunk_indices, success = result
            if success:
                successful_chunks.append((temp_file_path, chunk_indices))
            else:
                failed_chunks.append(chunk_indices)

    print(f"\n========================================", flush=True)
    print(f"Results:", flush=True)
    print(f"  Successful chunks: {len(successful_chunks)}/{len(chunks)}", flush=True)
    print(f"========================================\n", flush=True)

    if len(successful_chunks) == 0:
        raise RuntimeError("No chunks were successfully processed.")

    # Combine results from all successful chunks
    print("Combining results into single file...", flush=True)
    total_particles = 0

    for temp_file_path, chunk_indices in successful_chunks:
        chunk_id = f"{chunk_indices[0]}_{chunk_indices[-1]}"
        print(f"  Loading chunk {chunk_id}...", flush=True)
        chunk_set = read_set_from_file(temp_file_path, format='hdf5')
        output_particles.add_particles(chunk_set)
        total_particles += len(chunk_set)

        # Clean up temporary file
        try:
            os.remove(temp_file_path)
        except:
            pass

    # Save combined results
    write_set_to_file(output_particles, output_filename, format='hdf5',
                      close_file=True, overwrite_file=True,
                      compression=True, compression_opts=7)

    print(f"", flush=True)
    print(f"  Finished", flush=True)
    print(f"  File: {output_filename}", flush=True)
    print(f"  Processed snapshots: {total_particles}/{len(snapshot_indices)}", flush=True)

    return output_particles
