# Libraries for reading data
from snapshot.snapshot_reader import SnapshotReader

# Tools libraries
from amuse.units import units, constants, nbody_system
from amuse.datamodel import Particles, Particle
from amuse.io import write_set_to_file, read_set_from_file
import numpy as np
import pandas as pd
import os

# multiprocessing
import multiprocessing as mp


def extract_mass_components(star_particles):
    """
    Extracts mass components from a star particle set.

    Calculates total mass, bound mass (CMO), escaped mass, and black hole mass.

    Parameters:
    ----------
    star_particles : ParticleSet
        Star particles from a snapshot.

    Returns:
    -------
    tuple
        (total_mass, cmo_mass, escaped_mass, black_hole_mass)
        - total_mass: Total mass of all stars
        - cmo_mass: Mass of bound stars (escaped=False)
        - escaped_mass: Mass of escaped stars
        - black_hole_mass: Maximum mass among bound stars (assumed to be the BH)
    """
    total_mass = star_particles.total_mass()
    bound_particles = star_particles[star_particles.escaped == False]
    cmo_mass = bound_particles.total_mass()
    escaped_mass = total_mass - cmo_mass
    black_hole_mass = bound_particles.mass.max()

    return total_mass, cmo_mass, escaped_mass, black_hole_mass


def get_mass_components_at_index(snapshot_reader, snapshot_index):
    """
    Retrieves mass components for a specific snapshot index.

    Parameters:
    ----------
    snapshot_reader : SnapshotReader
        The SnapshotReader instance for the simulation.
    snapshot_index : int
        Index of the snapshot to process.

    Returns:
    -------
    tuple
        (nsc_mass, escaped_mass, black_hole_mass, total_mass, cmo_mass)
        - nsc_mass: Nuclear star cluster mass (CMO mass minus BH mass)
        - escaped_mass: Mass of escaped stars
        - black_hole_mass: Mass of the black hole
        - total_mass: Total mass of all stars
        - cmo_mass: Mass of the central massive object (BH + NSC)
    """
    # Load star particles for this snapshot
    star_particles = snapshot_reader.get_stars_snapshot(snapshot_index)

    total_mass, cmo_mass, escaped_mass, black_hole_mass = extract_mass_components(star_particles)
    nsc_mass = cmo_mass - black_hole_mass  # Nuclear stellar cluster mass

    return nsc_mass, escaped_mass, black_hole_mass, total_mass, cmo_mass


def get_collision_history(snapshot_reader):
    """
    Extracts collision history information from the simulation.

    Retrieves cumulative collision counts over time, including information
    specifically for the most massive object (MMO).

    Parameters:
    ----------
    snapshot_reader : SnapshotReader
        The SnapshotReader instance for the simulation.

    Returns:
    -------
    tuple
        (simulation_times, cumulative_collisions, mmo_times, mmo_collisions)
        - simulation_times: Array of times (in years) for each collision event
        - cumulative_collisions: Cumulative number of collisions at each time
        - mmo_times: Array of times specifically for collisions involving the MMO
        - mmo_collisions: Cumulative MMO collisions at each time
    """
    # Get last snapshot to find the most massive object
    last_stars = snapshot_reader.get_stars_snapshot(-1)
    mmo_index = last_stars[last_stars.mass.argmax()].index

    # Load collision information from CSV
    collision_data = pd.read_csv(snapshot_reader.path + 'sim_data/collision_info.csv')

    # Handle case with no collisions
    if len(collision_data) == 0:
        final_time = last_stars.get_timestamp().value_in(units.yr)
        simulation_times = np.array([0.0, final_time])
        collisions = np.zeros_like(simulation_times)
        return (simulation_times | units.yr, collisions,
                simulation_times | units.yr, collisions)

    # Filter only conserved particles (collision products)
    mask_conserved = collision_data['status'] == 'conserved'
    conserved_collisions = collision_data[mask_conserved]

    # Filter collisions involving the most massive object
    mmo_collisions_data = conserved_collisions[conserved_collisions['index'] == mmo_index]

    # Build time arrays for all collisions
    simulation_times = np.zeros(len(conserved_collisions) + 2)
    simulation_times[1:-1] = conserved_collisions['Sim_time_yr'].to_numpy()
    simulation_times[-1] = last_stars.get_timestamp().value_in(units.yr)

    cumulative_collisions = np.ones(len(simulation_times)).cumsum() - 1
    cumulative_collisions[-1] = cumulative_collisions[-2]

    # Build time arrays for MMO collisions
    mmo_times = np.zeros(len(mmo_collisions_data) + 2)
    mmo_times[1:-1] = mmo_collisions_data['Sim_time_yr'].to_numpy()
    mmo_times[-1] = last_stars.get_timestamp().value_in(units.yr)

    mmo_cumulative_collisions = np.ones(len(mmo_times)).cumsum() - 1
    mmo_cumulative_collisions[-1] = mmo_cumulative_collisions[-2]

    return (simulation_times | units.yr, cumulative_collisions,
            mmo_times | units.yr, mmo_cumulative_collisions)


def get_collision_statistics(snapshot_reader):
    """
    Extracts detailed collision statistics from the simulation.

    Retrieves information about each collision event including time and masses
    of conserved and deleted particles.

    Parameters:
    ----------
    snapshot_reader : SnapshotReader
        The SnapshotReader instance for the simulation.

    Returns:
    -------
    tuple
        (collision_numbers, collision_times, conserved_masses, deleted_masses)
        - collision_numbers: Cumulative collision numbers (1, 2, 3, ...)
        - collision_times: Time of each collision in years
        - conserved_masses: Mass of the particle that survived each collision
        - deleted_masses: Mass of the particle that was deleted in each collision

    Raises:
    ------
    AssertionError
        If collision data consistency checks fail.
    """
    # Load collision information
    collision_data = pd.read_csv(snapshot_reader.path + 'sim_data/collision_info.csv')

    mask_conserved = collision_data['status'] == 'conserved'
    mask_deleted = collision_data['status'] == 'deleted'

    # Extract data for conserved and deleted particles
    conserved_times = collision_data[mask_conserved]['Sim_time_yr'].to_numpy()
    deleted_times = collision_data[mask_deleted]['Sim_time_yr'].to_numpy()

    conserved_masses = collision_data[mask_conserved]['mass_MSun'].to_numpy()
    deleted_masses = collision_data[mask_deleted]['mass_MSun'].to_numpy()

    # Generate cumulative collision numbers
    collision_numbers = np.ones(len(conserved_times)).cumsum()

    # Consistency checks
    assert np.sum(conserved_times - deleted_times) == 0, \
        "Conserved and deleted particles in a collision should have the same time"
    assert np.all(conserved_masses - deleted_masses >= 0), \
        "The conserved particle should be the one with the maximum mass"

    return (collision_numbers, conserved_times | units.yr,
            conserved_masses | units.MSun, deleted_masses | units.MSun)

def store_mass_info_from_simulation(simulation_path, stars_prefix, gas_prefix, r_scale, total_mass,
                                    output_particles=None, snapshot_indices=None):
    """
    Computes and stores mass information for multiple snapshots.

    This function processes snapshots sequentially, calculates mass components
    (NSC, escaped mass, BH mass, etc.), and stores the results.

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

    Returns:
    -------
    Particles
        Particle set containing the computed mass information. Each particle
        stores: index, M_tot, M_esc, M_BH, M_NSC, M_CMO, and timestamp.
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
        star_particles = snapshot_reader.get_stars_snapshot(snapshot_index)

        # Extract mass components
        nsc_mass, escaped_mass, black_hole_mass, total_mass, cmo_mass = get_mass_components_at_index(
            snapshot_reader, snapshot_index
        )

        # Create particle entry for this snapshot
        new_particle = Particle(key=snapshot_index)
        new_particle.index = snapshot_index
        new_particle.M_tot = total_mass
        new_particle.M_esc = escaped_mass
        new_particle.M_BH = black_hole_mass
        new_particle.M_NSC = nsc_mass
        new_particle.M_CMO = cmo_mass
        new_particle.timestamp = star_particles.get_timestamp()
        output_particles.add_particle(new_particle)

    return output_particles


def save_mass_info_sequential(simulation_path, stars_prefix, gas_prefix, r_scale, total_mass,
                              output_particles=None, snapshot_indices=None, save_directory=''):
    """
    Computes mass information for snapshots sequentially and saves results to a file.

    This function wraps store_mass_info_from_simulation and writes the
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
    snapshot_indices : array_like, optional
        List of snapshot indices to process. If None, all available snapshots
        are processed. Default is None.
    save_directory : str, optional
        Directory where the output file will be saved. Default is empty string
        (current directory).

    Returns:
    -------
    Particles
        Particle set containing the computed mass information.
    """
    # Compute mass information
    results_particles = store_mass_info_from_simulation(
        simulation_path=simulation_path,
        stars_prefix=stars_prefix,
        gas_prefix=gas_prefix,
        r_scale=r_scale,
        total_mass=total_mass,
        output_particles=output_particles,
        snapshot_indices=snapshot_indices
    )

    # Construct filename
    filename = f'{save_directory}Mass_info.hdf5'

    # Save to file
    write_set_to_file(results_particles, filename, format='hdf5', close_file=True,
                      overwrite_file=True, compression=True, compression_opts=7)

    print(f'File saved as {filename}')

    return results_particles


def process_mass_chunk(args):
    """
    Processes a chunk of snapshots to compute mass information.

    This is a helper function for parallel processing. It computes mass
    components for a subset of snapshots and saves the results to a temporary file.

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
        - temp_directory : str
            Directory for temporary file storage.

    Returns:
    -------
    tuple
        (temp_file_path, processed_indices, success_flag)
        - temp_file_path: Path to the temporary HDF5 file containing results.
        - processed_indices: The indices that were processed.
        - success_flag: True if processing was successful.
    """
    (chunk_indices, simulation_path, stars_prefix, gas_prefix,
     r_scale, total_mass, temp_directory) = args

    # Create temporary file name for this chunk
    chunk_id = f"{chunk_indices[0]}_{chunk_indices[-1]}"
    temp_file_path = f"{temp_directory}/mass_info_chunk_{chunk_id}.hdf5"

    print(f"  Processing chunk {chunk_indices[0]}-{chunk_indices[-1]}...", flush=True)

    # Compute mass information for this chunk
    result_set = store_mass_info_from_simulation(
        simulation_path=simulation_path,
        stars_prefix=stars_prefix,
        gas_prefix=gas_prefix,
        r_scale=r_scale,
        total_mass=total_mass,
        output_particles=None,
        snapshot_indices=chunk_indices
    )

    # Verify chunk was processed successfully
    if result_set is None:
        raise ValueError(
            f"store_mass_info_from_simulation returned None for chunk "
            f"{chunk_indices[0]}-{chunk_indices[-1]}")

    if len(result_set) == 0:
        raise ValueError(
            f"No particles processed for chunk {chunk_indices[0]}-{chunk_indices[-1]}")

    # Save chunk to temporary file
    write_set_to_file(result_set, temp_file_path, format='hdf5',
                      close_file=True, overwrite_file=True,
                      compression=True, compression_opts=7)

    return temp_file_path, chunk_indices, True


def parallel_mass_info(simulation_path, stars_prefix, gas_prefix, r_scale, total_mass,
                       n_workers=8, save_directory='', chunk_size=None, max_files=None):
    """
    Parallel version of save_mass_info_sequential.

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
    save_directory : str, optional
        Directory where the output file will be saved. Default is empty string
        (current directory).
    chunk_size : int, optional
        Number of snapshots per chunk. If None, automatically determined based
        on number of workers. Default is None.
    max_files : int, optional
        Maximum number of files to process, if None use the total files. Default is None.

    Returns:
    -------
    Particles
        Particle set containing the computed mass information for all snapshots.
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
    output_filename = f'{save_directory}Mass_info.hdf5'

    # Check for existing partial results
    if os.path.exists(output_filename):
        existing_results = read_set_from_file(output_filename, format='hdf5')
        if int(np.max(existing_results.index) + 1) == len(snapshot_reader.stars_filenames):
            print('File up to date')
            return existing_results
        # Resume from last completed snapshot
        snapshot_indices = np.arange(np.max(existing_results.index) + 1,
                                     len(snapshot_reader.stars_filenames))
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

    print(f"============== Mass Info ===============", flush=True)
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
            r_scale, total_mass, save_directory
        ))

    print(f"Initializing multiprocessing...", flush=True)

    successful_chunks = []
    failed_chunks = []

    with mp.Pool(processes=n_workers) as pool:
        results = pool.imap_unordered(process_mass_chunk, args_list)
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


def get_collisions_over_time(snapshot_reader, index_spacing=1):
    """
    Calculates cumulative collision counts at regular snapshot intervals.

    Parameters:
    ----------
    snapshot_reader : SnapshotReader
        The SnapshotReader instance for the simulation.
    index_spacing : int, optional
        Spacing between snapshot indices to sample. Default is 1 (every snapshot).

    Returns:
    -------
    tuple
        (timestamps, cumulative_collisions)
        - timestamps: Array of timestamps for each sampled snapshot
        - cumulative_collisions: Number of collisions that occurred up to each timestamp
    """
    num_snapshots = len(snapshot_reader.stars_filenames)
    sampled_indices = np.arange(0, num_snapshots, index_spacing, dtype=int)

    timestamps = np.zeros(len(sampled_indices)) | units.s
    cumulative_collisions = np.zeros(len(sampled_indices), dtype=int)

    initial_star_count = len(snapshot_reader.get_stars_snapshot(0))

    for i, snapshot_index in enumerate(sampled_indices):
        star_particles = snapshot_reader.get_stars_snapshot(snapshot_index)
        timestamps[i] = star_particles.get_timestamp()
        current_star_count = len(star_particles)
        cumulative_collisions[i] = initial_star_count - current_star_count

    return timestamps, cumulative_collisions