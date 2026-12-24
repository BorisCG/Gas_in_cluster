"""Mass-component evolution products for simulation snapshots.

This module stores per-snapshot stellar mass components in AMUSE particle
sets and writes them to HDF5. It is the mass-evolution counterpart of
``tools/lagrangian_radius.py`` and reads snapshots through a
:class:`~snapshot.snapshot_reader.SnapshotReader`.

Inputs
------
A configured ``SnapshotReader``, optional snapshot indices, and an optional
existing output particle set.

Outputs
-------
Particle sets with one particle per processed snapshot. Each particle stores
``index``, ``M_tot``, ``M_esc``, ``M_BH``, ``M_NSC``, ``M_CMO`` and
``timestamp``.

Files read
----------
Star snapshots through ``SnapshotReader``.

Files written
-------------
``Mass_info.hdf5`` in ``save_directory``. Parallel processing also writes
temporary ``mass_info_chunk_<first>_<last>.hdf5`` files in the same
directory.

Units
-----
Mass attributes are AMUSE quantities in the mass units of the snapshot
particles (``MSun`` in the current simulations); timestamps are AMUSE
quantities.

Dependencies
------------
AMUSE (``Particles``, ``Particle``, HDF5 I/O), ``numpy``,
``multiprocessing``, ``os``, ``SnapshotReader`` and
``particle_properties.extract_mass_components``.

Known limitations
-----------------
``store_mass_info_from_simulation`` is the low-level builder and does not
filter indices already present in ``output_particles``; the save functions
perform that filtering against the existing ``Mass_info.hdf5`` file before
calling it. Both save functions sort the particle set by ``index`` before
writing.
"""

# Libraries for reading data
from tools.particle_properties import extract_mass_components

# Tools libraries
from amuse.datamodel import Particles, Particle
from amuse.io import write_set_to_file, read_set_from_file
import numpy as np
import os

# multiprocessing
import multiprocessing as mp

def _normalize_snapshot_indices(snapshot_reader, snapshot_indices):
    num_snapshots = len(snapshot_reader.stars_filenames)
    if snapshot_indices is None:
        return np.arange(num_snapshots, dtype=int)

    indices = np.asarray(snapshot_indices, dtype=int)
    return np.where(indices < 0, num_snapshots + indices, indices)

def store_mass_info_from_simulation(snapshot_reader, output_particles=None, 
                                    snapshot_indices=None):
    """Compute and store mass components for selected snapshots.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader configured for the simulation.
    output_particles : amuse.datamodel.particles.ParticleSet, optional
        Existing particle set to append results to. If ``None``, a new empty
        particle set is created. Default is ``None``.
    snapshot_indices : array_like, optional
        Snapshot indices to process. Negative indices count from the end. If
        ``None``, all available star snapshots are processed. Default is
        ``None``.

    Returns
    -------
    amuse.datamodel.particles.ParticleSet
        Particle set with one particle per processed snapshot. Attributes:
        ``index``, ``M_tot``, ``M_esc``, ``M_BH``, ``M_NSC``, ``M_CMO`` and
        ``timestamp``.

    Notes
    -----
    This low-level function does not filter indices already present in
    ``output_particles``. Each star snapshot is read once and passed directly
    to :func:`tools.particle_properties.extract_mass_components`.
    """

    # Create new particle set if none provided
    if output_particles is None:
        output_particles = Particles(0)

    # Use all snapshots if no specific indices provided
    snapshot_indices = _normalize_snapshot_indices(snapshot_reader, snapshot_indices)

    # Process each snapshot
    for snapshot_index in snapshot_indices:
        snapshot_index = int(snapshot_index)

        # Load star particles for this snapshot
        star_particles = snapshot_reader.get_stars_snapshot(snapshot_index)

        # Extract mass components
        total_mass, nsc_mass, cmo_mass, escaped_mass, black_hole_mass = extract_mass_components(
            star_particles)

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


def save_mass_info_sequential(snapshot_reader, snapshot_indices=None, save_directory=''):
    """Compute mass components sequentially and save them to HDF5.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader configured for the simulation.
    snapshot_indices : array_like, optional
        Snapshot indices to process. Negative indices are normalized against
        the snapshot list. If ``None``, all star snapshots are processed.
        Default is ``None``.
    save_directory : str, optional
        Directory where ``Mass_info.hdf5`` is written. It should end with
        ``/`` because the filename is concatenated directly. Default is the
        current directory.

    Returns
    -------
    amuse.datamodel.particles.ParticleSet
        Particle set containing the computed mass components, sorted by
        ``index``.

    Notes
    -----
    If ``Mass_info.hdf5`` already exists, its particles are loaded and
    snapshot indices already present in the file are skipped. The combined
    result is sorted by ``index`` and the output file is overwritten.
    """
    snapshot_indices = _normalize_snapshot_indices(snapshot_reader, snapshot_indices)

    # Construct filename
    output_filename = f'{save_directory}Mass_info.hdf5'

    # Load existing output and keep only pending indices
    if os.path.exists(output_filename):
        output_particles = read_set_from_file(output_filename, format='hdf5')
        existing_indices = {int(i) for i in output_particles.index}
        snapshot_indices = np.array([int(i) for i in snapshot_indices 
                                     if int(i) not in existing_indices], dtype=int)
    else:
        output_particles = Particles(0)

    # Compute mass information
    results_particles = store_mass_info_from_simulation(snapshot_reader,
                                                        output_particles=output_particles,
                                                        snapshot_indices=snapshot_indices)

    # Sort by snapshot index before writing
    if len(results_particles) > 0:
        results_particles = results_particles.sorted_by_attribute('index')

    # Save to file
    write_set_to_file(results_particles, output_filename, format='hdf5', close_file=True,
                      overwrite_file=True, compression=True, compression_opts=7)

    print(f'File saved as {output_filename}')

    return results_particles


def process_mass_chunk(args):
    """Compute one chunk of mass components for parallel processing.

    Parameters
    ----------
    args : tuple
        Tuple containing, in order: ``chunk_indices``, ``snapshot_reader``
        and ``temp_directory``. ``snapshot_reader`` is a
        :class:`~snapshot.snapshot_reader.SnapshotReader` instance and
        ``temp_directory`` is the directory in which the chunk HDF5 file is
        written.

    Returns
    -------
    temp_file_path : str
        Path of the temporary HDF5 file containing the chunk results.
    chunk_indices : array_like
        Snapshot indices processed in the chunk.
    success : bool
        ``True`` on successful completion.

    Raises
    ------
    ValueError
        If the computation returns ``None`` or an empty particle set.
    """
    (chunk_indices, snapshot_reader, temp_directory) = args

    # Create temporary file name for this chunk
    chunk_id = f"{chunk_indices[0]}_{chunk_indices[-1]}"
    temp_file_path = f"{temp_directory}/mass_info_chunk_{chunk_id}.hdf5"

    print(f"  Processing chunk {chunk_indices[0]}-{chunk_indices[-1]}...", flush=True)

    # Compute mass information for this chunk
    result_set = store_mass_info_from_simulation(
        snapshot_reader=snapshot_reader,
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


def parallel_mass_info(snapshot_reader, n_workers=8, save_directory='', 
                       chunk_size=None, snapshot_indices=None):
    """Compute mass components in parallel chunks and save one HDF5 file.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader configured for the simulation.
    n_workers : int, optional
        Number of worker processes. Default is 8.
    save_directory : str, optional
        Directory where chunk and final ``Mass_info.hdf5`` files are written.
        It should end with ``/`` because filenames are concatenated directly.
        Default is the current directory.
    chunk_size : int, optional
        Number of snapshots per chunk. If ``None``, automatically determined
        from ``n_workers`` and the number of snapshots, with limits 100 and
        5000. Default is ``None``.
    snapshot_indices : array_like, optional
        Snapshot indices to process. Negative indices are normalized against
        the snapshot list. If ``None``, all available star snapshots are
        processed. Default is ``None``.

    Returns
    -------
    amuse.datamodel.particles.ParticleSet
        Combined particle set with the computed mass components.

    Notes
    -----
    If ``Mass_info.hdf5`` already exists, it is loaded and indices already
    present are skipped. Pending indices are processed in chunks, combined
    with the existing particle set and sorted by ``index`` before writing.
    If no pending indices remain, the existing set is returned sorted by
    ``index``.
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_directory, exist_ok=True)

    snapshot_indices = _normalize_snapshot_indices(snapshot_reader, snapshot_indices)

    # Construct output filename
    output_filename = f'{save_directory}Mass_info.hdf5'

    # Check for existing partial results
    if os.path.exists(output_filename):
        output_particles = read_set_from_file(output_filename, format='hdf5')
        existing_indices = {int(i) for i in output_particles.index}
        snapshot_indices = np.array([int(i) for i in snapshot_indices 
                                     if int(i) not in existing_indices], dtype=int )
    else:
        output_particles = Particles(0)

    if len(snapshot_indices) == 0:
        if len(output_particles) > 0:
            output_particles = output_particles.sorted_by_attribute('index')
        print('File up to date')
        return output_particles

    # Determine chunk size
    if chunk_size is None:
        chunk_size = max(len(snapshot_indices) // (n_workers * 2), 100)
        chunk_size = min(chunk_size, 5000)

    # Divide indices into chunks
    chunks = [snapshot_indices[i:i + chunk_size]
              for i in range(0, len(snapshot_indices), chunk_size)]

    print(f"============== Mass Info ===============", flush=True)
    print(f"Simulation path: {snapshot_reader.path}", flush=True)
    print(f"Processing {len(snapshot_indices)} snapshots", flush=True)
    print(f"Workers: {n_workers}", flush=True)
    print(f"Chunks: {len(chunks)}", flush=True)
    print(f"========================================", flush=True)

    # Prepare arguments for each chunk
    args_list = [(chunk, snapshot_reader, save_directory) for chunk in chunks]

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
    output_particles = output_particles.sorted_by_attribute('index')
    write_set_to_file(output_particles, output_filename, format='hdf5',
                      close_file=True, overwrite_file=True,
                      compression=True, compression_opts=7)

    print(f"", flush=True)
    print(f"  Finished", flush=True)
    print(f"  File: {output_filename}", flush=True)
    print(f"  Processed snapshots: {total_particles}/{len(snapshot_indices)}", flush=True)

    return output_particles