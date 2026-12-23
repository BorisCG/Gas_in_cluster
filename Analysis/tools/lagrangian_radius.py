"""Lagrangian radii from simulation snapshots.

This module computes Lagrangian radii from a density-weighted centre and
stores the results in AMUSE ``ParticleSet`` objects, one particle per
snapshot. It reads snapshots through a
:class:`~snapshot.snapshot_reader.SnapshotReader` instance and can write the
resulting particle set to HDF5.

Inputs
------
A ``SnapshotReader`` configured for one simulation, optional snapshot indices,
mass fractions, length unit, particle type (``'stars'``, ``'gas'`` or
``'all'``), and bound-only selection.

Outputs
-------
Particle sets with one particle per processed snapshot. Each particle stores
``index``, ``density_center_x/y/z``, ``density_center_vx/vy/vz``,
``timestamp`` and one ``Lrad_<percentage>`` attribute per requested mass
fraction.

Files read
----------
Simulation ``stars_<N>`` and ``gas_<N>`` snapshots through ``SnapshotReader``.

Files written
-------------
``LagrangianRadii_<particle_type>.hdf5`` or
``LagrangianRadii_Ligated_<particle_type>.hdf5`` in ``save_directory``.
Parallel processing also writes temporary chunk files in ``save_directory``.

Units
-----
Lagrangian radii are stored with ``length_unit`` (default ``pc``); density
centres use ``pc`` and centre velocities use ``km/s`` as returned by
:func:`tools.density_center.compute_density_center_velocity`. Timestamps are
AMUSE quantities.

Dependencies
------------
AMUSE (``read_set_from_file``, ``write_set_to_file``, units and particle
datamodel), ``numpy``, ``multiprocessing``, ``os``, ``SnapshotReader`` and
``density_center.compute_density_center_velocity``.

Known limitations
-----------------
The low-level :func:`store_lagrangian_radii_from_simulation` does not filter
indices already present in ``output_particles``; the sequential and parallel
save functions do that filtering against the existing output file. The save
functions expect ``save_directory`` to end with ``/`` because filenames are
concatenated directly. Both load the gas snapshot even when
``particle_type='stars'``. See ``docs/analysis/lagrangian_radius.md`` for
details.
"""

# Amuse libraries
from amuse.io import read_set_from_file, write_set_to_file
from amuse.units import units
from amuse.datamodel import Particles, Particle

# Tools libraries
import numpy as np
import multiprocessing as mp
import os

from tools.density_center import compute_density_center_velocity


def compute_lagrangian_radii(x_coords, y_coords, z_coords, 
                             particle_masses, mass_fractions, center, length_unit):
    """Compute Lagrangian radii enclosing given mass fractions.

    Parameters
    ----------
    x_coords, y_coords, z_coords : array_like
        Particle coordinates.
    particle_masses : array_like
        Particle masses.
    mass_fractions : array_like
        Mass fractions at which to calculate Lagrangian radii, for example
        ``[0.1, 0.3, 0.5, 0.9]``.
    center : array_like
        Centre coordinates ``[x, y, z]`` from which distances are measured.
        In practice this is the density-weighted centre returned by
        :func:`tools.density_center.compute_density_center_velocity`.
    length_unit : amuse.units.unit
        Unit for the returned radii, for example ``units.pc``.

    Returns
    -------
    mass_fractions : array_like
        The input mass fractions.
    lagrangian_radii : amuse.units.quantity.Quantity
        Radii enclosing the requested mass fractions, with units
        ``length_unit``.

    Notes
    -----
    Particles are sorted by distance from ``center`` and the radius is the
    distance at the first particle where the cumulative mass fraction reaches
    the requested value. If a fraction is never reached, the code prints a
    message and uses the last (outermost) particle distance.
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


def store_lagrangian_radii_from_simulation(snapshot_reader,
                                           output_particles=None, snapshot_indices=None, k_neighbors=6,
                                           mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]), length_unit=units.pc,
                                           verbose=False, particle_type='stars', use_bound_only=False):
    """Compute and store Lagrangian radii for selected snapshots.

    This function processes snapshots sequentially, computes the density
    centre and its velocity and stores the Lagrangian radii in a particle set.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader configured for the simulation. Star and gas prefixes, path and
        mass/length scales are taken from the reader.
    output_particles : amuse.datamodel.particles.ParticleSet, optional
        Existing particle set to append results to. If ``None``, a new empty
        set is created. Default is ``None``.
    snapshot_indices : array_like, optional
        Snapshot indices to process. Negative indices count from the end. If
        ``None``, all available star snapshots are processed. Default is
        ``None``.
    k_neighbors : int, optional
        Neighbour order passed to the density-centre calculation. Default is 6.
    mass_fractions : array_like, optional
        Mass fractions at which to calculate Lagrangian radii. Default is
        ``[0.1, 0.3, 0.5, 0.9]``.
    length_unit : amuse.units.unit, optional
        Unit for Lagrangian radii output. Default is ``units.pc``.
    verbose : bool, optional
        If ``True``, print a message when a new particle set is created.
        Default is ``False``.
    particle_type : str, optional
        Particles used for the radii: ``'stars'``, ``'gas'`` or ``'all'``.
        Default is ``'stars'``.
    use_bound_only : bool, optional
        If ``True``, filter stars to ``escaped == False`` before selecting
        particles and computing the centre. Default is ``False``.

    Returns
    -------
    amuse.datamodel.particles.ParticleSet
        Particle set with one particle per processed snapshot. Attributes:
        ``index``, ``density_center_x/y/z``, ``density_center_vx/vy/vz``,
        ``timestamp`` and ``Lrad_<percentage>`` for each requested mass
        fraction.

    Notes
    -----
    The star and gas snapshots are both loaded for every processed index,
    even when ``particle_type == 'stars'``. The density centre is always
    computed from the (optionally bound-filtered) star particles. This
    low-level function does not filter indices already present in
    ``output_particles``; passing an already processed index adds another
    particle. The save wrappers perform that filtering against the output
    file before calling this function.
    """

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
        density_center, center_velocity = compute_density_center_velocity(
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
        new_particle.density_center_x, new_particle.density_center_y, new_particle.density_center_z = density_center
        new_particle.density_center_vx, new_particle.density_center_vy, new_particle.density_center_vz = center_velocity
        new_particle.timestamp = stars.get_timestamp()

        # Add Lagrangian radii as attributes
        for mass_fraction, lag_radius in zip(mass_fractions, lagrangian_radii):
            attribute_name = f'Lrad_{int(100 * mass_fraction)}'
            setattr(new_particle, attribute_name, lag_radius)

        output_particles.add_particle(new_particle)

    return output_particles


def save_lagrangian_radii_sequential(snapshot_reader, k_neighbors=6,
                                     mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]), 
                                     length_unit=units.pc, save_directory='', particle_type='stars', 
                                     use_bound_only=False, snapshot_indices=None):
    """Compute Lagrangian radii sequentially and save them to HDF5.

    This wrapper calls :func:`store_lagrangian_radii_from_simulation` and
    writes the returned particle set to a file whose name includes the
    particle type and bound-only flag. If the output file already exists, its
    particles are loaded and indices already present are skipped.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader configured for the simulation.
    k_neighbors : int, optional
        Neighbour order for the density-centre calculation. Default is 6.
    mass_fractions : array_like, optional
        Mass fractions at which to calculate Lagrangian radii. Default is
        ``[0.1, 0.3, 0.5, 0.9]``.
    length_unit : amuse.units.unit, optional
        Unit for Lagrangian radii output. Default is ``units.pc``.
    save_directory : str, optional
        Directory where the output file will be saved. It should end with
        ``/`` because the filename is concatenated directly. Default is the
        current directory.
    particle_type : str, optional
        Particles used for the radii: ``'stars'``, ``'gas'`` or ``'all'``.
        Default is ``'stars'``.
    use_bound_only : bool, optional
        If ``True``, only bound stars are used and the output filename gets
        the ``Ligated_`` suffix. Default is ``False``.
    snapshot_indices : array_like, optional
        Snapshot indices to process. If ``None``, all star snapshots are
        processed. Default is ``None``.

    Returns
    -------
    amuse.datamodel.particles.ParticleSet
        Particle set containing the computed Lagrangian radii, sorted by
        ``index``.

    Notes
    -----
    Existing indices in the output HDF5 file are filtered out before
    processing. The combined particle set is sorted by ``index`` and the
    output file is overwritten. Indices are compared after conversion to
    ``int``; negative indices are not normalized before this comparison.
    """

    if snapshot_indices is None:
        snapshot_indices = np.arange(0, len(snapshot_reader.stars_filenames))

    # Construct filename
    if use_bound_only:
        output_filename = f'{save_directory}LagrangianRadii_Ligated_{particle_type}.hdf5'
    else:
        output_filename = f'{save_directory}LagrangianRadii_{particle_type}.hdf5'

    # Load existing output and keep only indices not already processed
    if os.path.exists(output_filename):
        output_particles = read_set_from_file(output_filename, format='hdf5')
        index_out = output_particles.index
        snapshot_indices = np.array([int(i) for i in snapshot_indices if int(i) not in index_out])
    
    else:
        output_particles = Particles(0)

    # Compute Lagrangian radii
    results_particles = store_lagrangian_radii_from_simulation(
        snapshot_reader,
        output_particles=output_particles,
        snapshot_indices=snapshot_indices,
        k_neighbors=k_neighbors,
        mass_fractions=mass_fractions,
        length_unit=length_unit,
        particle_type=particle_type,
        use_bound_only=use_bound_only
        )
    
    # Sort by snapshot index before writing the output file
    results_particles = results_particles.sorted_by_attribute('index')
    write_set_to_file(results_particles, output_filename, format='hdf5', close_file=True,
                      overwrite_file=True, compression=True, compression_opts=7)

    print(f'File saved as {output_filename}')

    return results_particles


def process_snapshot_chunk(args):
    """Compute one chunk of Lagrangian radii for parallel processing.

    Parameters
    ----------
    args : tuple
        Tuple containing, in order:
        ``chunk_indices``, ``snapshot_reader``, ``k_neighbors``,
        ``mass_fractions``, ``length_unit``, ``temp_directory``,
        ``particle_type`` and ``use_bound_only``. ``temp_directory`` is the
        directory in which the chunk HDF5 file is written (currently the
        ``save_directory`` argument from :func:`parallel_lagrangian_radii`).
        ``snapshot_reader`` is a
        :class:`~snapshot.snapshot_reader.SnapshotReader` instance.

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
    (chunk_indices, snaps_reader, k_neighbors, mass_fractions, length_unit,
     temp_directory, particle_type, use_bound_only) = args

    # Create temporary file name for this chunk
    chunk_id = f"{chunk_indices[0]}_{chunk_indices[-1]}"
    temp_file_path = f"{temp_directory}/lagrangian_radii_chunk_{chunk_id}.hdf5"

    print(f"  Processing chunk {chunk_indices[0]}-{chunk_indices[-1]}...", flush=True)

    # Compute Lagrangian radii for this chunk
    result_set = store_lagrangian_radii_from_simulation(
        snapshot_reader=snaps_reader,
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


def parallel_lagrangian_radii(snapshot_reader,
                              n_workers=8, k_neighbors=6,
                              mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]),
                              length_unit=units.pc, save_directory='',
                              chunk_size=None, particle_type='stars', use_bound_only=False,
                              snapshot_indices=None):
    """Compute Lagrangian radii in parallel chunks and save one HDF5 file.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader configured for the simulation.
    n_workers : int, optional
        Number of worker processes. Default is 8.
    k_neighbors : int, optional
        Neighbour order for density-centre calculation. Default is 6.
    mass_fractions : array_like, optional
        Mass fractions at which to calculate Lagrangian radii. Default is
        ``[0.1, 0.3, 0.5, 0.9]``.
    length_unit : amuse.units.unit, optional
        Unit for Lagrangian radii output. Default is ``units.pc``.
    save_directory : str, optional
        Directory where chunk and final HDF5 files are written. It should end
        with ``/`` because filenames are concatenated directly. Default is the
        current directory.
    chunk_size : int, optional
        Number of snapshots per chunk. If ``None``, automatically determined
        from ``n_workers`` and the number of snapshots, with limits 100 and
        5000. Default is ``None``.
    particle_type : str, optional
        Particles used for the radii: ``'stars'``, ``'gas'`` or ``'all'``.
        Default is ``'stars'``.
    use_bound_only : bool, optional
        If ``True``, only bound stars are used and the output filename gets
        the ``Ligated_`` suffix. Default is ``False``.
    snapshot_indices : array_like, optional
        Snapshot indices to process. If ``None``, all available star snapshots
        are processed. Default is ``None``.

    Returns
    -------
    amuse.datamodel.particles.ParticleSet
        Combined particle set with the computed Lagrangian radii.

    Notes
    -----
    If the output file already exists, its particle set is loaded and the
    requested ``snapshot_indices`` are filtered so that indices already
    stored are skipped. Newly computed chunks are combined with the existing
    set, sorted by ``index`` and written back to the output file. If no
    pending indices remain and the existing set has at least as many rows as
    the requested snapshots, the existing set is returned without rewriting.
    If no chunk succeeds and that condition is not met, a ``RuntimeError`` is
    raised. Existing indices are compared as integers; negative indices are
    not normalized before this comparison.
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_directory, exist_ok=True)

    # Determine indices to process
    if snapshot_indices is None:
        snapshot_indices = np.arange(0, len(snapshot_reader.stars_filenames))

    # Construct output filename
    if use_bound_only:
        output_filename = f'{save_directory}LagrangianRadii_Ligated_{particle_type}.hdf5'
    else:
        output_filename = f'{save_directory}LagrangianRadii_{particle_type}.hdf5'

    # Load existing output and keep only indices not already processed
    if os.path.exists(output_filename):
        output_particles = read_set_from_file(output_filename, format='hdf5')

        index_out = output_particles.index
        snapshot_indices = np.array([int(i) for i in snapshot_indices if int(i) not in index_out])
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
    print(f"Simulation path: {snapshot_reader.path}", flush=True)
    print(f"Processing {len(snapshot_indices)} snapshots", flush=True)
    print(f"Workers: {n_workers}", flush=True)
    print(f"Chunks: {len(chunks)}", flush=True)
    print(f"========================================", flush=True)

    # Prepare arguments for each chunk
    args_list = []
    for chunk in chunks:
        args_list.append((
            chunk, snapshot_reader, k_neighbors, mass_fractions,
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
        if len(output_particles) >= len(snapshot_indices):
            return output_particles
        else:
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

    # Sort combined results by snapshot index before writing
    output_particles = output_particles.sorted_by_attribute('index')
    write_set_to_file(output_particles, output_filename, format='hdf5',
                      close_file=True, overwrite_file=True,
                      compression=True, compression_opts=7)

    print(f"", flush=True)
    print(f"  Finished", flush=True)
    print(f"  File: {output_filename}", flush=True)
    print(f"  Processed snapshots: {total_particles}/{len(snapshot_indices)}", flush=True)

    return output_particles
