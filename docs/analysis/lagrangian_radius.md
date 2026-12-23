# Analysis/tools/lagrangian_radius.py

Computes Lagrangian radii from simulation snapshots and stores the results in
AMUSE particle sets, one particle per processed snapshot.

## Functions

- `compute_lagrangian_radii(x_coords, y_coords, z_coords, particle_masses,
  mass_fractions, center, length_unit)`
  Sorts particles by distance from `center`, computes cumulative mass
  fractions and returns the radii enclosing the requested mass fractions. If a
  fraction is never reached, the code prints a message and uses the outermost
  particle distance.
- `store_lagrangian_radii_from_simulation(snapshot_reader,
  output_particles=None, snapshot_indices=None, k_neighbors=6,
  mass_fractions=..., length_unit=units.pc, verbose=False,
  particle_type='stars', use_bound_only=False)`
  Reads snapshots through `SnapshotReader`, computes the density centre and
  velocity, calculates the Lagrangian radii and appends one particle per
  processed snapshot to the output particle set.
- `save_lagrangian_radii_sequential(snapshot_reader, k_neighbors=6,
  mass_fractions=..., length_unit=units.pc, save_directory='',
  particle_type='stars', use_bound_only=False, snapshot_indices=None)`
  Reads the existing output file if present, filters out already stored
  snapshot indices, calls the store function and writes the sorted result to
  `LagrangianRadii_{particle_type}.hdf5`, or
  `LagrangianRadii_Ligated_{particle_type}.hdf5` when `use_bound_only=True`.
- `process_snapshot_chunk(args)`
  Internal worker for the parallel path. Computes and writes one chunk file.
- `parallel_lagrangian_radii(snapshot_reader, n_workers=8, k_neighbors=6,
  mass_fractions=..., length_unit=units.pc, save_directory='',
  chunk_size=None, particle_type='stars', use_bound_only=False,
  snapshot_indices=None)`
  Splits pending indices into chunks, processes them with a process pool,
  combines the chunk sets with any existing output, sorts the combined set by
  `index` and writes the final HDF5 file.

## Stored attributes and units

One particle is created per snapshot with:

- `index`: snapshot index (also present as `key` from `Particle(key=...)`).
- `density_center_x`, `density_center_y`, `density_center_z`: density-centre
  coordinates in `pc`.
- `density_center_vx`, `density_center_vy`, `density_center_vz`: centre
  velocity in `km/s`.
- `timestamp`: snapshot timestamp as an AMUSE quantity.
- `Lrad_<percentage>`: Lagrangian radii in `length_unit`, with the name
  obtained from `int(100 * mass_fraction)`.

The file name encodes the particle type and, for bound-only runs, the
`Ligated` suffix.

## Existing-file handling

Both save functions now:

1. Determine the requested indices (`all` snapshots if
   `snapshot_indices=None`).
2. Load the existing output HDF5 file when it exists.
3. Filter out indices already present in the file.
4. Compute only the pending indices.
5. Combine existing and new rows, sort by `index` and overwrite the output
   file.

`save_lagrangian_radii_sequential` performs this in the calling process;
`parallel_lagrangian_radii` processes pending indices in chunks and combines
the resulting temporary files before sorting and writing.

## Test results

Tested on `Simulation/Model_B_test/` with `mass_fractions=[0.1, 0.5]`:

- Sequential, requested order `[2, 0, 1]`:
  stored result was sorted as `[0, 1, 2]`.
- Sequential overlapping case `[0, 1, 2]` then `[2, 3, 4]`:
  final file contained `[0, 1, 2, 3, 4]` without duplicates.
- Sequential evens then odds `[0, 2, 4]` then `[1, 3, 5]`:
  final result was `[0, 1, 2, 3, 4, 5]`.
- Parallel overlapping case `[4, 2, 0, 1]` then `[2, 3, 4, 5]`:
  final result was `[0, 1, 2, 3, 4, 5]`.
- Parallel rerun with all requested indices already present:
  returned the existing sorted set without error.

Stored attributes verified from the test output:
`index`, `key`, `density_center_x/y/z`, `density_center_vx/vy/vz`,
`timestamp`, `Lrad_10`, `Lrad_50`.

## Remaining limitations

- The low-level `store_lagrangian_radii_from_simulation` does not itself
  filter indices already in `output_particles`; filtering belongs to the save
  wrappers.
- `save_directory` must end with `/` because filenames are concatenated
  directly.
- Both star and gas snapshots are loaded for every processed index even when
  `particle_type='stars'`.
- Existing indices are compared as integers without normalizing negative
  indices first; a negative index may not match its stored positive equivalent.
- `key` and `index` duplicate the snapshot identifier in the stored particle
  set.
- `Lrad_<percentage>` names use `int(100 * mass_fraction)`, which can truncate
  fractional values due to floating-point representation.
