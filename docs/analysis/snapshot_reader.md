# Analysis/snapshot/snapshot_reader.py

Snapshot access layer for the `Analysis/` package. `SnapshotReader` lists and
orders the HDF5 particle snapshots written by the simulation codes, reads
individual star or gas snapshots as AMUSE particle sets, and provides the
time-to-snapshot lookup used by analysis drivers.

## Place in the data flow

```text
Codes/ -> simulation directory
             ├── stars_<N>
             ├── gas_<N>
             └── sim_data/snapshot_info.csv
                         |
                         v
             Analysis/snapshot/snapshot_reader.py
                         |
        +----------------+----------------+
        v                v                v
      tools/         plot_utils/       scripts/
  (derived data)     (figures)     (analysis drivers)
```

The module is read-only: it reads simulation files but does not create
directories or write outputs.

## Public API

- `sort_files(directory_path, stars_prefix, gas_prefix)`
  Returns `(gas_files, stars_files)`, each filtered by prefix and sorted first
  alphabetically and then by filename length so that `gas_2` precedes
  `gas_10`.
- `SnapshotReader(path, stars_prefix, gas_prefix, r_scale, total_mass)`
  Builds the sorted filename lists and the AMUSE
  `nbody_system.nbody_to_si(total_mass, r_scale)` converter. Raises
  `ValueError` if both file lists are empty.
- `SnapshotReader.get_stars_snapshot(snapshot_index)`
  Reads `path + stars_filenames[snapshot_index]` with
  `read_set_from_file(..., compression_opts=7, close_file=True)`. If the
  particle set has an `id` attribute, it is assigned to `stars.index`.
- `SnapshotReader.get_gas_snapshot(snapshot_index)`
  Reads the corresponding gas snapshot. It does not reassign the particle
  index from `id`.
- `SnapshotReader.compute_core_properties(particles, n_neighbors=7)`
  Calls `particles.densitycentre_coreradius_coredens(self.converter,
  n_neighbors)` and returns `(core_center, core_radius, core_density)`
  converted to SI units.
- `SnapshotReader.get_snapshot_index_at_time(target_time)`
  Reads `sim_data/snapshot_info.csv`, converts the target time to years, and
  returns the `N_Snap` value of the first row with
  `time_nbody_yr >= target_time_yr` (or `Time_nbody_yr` if the lowercase
  column is absent). An exact time match therefore returns that snapshot. If
  no row is at or after the target, it takes the maximum snapshot number. If
  that number is beyond the star file list, it clamps to the last star
  snapshot and reads its timestamp. Prints the selected index and time.

## Files and units

- Reads `stars_*`, `gas_*`, and `sim_data/snapshot_info.csv`.
- Writes nothing.
- Particle properties and input scales are AMUSE quantities. The methods that
  convert through the converter return SI quantities.
- `path` must end with `/`: all file accesses concatenate `self.path` with a
  filename or subdirectory name.

## Known limitations and review notes

- File ordering uses filename length. This works for unpadded snapshot
  suffixes (`stars_2` before `stars_10`) but does not validate that the suffix
  is numeric or that a matching directory entry is a regular file.
- `get_snapshot_index_at_time` requires `N_Snap` and the N-body time column in
  `snapshot_info.csv`. It selects the first snapshot at or after the target
  time and assumes snapshot numbers map directly to list indices and that star
  snapshots exist.
- The constructor only reads the directory listing. Path concatenation still
  requires a trailing slash in `path`; switching to `os.path.join` would make
  this more robust but would change the current string handling.
- `compute_core_properties` relies on AMUSE's density-centre implementation,
  which requires the N-body converter because the particles are in SI units.
- `constants` is still imported in `snapshot_reader.py` although it is no
  longer used after removing the timescale methods.
