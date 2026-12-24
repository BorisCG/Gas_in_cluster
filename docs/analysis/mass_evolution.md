# Analysis/tools/mass_evolution.py

Builds per-snapshot stellar mass-component histories and stores them in AMUSE
particle sets. It is the mass-evolution counterpart of
`tools/lagrangian_radius.py` and reads snapshots through `SnapshotReader`.

## Functions

- `store_mass_info_from_simulation(snapshot_reader, output_particles=None,
  snapshot_indices=None)`
  Computes mass components for the selected snapshots. Each star snapshot is
  loaded once and passed to `particle_properties.extract_mass_components`.
  Appends one particle per snapshot with attributes `index`, `M_tot`,
  `M_esc`, `M_BH`, `M_NSC`, `M_CMO` and `timestamp`.
- `save_mass_info_sequential(snapshot_reader, snapshot_indices=None,
  save_directory='')`
  Reads an existing `Mass_info.hdf5` if present, filters already stored
  snapshot indices, computes the pending snapshots, sorts by `index` and
  overwrites `Mass_info.hdf5`.
- `process_mass_chunk(args)`
  Internal worker for the parallel path. Receives `(chunk_indices,
  snapshot_reader, temp_directory)` and writes a temporary chunk HDF5 file.
- `parallel_mass_info(snapshot_reader, n_workers=8, save_directory='',
  chunk_size=None, snapshot_indices=None)`
  Loads any existing `Mass_info.hdf5`, filters out already stored indices,
  processes pending indices in parallel chunks and combines the results with
  the existing particle set.

`_normalize_snapshot_indices` expands `snapshot_indices=None` to all snapshot
indices and converts negative indices to positive list positions.

## Stored attributes and units

Each output particle stores:

- `index`: snapshot index (also `key` from `Particle(key=...)`).
- `M_tot`: total stellar mass in `MSun`.
- `M_esc`: escaped stellar mass in `MSun`.
- `M_BH`: mass of the most massive bound star in `MSun`.
- `M_NSC`: bound mass minus `M_BH`, in `MSun`.
- `M_CMO`: total bound mass, in `MSun`.
- `timestamp`: snapshot timestamp as an AMUSE quantity.

`M_BH + M_NSC = M_CMO`, and `M_CMO + M_esc = M_tot` when the escaped/unbound
partition is complete.

## Data flow

```text
SnapshotReader -> star snapshots
                      |
                      v
        tools.mass_evolution
        ├── store_mass_info_from_simulation
        ├── save_mass_info_sequential -> Mass_info.hdf5
        └── parallel_mass_info       -> Mass_info.hdf5
                      |
                      v
        plot_utils/mass_evolution_plotter.py
```

`plot_utils/mass_evolution_plotter.py` expects the attributes `M_tot`,
`M_esc`, `M_BH`, `M_NSC` and `M_CMO` in `Mass_info.hdf5`.

## Test results

Tested on `Simulation/Model_B_test/`:

```text
store_mass_info_from_simulation(indices=[2, 0, 1]):
  indices = [2, 0, 1]
  attributes = M_BH, M_CMO, M_NSC, M_esc, M_tot, index, key, timestamp
```

Sequential filtering and sorting:

```text
[0, 1, 2] then [4, 2, 3] -> [0, 1, 2, 3, 4]
evens [0, 2, 4] then odds [1, 3, 5] -> [0, 1, 2, 3, 4, 5]
negative index [-1] -> [2750]
```

Parallel filtering and sorting:

```text
[4, 2, 0, 1] -> [0, 1, 2, 4]
then [2, 3, 4, 5] -> [0, 1, 2, 3, 4, 5]
evens [0, 2, 4] then odds [1, 3, 5] -> [0, 1, 2, 3, 4, 5]
rerun with all indices existing -> sorted existing set [0,1,2,3,4,5]
```

## Remaining limitations

- The low-level `store_mass_info_from_simulation` does not itself filter
  indices already present in `output_particles`; this is done by the save
  wrappers.
- `save_directory` must end with `/` because filenames are concatenated
  directly.
- `key` and `index` duplicate the snapshot identifier in each stored
  particle.
