# Analysis/tools/snapshot_processing.py

Utilities for evaluating a caller-supplied analysis function over a sequence
of snapshot indices, optionally in parallel chunks.

## Functions

- `_normalize_snapshot_indices(snapshot_reader, snapshot_indices)`
  Converts `None` to all snapshot indices, converts negative indices to
  positive positions using `len(snapshot_reader.stars_filenames)`, removes
  duplicates via `np.unique`, and returns a sorted NumPy integer array. It
  does not validate bounds.
- `_apply_analysis_at_index(args)`
  Internal worker. Receives `(snapshot_index, analysis_function,
  function_kwargs)`, copies the kwargs dictionary, adds
  `index=int(snapshot_index)`, and calls `analysis_function(**kwargs)`.
- `apply_function_to_snapshots(snapshot_reader, snapshot_indices,
  analysis_function, function_kwargs=None, use_parallel=False, n_workers=1,
  chunk_size=10)`
  Normalizes and sorts the requested indices, runs the analysis function on
  each snapshot, and returns `(values_matrix, timestamps)` in ascending
  snapshot-index order.

## Callback contract

The callback is called as:

```python
analysis_function(index=snapshot_index, **function_kwargs)
```

It must return `(values, timestamp)`. The runner adds `index` automatically
and overwrites any pre-existing `index` key in `function_kwargs`. If the
callback needs the `SnapshotReader`, it must be passed explicitly, for
example:

```python
function_kwargs = {'snapshot_reader': reader, 'mass_fractions': [0.1, 0.5]}
```

The return values are combined as follows:

- scalar per snapshot -> 1D NumPy array;
- array per snapshot -> 2D array with one column per snapshot;
- timestamps -> AMUSE quantity array if the callback returns quantities,
  otherwise a plain NumPy array.

## Ordering

The normalized indices are sorted in ascending order before processing.
Both sequential and parallel paths therefore return results sorted by
`index`, and `values_matrix` columns are aligned with `timestamps`.

The parallel path uses `Pool.map` for each chunk, which preserves order within
the chunk; chunks are then concatenated in order. Callbacks must be picklable
in parallel mode (module-level functions, not lambdas or local closures).

## Test results

Tested on `Simulation/Model_B_test/` with simple functions returning the
snapshot index/timestamp, total mass, and centre of mass:

```text
indices [4, 0, 2, 1]
-> values [0, 1, 2, 4]
-> times  [0, 35.4188, 68.7542, 135.4249] yr

indices [4, 2, 0]
-> values [0, 2, 4]
-> times  [0, 68.7542, 135.4249] yr

indices [-1, -3]
-> values [2748, 2750]
-> times  [91609.7595, 91676.4302] yr

centre of mass for [4, 0, 2]:
-> values shape (3, 3): 3 Cartesian components x 3 sorted snapshots
-> times [0, 68.7542, 135.4249] yr

parallel with n_workers=2, chunk_size=2, indices [4, 0, 2, 1]:
-> values [0, 1, 2, 4]
-> times  [0, 35.4188, 68.7542, 135.4249] yr
```

A lambda callback works in sequential mode but fails in parallel:

```text
PicklingError: Can't pickle <function <lambda> ...>
```

## Notes and limitations

- The runner does not read snapshots itself; the callback must use the reader
  passed through `function_kwargs`.
- In parallel mode, callbacks and all objects in `function_kwargs` must be
  picklable.
- `n_workers` is clamped to at least 1; the function asserts `n_workers > 1`
  only when `use_parallel=True`.
- Empty `snapshot_indices` returns two empty NumPy arrays.
- `_normalize_snapshot_indices` is shared by `mass_evolution.py` and
  `lagrangian_radius.py`. Its leading underscore marks it as an internal
  helper, though it is imported by those modules.
- `velocity_plotter.py` was retired to `Analysis/legacy/`; it still references
  cumulative velocity functions that were removed with the legacy
  `velocity_analysis.py`. Active velocity plots live in
  `plot_utils/star_field_plotter.py`.
