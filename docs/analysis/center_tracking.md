# Analysis/tools/center_tracking.py

Tracks three-dimensional stellar-cluster centres over a list of snapshots.

## Functions

- `_raw_center(stars, method, length_unit, k_neighbors=6)`
  Computes a raw centre for one loaded particle set using one of
  `com`, `bound_com` or `density_center`.
- `_smooth_centers(times, centers, smoothing_factor=None)`
  Smooths each coordinate with `scipy.interpolate.UnivariateSpline`. It
  expects times in increasing order; `compute_snapshot_centers` sorts the
  indices before calling it.
- `compute_snapshot_centers(snapshot_reader, snapshot_indices,
  method='density_center', k_neighbors=6, length_unit=units.pc,
  smooth=False, smoothing_factor=None)`
  Normalizes, deduplicates and sorts the requested indices, loads each
  snapshot once, computes raw centres and optionally smooths the trajectory.
  Returns a list of `(x, y, z)` coordinate tuples in `length_unit`, ordered
  by ascending snapshot index.

## Normalization behaviour

`compute_snapshot_centers` uses the shared
`tools.snapshot_processing._normalize_snapshot_indices` helper, which converts
negative indices, removes duplicates with `np.unique`, and returns sorted
indices. The final `np.sort` in `center_tracking.py` is therefore redundant
but harmless.

## Test results

Tested on `Simulation/Model_B_test/`:

```text
normalize [-1, -1, 0, 300, 0] -> [0, 300, 2750]
normalize unordered duplicates [300, 0, 100, 0] -> [0, 100, 300]

com, unsorted indices [300, 0, 200], smooth=True:
  3 finite 3D centres

density_center, unsorted indices [300, 0, 200], smooth=True:
  3 finite 3D centres

duplicate indices [0, 0, 100, 100], density_center, smooth=True:
  2 finite 3D centres

apply_function_to_snapshots with [100, 0, 100]:
  values [0.0, 100.0], sorted unique processing confirmed
```

## Parallel test results

Compared `use_parallel=False` against `use_parallel=True`, `n_workers=2`,
`chunk_size=2` for `indices=[0, 100, 200, 300]`:

```text
com:            serial/parallel max difference = 0.0
bound_com:      serial/parallel max difference = 0.0
density_center: serial/parallel max difference = 0.0

smooth=True, smoothing_factor=1e-4:
  all values finite
  serial/parallel max difference = 0.0

unordered duplicates [300, 0, 100, 0] with smoothing:
  com: 3 finite centers
  density_center: 3 finite centers

empty snapshot_indices -> []
length_unit=units.AU -> correct conversion
```

Parallelization works because `SnapshotReader` is picklable in this
environment and `pool.map` preserves the order of the normalized indices.
The spline smoothing is applied after collecting all raw centers, in the
main process.

## Notes

- Smoothing uses `UnivariateSpline`; with very few points or the default
  smoothing factor the result can be nearly identical to the raw centres.
  Use more snapshots or an explicit `smoothing_factor` for stronger
  smoothing.
- The returned centres are in the requested `length_unit` and are ordered by
  ascending snapshot index, not by the original input order.
