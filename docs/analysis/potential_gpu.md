# Analysis/tools/potential_gpu.py

CuPy validation utility for GPU pair calculations. It is kept as a usage
example for CuPy and to check gravitational potential/force calculations
against AMUSE/PH4. It is not part of the coupled bridge.

## Functions

- `_calculate_num_iterations(total_elements, block_size)`
  Returns the ceiling of `total_elements / block_size`.
- `compute_nearest_neighbor_distances_gpu(particles, block_size,
  length_unit)`
  Computes pairwise distances in blocks on the GPU, excludes self-distances
  and returns the nearest-neighbour distance per particle in `length_unit`.
- `compute_potential_gpu(particles, block_size, softening_length)`
  Computes the specific gravitational potential per particle with Plummer
  softening:
  `-G * sum_j m_j / sqrt(r_ij^2 + epsilon^2)` excluding `j = i`. Returns an
  AMUSE quantity in `m**2/s**2`.
- `compute_force_gpu(particles, block_size, softening_length)`
  Computes the acceleration vector on the GPU using softened inverse-cube
  distances, takes its norm and multiplies by the particle mass. Returns the
  scalar force magnitude in `kg*m/s**2` (newtons).

All internal CuPy arrays use `float64` to avoid float32 underflow at SI-scale
separations in metres.

## Test results

Tested with 5 particles in `pc` and `MSun`, `epsilon = 0.01 pc`,
`block_size = 2`:

```text
_calculate_num_iterations(5, 2) = 3

nearest-neighbour GPU: [1.0, 1.0, 2.0, 1.5, 1.5] pc
nearest-neighbour ref: [1.0, 1.0, 2.0, 1.5, 1.5] pc
max abs difference: 0.0 pc

potential GPU vs PH4:
  max abs difference: 1.455e-10 m^2/s^2
  max relative difference: 4.25e-15

potential GPU vs analytic:
  agrees to float64 precision

force GPU: [7.044444e17, 1.188230e18, 1.548429e18, 2.035003e18, 2.263833e18] kg m/s^2
force reference: same
max relative error: 1.26e-16
```

The PH4 comparison used `Ph4(converter, mode='cpu')` with the same
`epsilon_squared` and particles in SI units. PH4's `potential_in_code` matches
the GPU result and the analytic specific potential.

## Notes and limitations

- CuPy and a working CUDA device are required at import time.
- `block_size` is not validated; it must be a positive integer.
- The functions print progress to stdout.
- In `compute_nearest_neighbor_distances_gpu`, the printed
  `Total blocks: num_particles // block_size` is not the ceiling used by the
  actual loop when the division is not exact; only the printed count differs.
- A single particle produces an infinite nearest-neighbour distance because
  there is no other particle to compare against.
- `compute_force_gpu` returns force magnitude, not acceleration or a force
  vector.
