# Analysis/tools/density_center.py

Computational module for the density-weighted centre and velocity of a
particle distribution. It is consumed by the Lagrangian-radius and profile
analysis code and performs no snapshot or file I/O.

## Functions

- `get_kth_nearest_distance(x_coords, y_coords, z_coords, k_neighbors=7)`
  Builds a `scipy.spatial.cKDTree` from the coordinates and returns the
  distance to the k-th nearest neighbour other than the particle itself for
  each particle. Inputs must be numeric arrays in a common length unit; the
  output is a one-dimensional numeric array in that unit.
- `compute_density_center_velocity(x_coords, y_coords, z_coords,
  vx_coords, vy_coords, vz_coords, particle_masses, k_neighbors=6,
  unit=None)`
  Computes the inverse distance-cubed weighted centre and the mass- and
  density-weighted centre velocity. With `unit=None` the inputs and outputs
  are raw numeric arrays. With an AMUSE unit, coordinates, velocities and
  masses are AMUSE quantities; the centre carries the requested coordinate
  unit and the velocity is returned in `km/s`.

## Place in the data flow

```text
SnapshotReader -> star/gas ParticleSet
                      |
                      v
          density_center.compute_density_center_velocity
                      |
          +-----------+-----------+
          v                       v
  lagrangian_radius       profile / profile calculations
```

`tools/lagrangian_radius.py` uses the returned centre both for the Lagrangian
radii and for the `denscent_x/y/z` and `denscent_vx/vy/vz` attributes stored
in its output particle set.

## Known issues and limitations

- `SnapshotReader`, `Particles` and `Particle` are still imported in
  `density_center.py` but are unused after removing the former storage
  function; `ruff` reports them as `F401`.
- Existing callers still use the previous function name
  `compute_density_center_with_velocity`:
  `tools/lagrangian_radius.py`, `tools/hdf5_loader.py` and
  `correct_escaped.py`. The current function is named
  `compute_density_center_velocity`.
- `tools/profile_calculator.py` still imports the removed
  `compute_density_center` function and calls it four times.
- The function assumes at least `k_neighbors + 1` particles so that the
  requested neighbour column exists; it does not validate this condition.
- In unit-aware mode the velocity array is initialized in `km/s`, so the
  returned velocity is converted to `km/s` by AMUSE regardless of the input
  velocity unit.
