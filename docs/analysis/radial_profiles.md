# Analysis/tools/radial_profiles.py

Radial density estimators operating on an AMUSE `ParticleSet` and a
per-particle quantity array.

## Functions

- `radial_density_profile(particles, quantity, n_particles=10,
  use_center_of_mass=False)`
  Sorts particles by radius, groups them into equal-number bins, and returns
  the mean particle radius and `sum(quantity) / shell_volume` for each bin.
  The current code requires `n_particles >= 3`; a trailing partial bin is
  included.
- `radial_mass_density_profile(particles, quantity, mass_fraction=0.01,
  use_center_of_mass=False)`
  Builds equal-cumulative-mass bins using
  `num_bins = round(1 / mass_fraction)`. Particles are assigned by the
  midpoint of their cumulative-mass interval, and the function returns the
  mean radius and `sum(quantity) / shell_volume` for each non-empty bin.

The centre is either `particles.center_of_mass()` or the density-weighted
centre from `tools.density_center.compute_density_center_velocity`. Radial
positions carry the particle length unit; densities carry
`quantity unit / length**3`. Both functions use AMUSE quantities and NumPy
arrays.

The shell boundaries are the previous particle radius (zero for the first
bin) and the largest radius in the current bin:

```text
shell_volume = 4*pi/3 * (r_outer**3 - r_inner**3)
```

## Test results

With 100 equal-mass particles in symmetric pairs at radii 1 to 50 pc:

```text
radial_density_profile(n_particles=10):
  10 bins
  radial positions: [1.8, 4.2, ..., 24.2] pc

radial_density_profile(n_particles=3):
  34 bins:
  33 bins of 3 particles plus a trailing 1-particle bin

radial_density_profile(n_particles=2):
  ValueError: n_particles must be at least 3

radial_mass_density_profile(mass_fraction=0.1):
  10 bins
  first radial positions: [1.8, 4.2, 6.8] pc
  final radial position: 24.2 pc
```

The last-bin override from the earlier implementation was removed. The
midpoint cumulative-mass assignment now distributes equal-mass particles
evenly across the mass bins.

## Zero-volume shells

`radial_density_profile` and `radial_mass_density_profile` both protect
against zero shell thickness (`outer_radius <= inner_radius`) before division:

- The bin is retained in the output arrays.
- Both `radial_positions` and `density_profile` are set to `NaN` for that
  bin.
- No division by zero is performed.

In `radial_mass_density_profile`, the zero-thickness bin also increments
`valid_bins` so the `NaN` row is preserved, while leaving `inner_radius`
unchanged. Tests with repeated particle radii confirmed the protected bins
are stored as `NaN`:

```text
radial_density_profile(n_particles=3): 34 bins, 9 NaN densities
radial_mass_density_profile(mass_fraction=0.02): 50 bins, 25 NaN densities
```

For non-degenerate radii (`mass_fraction=0.1`), all 10 bins are finite and
the final radial position is `24.2 pc`.

## Other notes

- `radial_density_profile` rejects `n_particles < 3`; if that restriction is
  removed, validate `n_particles >= 1` instead.
- `radial_mass_density_profile` rejects `mass_fraction` smaller than or equal
  to the most massive particle's mass fraction.
- For mass fractions whose reciprocal is not an integer (for example
  `0.03`), `round(1 / mass_fraction)` bins are created and the edge spacing is
  near, but not exactly, `mass_fraction`.
- `radial_mass_density_profile` sums `quantity` without mass weighting beyond
  the mass-bin assignment; this is appropriate for additive quantities such
  as mass or energy.
