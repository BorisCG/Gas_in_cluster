# Analysis/tools/particle_properties.py

Helpers for quantities derived from an AMUSE `ParticleSet` that has already
been loaded by `SnapshotReader` or another caller. The module performs no
file I/O and therefore lets several properties be computed from the same
in-memory snapshot.

## Functions

- `velocity_dispersion(star_particles)`
  Computes the three-dimensional velocity dispersion from `vx`, `vy` and
  `vz`, subtracting the component-wise means before averaging the squared
  centred velocity magnitude. Returns an AMUSE quantity with the velocity
  units of the particle set.
- `get_black_hole_mass(star_particles)`
  Selects particles with `escaped == False` and returns the maximum `mass`
  of that subset, treating the most massive bound particle as the black-hole
  candidate. The result carries the mass units of the particle set.
- `get_escaped_mass(star_particles)`
  Selects particles with `escaped == True` and returns their total mass in
  the particle set's mass units.

## Dependencies and assumptions

The particle set must provide `vx`, `vy`, `vz`, `mass` and `escaped` as
appropriate for the called function. Mass results are not converted to solar
masses automatically; conversion is performed by callers such as
`tools.statistics`.

`tools.mass_info.extract_mass_components` computes related mass quantities
(total, bound, escaped and central-object masses) and is a candidate for
sharing the same underlying selection logic in a later cleanup.
