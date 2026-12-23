# Analysis/tools/statistics.py

Combines the mass-scale calculations from `tools.mass_scales` with the
particle properties from `tools.particle_properties` to produce per-snapshot
mass components and multi-snapshot statistics.

## Functions

- `get_mass_components(snapshot, target_time)`
  Reads the star snapshot at the first index at or after `target_time`,
  computes BH and escaped masses, and returns
  `(bh_mass, escaped_mass, nsc_mass, bh_efficiency, timestamp)`. Here
  `nsc_mass = snapshot.total_mass - escaped_mass - bh_mass` and
  `bh_efficiency = 1 / (1 + nsc_mass / bh_mass)`. Masses are returned in
  `MSun` and the timestamp in `yr`.
- `get_collision_relaxation_mass_scales(snapshot, gas_fraction, target_time)`
  Takes the virial radius from `snapshot.r_scale` and the representative
  stellar mass and radius from the minimum values in star snapshot 0. Returns
  `(M_coll, M_relax)` from the corrected critical-mass and relaxation-mass
  functions.
- `compute_models_statistics(snapshot_list, labels_list, gas_fraction_list,
  target_time)`
  Traverses the three input lists with `zip` and returns six dictionaries keyed
  by label: critical masses, relaxation masses, BH efficiencies, BH masses,
  escaped masses and timestamps. The caller supplies already-built
  `SnapshotReader` instances, so the function is independent of model-specific
  directory dictionaries.

## Known limitations

- `get_mass_components` uses `snapshot.total_mass`, the mass scale stored by
  the reader's constructor, as the reference total mass. This is not
  recomputed from the selected snapshot.
- `compute_models_statistics` keys results directly by label, so labels must
  be unique for every snapshot; duplicate labels overwrite earlier results.
- The three input lists are not validated for equal lengths; `zip` silently
  stops at the shortest list.
