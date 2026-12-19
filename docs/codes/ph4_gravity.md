# Codes/Ph4_Gravity.py

Standalone N-body simulation driver for a star cluster evolved with AMUSE
`ph4`. It generates a truncated Plummer model, runs the integration through
`Codes/Gravity.py` (which handles sticky-sphere collisions), detects escaping
stars, and writes HDF5 snapshots and CSV logs. It is executed as a script
(`if __name__ == "__main__"`) and is not imported by other Python modules in
this repository.

Dependencies: `Gravity` (`Codes/Gravity.py`), `core_center_vel`
(`Codes/core_center_vel.py`), AMUSE (`ph4`, `plummer`, units, io), numpy and
pandas. Local imports require the working directory `Codes/` (or `Codes/` on
`sys.path`). `sys.path.append('/home/bcuevas/')` is a legacy cluster path and
is harmless when absent.

## Particle sets and channels

There are two particle sets after setup:

- `self.stars_code.particles` (exposed as `Ph4Gravity.code_particles`): the
  particle set owned by PH4. It does not keep user attributes such as `index`
  or `escaped`.
- `self.stars_code.nbody_particles` = `local_bodies` (exposed as
  `Ph4Gravity.particles`): the local copy managed by `Gravity`. It carries
  `radius`, `index`, `escaped` and the PH4-derived attributes copied by
  `copy_all_attributes()` (`potential_in_code`, `timestep`).

Before `Gravity` exists, `Ph4Gravity.particles` returns `_initial_particles`
(created by `initialize_plummer_model` or read from a snapshot). After
`initialize_code` sets `self._initial_particles = None`, the initial set is
released and only the two sets above remain. `Gravity` owns the only two
channels: `channel_code_to_local` (code -> `local_bodies`) and
`channel_local_to_code` (`local_bodies` -> code). `Ph4Gravity` no longer
creates its own three channels.

`escaped` is a user attribute on the local particles; because PH4 has no
`escaped` attribute, code->local channel copies preserve the flag. If an old
snapshot lacks it, `initialize_code` creates `escaped = False` on the local
particles.

## Initial conditions and cutoffs

`initialize_plummer_model` calls:

```python
plummer.new_plummer_model(n_stars, convert_nbody=self.converter, do_scale=True,
                          radius_cutoff=3.35, mass_cutoff=0.95535)
```

In AMUSE (`amuse/ic/plummer.py`), `mass_cutoff` is reduced to
`min(mass_cutoff, fraction(radius_cutoff))`, with
`fraction(r) = rfrac**3 / (1 + rfrac**2)**1.5` and
`rfrac = r * 16 / (3*pi)`. For `radius_cutoff = 3.35`, `rfrac ≈ 5.687` and
`fraction ≈ 0.9553`, so both arguments select the same cutoff: the outer
~4.5 % of the infinite Plummer mass is discarded. Positions and velocities are
sampled uniformly in enclosed mass up to `mass_cutoff`; `do_scale=True`
rescales the truncated model to standard nbody virial units and
`convert_nbody=self.converter` maps it to SI with
`nbody_system.nbody_to_si(total_mass, r_scale)`.

Additional attributes: `radius = r_stars` (default `1 RSun`), `index = 1..N`,
`escaped = False`; the cluster is centred with `move_to_center()`. `stars_0`
is written with timestamp `0 yr`. Masses are equal and sum to `total_mass`;
the old explicit `mass = total_mass / n_stars` assignment was redundant and
removed.

## Code setup and evolution

`initialize_code` creates `ph4` (CPU or GPU) and calls `initialize_code()`
before setting parameters (PH4 resets parameters assigned before
initialization):

- `epsilon_squared = (0.05 RSun)**2`
- `force_sync = True`
- `timestep_parameter = 0.01`

It then constructs `Gravity(gravity_code=nbody_code, bodies=self.particles,
t_start=self.time_simulation, path=self.path)`: `Gravity` adds/commits the
particles and calls `code.set_time(t_start)`, so PH4 starts at the absolute
epoch. It also ensures `escaped` exists on the local particles, releases
`_initial_particles`, and stores `n_workers_nbody`.

`setup` either reads the highest-numbered `stars_<N>` snapshot
(`restart=True`, numeric suffix; requires `radius` and `index`; epoch from the
HDF5 timestamp) or calls `initialize_plummer_model`, then calls
`initialize_code`, runs `stars_code.channel_code_to_local.copy_all_attributes()`,
writes the `snapshot_info.csv` header if needed, and calls `print_stats()`.

### Absolute time convention

PH4 is always started at the absolute simulation time: `Gravity` receives
`t_start=self.time_simulation` and calls `code.set_time(t_start)` after
committing the particles. There is no separate epoch offset:
`stars_code.model_time` is absolute and is used directly in:

- the loop condition `model_time + snapshot_tol < t_end`;
- `evolve_model`, targeting `min(model_time + dt_output, t_end)`;
- `check_escaping` CSV `time_sim_yr`;
- `write_snap_info` (`Time_nbody_yr`);
- HDF5 snapshot timestamps.

Both `dt_output`, `dt_snapshot` and `t_end` are passed through
`converter.to_si(...).in_(units.yr)`, so physical time inputs (e.g.
`9000 | units.yr`) and nbody-time inputs both work. `snapshot_tol =
min(0.5 | units.yr, 1e-6 * dt_snapshot)` absorbs floating-point rounding in
both the loop condition and the snapshot test. After a `max_iter` restart,
`initialize_code` sets the new PH4 instance to the same absolute
`self.time_simulation`, so time continuity is preserved.

`restart_codes(t_now)` copies code particles to the local set
(`channel_code_to_local.copy()`), stops `Gravity`/PH4, and rebuilds it with
`initialize_code` (new Gravity instance, channels recreated inside it,
absolute time restored). It does not write a checkpoint file; `setup(
restart=True)` resumes from the last `stars_<N>` snapshot. The old `Gravity`
CSV handles are left for garbage collection and reopened in append mode by
the new instance (headers are not duplicated).

### Main loop

`evolve_model(t_end, dt_output, dt_snapshot, compression_level=7,
max_iter=200, conserve_escaped=True, save_snapshots=True)`:

1. prints configuration and the timestamped PH4 parameter dump;
2. computes `t_cross = sqrt((2*r_scale)**3/(G*total_mass))` and
   `t_relax = 0.1 * n_stars * t_cross / log(n_stars)`;
3. if the epoch is at most `25 * t_relax`, arms `first_check_escapers`;
   otherwise starts escape checks immediately and recovers the last
   `out_of_box_distance` from `escaping_info.csv`;
4. loops while `model_time + snapshot_tol < t_end`:
   - restarts codes (`restart_codes`) when `iterations >= max_iter`;
   - stops if a `STOP` file exists in the current working directory;
   - evolves to `min(model_time + dt_output, t_end)`, calls
     `synchronize_model()` when available, copies code->local through
     `channel_code_to_local`, updates `self.time_simulation`;
   - if `time_simulation >= 25 * t_relax`, sets the first `out_of_box_distance`
     when needed and calls `check_escaping`;
   - when `time_simulation + snapshot_tol > t_evolve`, increments `last_snap`,
     copies code->local, writes a `snapshot_info.csv` row and, only if
     `save_snapshots=True`, the HDF5 snapshot `stars_<last_snap>`, and
     advances `t_evolve += dt_snapshot`;
   - prints energies, timings and the absolute `Time Code`;
5. stops the code after the loop. A final snapshot is not forced at `t_end`.

## Escape detection (`check_escaping`)

The criterion follows the N-body6xx-like philosophy: a star is escaping if it
has positive total energy, moves away from the cluster, and its gravitational
influence on its nearest neighbour is negligible.

1. Work on bounded stars (`escaped == False`); require more than 3 particles.
2. Grow-only boundary:
   `out_of_box_distance = max(10 * virial_radius(bounded), previous)`. This is
   intentional: the cluster expands by relaxation, so a fixed initial-radius
   boundary would check stars inside the core; an ejected star eventually
   reaches 10 ``r_vir`` without significantly affecting its nearest neighbour.
3. Core frame: `core_cent, cm_velocity = core_center_corevel(bounded, k=7)`.
   `core_center_vel` weights positions by the inverse cube of the k-th
   nearest-neighbour distance and velocities by mass times that weight. This
   density weighting prevents distant stars from dragging the core centre
   (a plain center of mass can leave the core when a star is ejected).
4. Out-of-box candidates: `|position - core_cent| >= out_of_box_distance`.
5. Unbound: `0.5 * |velocity - cm_velocity|**2 > |potential_in_code|`.
   `potential_in_code` is PH4's softened specific potential of the star system.
6. Outward: `(position - core_cent) . (velocity - cm_velocity) > 0`.
7. Nearest-neighbour test over `self.particles` (intentional: the search is
   over the full local set, including escaped stars when conserved). For each
   candidate, compute the pair potential with the PH4 softening
   `stars_code.smoothing_eps2` and the pair internal kinetic energy in the
   pair center-of-mass frame. Mark escaped when `|Epot / Ekin| <= 0.01`: the
   star should not perturb its nearest neighbour (especially relevant for an
   ejected binary). The binary-neighbour refinement (retry with the next
   neighbour when the closest is in a binary) is not implemented; `Ekin == 0`
   is not guarded.
8. `conserve_escaped=True` only sets `escaped = True`; `False` removes the
   particle from the local set and synchronizes the code particle set.
   Escaped flags are never cleared (no re-entry treatment); deletion removes
   mass, momentum and potential without bookkeeping.

## Output files

All paths are under `<path>` (must end with `/`; append mode is intentional so
restarted runs keep their history):

| File | Content |
| --- | --- |
| `stars_0` | initial HDF5 snapshot (always written during setup) |
| `stars_<N>` | evolution HDF5 snapshots (`write_set_to_file`, compression, HDF5 timestamp = absolute `model_time`), written only with `save_snapshots=True` (default) |
| `sim_data/snapshot_info.csv` | `N_Snap,Time_nbody_yr,min_stars_tstep_yr,max_stars_tstep_yr,block_tsteps,sync_time_s,total_steps` |
| `sim_data/escaping_info.csv` | `N_snap,time_sim_yr,desc_pc,Index,mass_MSun,x_pc,y_pc,z_pc,vx [m/s],vy [m/s],vz [m/s],radius_RSun,Epot_code_specific [m**2*s**-2],Ek_core_specific [m**2*s**-2]` |
| `sim_data/Initial_parameters.txt` | timestamped PH4 parameter dump (appended at each `evolve_model` call) |
| `sim_data/collision_info.csv`, `sim_data/collision_energy_loss.csv` | written by `Gravity` |

With `save_snapshots=False` the code still increments `last_snap` and writes
the `snapshot_info.csv` row at each snapshot event, but skips the HDF5 file;
the initial `stars_0` is written during setup regardless.

`Epot_code_specific` logs the PH4 softened specific potential used in the
selection (`potential_in_code`, indexed as a scalar), and
`Ek_core_specific` logs `0.5 * |v - cm_velocity|**2` relative to the
density-weighted core velocity. `time_sim_yr` is absolute. Old snapshots
`stars_<N>` and CSV rows are not deleted on a fresh run in an existing
directory.

## Runtime checks (AMUSE 2023.4.1.dev0, PH4)

Verified with `debug` on 2026-12-15 using scratch output under `/tmp/opencode/`:

- `import Ph4_Gravity` and `--help` work from `Codes/`; `py_compile` passes.
  `ruff` reports one pre-existing F401 in `Gravity.py` (`particles` imported
  but unused).
- Absolute time with `max_iter=2`, 15 stars, 100 MSun, `dt_output = 0.001
  nbody`, `dt_snapshot = 0.002 nbody`, `t_end = 9000 yr`: 7 loops, 3
  restarts; `Time Code` was 1490.80, 2981.61, 4472.41, 5963.21, 7454.01,
  8944.82, 9000.0 yr (no reset to 0 at restarts); final model time exactly
  9000.0 yr, no overshoot; snapshots at 2981.61, 5963.21 and 8944.82 yr; no
  `restart_stars`; headers appear once per CSV; 15 particles / 100 MSun
  conserved; `_initial_particles` is `None` after setup.
- Restart from file (`restart=True` on the previous output directory):
  `last_snap = 3`, timestamp `8944.818 yr` read into `time_simulation` and
  PH4 `model_time`; further evolution continued at absolute times
  (10435.62, 11926.42, restart, 13417.23, 13944.82 yr) and wrote `stars_4`
  at `11926.424 yr`; no duplicate CSV headers.
- Channel copies (`channel_code_to_local`, `channel_local_to_code`):
  mass, position (`x,y,z`), velocity (`vx,vy,vz`) and radius are copied
  exactly in both directions (max difference `0.0` in printed precision).
  `escaped` survives code->local copies and `evolve_model`; setup's
  `copy_all_attributes()` brings `potential_in_code` and `timestep` onto
  local particles (code particles have `potential_in_code`, `timestep`,
  `radius` but not `escaped`/`index`).
- Escaping CSV with a forced escaping star: 14 fields, scalar
  `Epot_code_specific = -490221.4618` matching `potential_in_code` and
  `Ek_core_specific = 500014191250.0` matching `0.5*|v - v_core|^2`
  (no bracketed arrays).

## Known limitations

- **Escape diagnostics**: nearest-neighbour search over `self.particles`
  includes escaped stars when conserved; no `Ekin == 0` guard; binary retry
  not implemented; flags never cleared; deletion branch
  (`conserve_escaped=False`) removes mass/momentum without bookkeeping.
  The current deletion code uses `synchronize_to` on the full particle sets
  and should be tested explicitly after the switch to `local_bodies`.
- **`t_relax` and boundary**: `t_relax` uses initial `n_stars`, `total_mass`
  and `r_scale`; `out_of_box_distance` is monotone in the current bounded
  virial radius (10x), as intended. The `25 * t_relax` gate is active.
- **`potential_in_code`**: read after `synchronize_model()` and the
  code->local copy, so it corresponds to the synchronized state; PH4's
  softened potential includes its `_TINY_ = 2**-52` floor in nbody units
  (equivalent to `0.437 RSun**2` with the 1 pc converter), so values differ
  from an unsoftened Newtonian potential.
- **I/O quirks**: `STOP` is looked up in the current working directory, not
  `<path>`; `path_write` must end with `/` and is not validated; a fresh run
  in an existing directory keeps old CSV rows/snapshots (append is
  intentional); no final snapshot is forced at `t_end`; open file handles are
  not closed explicitly; `restart_codes` stops the old `Gravity` without
  closing its CSV handles (new instance reopens in append mode).
- **Diagnostics**: `print_parameters_nbody` appends a timestamped dump on
  every `evolve_model` call (duplicates across restarts); `print_stats` uses
  private `code._options['mode']`; `sys.path.append('/home/bcuevas/')` is a
  legacy cluster path.
- **Defaults**: `main` (`restart=True`, `t_end=5e5 yr`, `r_stars=4.7 RSun`,
  `conserve_escaped=False`), `Ph4Gravity` (`restart=False`, `r_stars=1 RSun`),
  `evolve_model` (`t_end=1e4 yr`, `conserve_escaped=True`) and CLI
  (`restart=0`, `conserve_escaped=0`, `t_end=1 Myr`, `r_stars=4.7 RSun`)
  differ. CLI restart/conserve flags are int 0/1 for bash convenience.
- **Plummer cutoffs**: 3.35 / 0.95535 are internally consistent (~95.5 % mass)
  but their motivation is not documented in the repository; they differ from
  AMUSE defaults (22.8 / 0.999).
