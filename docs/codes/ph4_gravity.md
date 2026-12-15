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
`convert_nbody=self.converter` maps it to SI using
`nbody_system.nbody_to_si(total_mass, r_scale)`.

Additional particle attributes: `radius = r_stars` (default `1 RSun`),
`index = 1..N`, `escaped = False`; the cluster is centred with
`move_to_center()`. `stars_0` is written with timestamp `0 yr`. Masses are
equal and sum to `total_mass`, so the old explicit
`mass = total_mass / n_stars` assignment was redundant and removed.

## Code setup and evolution

`initialize_code` creates `ph4` (CPU or GPU) and calls `initialize_code()`
*before* setting parameters (PH4 resets parameters assigned before
initialization):

- `epsilon_squared = (0.05 RSun)**2`
- `force_sync = True`
- `timestep_parameter = 0.01`

It then constructs `Gravity(gravity_code=nbody_code, bodies=self.particles,
t_start=self.time_simulation, path=self.path)`, which adds and commits the
particles and enables collision detection.

`setup` either reads the last `stars_<N>` snapshot (`restart=True`) or calls
`initialize_plummer_model`, then calls `initialize_code`, creates three
channels (`proto_stars -> gravity`, `proto_stars -> local_bodies`,
`gravity -> proto_stars` with `copy_all_attributes()`), writes the
`snapshot_info.csv` header, and prints `print_stats()`.

`evolve_model(t_end, dt_output, dt_snapshot, compression_level=7,
max_iter=200, conserve_escaped=True)` runs the main loop:

1. optional code restart when `iterations >= max_iter` (`restart_codes`);
2. stop if a `STOP` file exists in the current working directory;
3. `Gravity.evolve_model(t_now + dt_output)`, channel copy, and
   `synchronize_model()` when available;
4. `check_escaping` when `t_start + t_now >= 25 * t_relax`;
5. snapshot `stars_<last_snap>` and `snapshot_info.csv` row when
   `model_time >= t_evolve`;
6. update `time_simulation`, print energies/timings, increment `iterations`.

`t_relax` is computed from `t_cross = sqrt((2*r_scale)**3/(G*total_mass))` as
`0.1 * n_stars * t_cross / log(n_stars)`. The factor 25 is deliberate: core
collapse typically occurs around 20-25 relaxation times, so escape checks are
delayed to avoid flagging stars during that phase.

`main` and `new_option_parser` provide the CLI: `--path`, `--Restart`,
`--ConserveEscaped`, `--mode_nbody`, `--n_workers`, `--iter_restart`,
`--random_seed`, `--Mtot` [MSun], `--rscale` [pc], `--tend` [Myr],
`--dt_output` / `--dt_snap` [nbody time], `--Nstars`, `--rstars` [RSun].
Defaults differ between entry points: `main` has `restart=True`,
`t_end=5e5 yr`, `r_stars=4.7 RSun`, `conserve_escaped=False`; `Ph4Gravity` has
`restart=False`, `r_stars=1 RSun`; `evolve_model` has `t_end=1e4 yr`,
`conserve_escaped=True`; the CLI defaults are `restart=0`,
`conserve_escaped=0`, `t_end=1 Myr`, `r_stars=4.7 RSun`. `main` seeds the
global NumPy RNG.

## Escape detection (`check_escaping`)

The criterion follows the N-body6xx-like philosophy: a star is escaping if it
has positive total energy, it is moving away from the cluster, and its
gravitational influence on its nearest neighbour is negligible.

1. Use only bounded stars (`escaped == False`); require more than 3 particles.
2. Grow-only boundary:
   `out_of_box_distance = max(10 * virial_radius(bounded), previous)`.
3. Core frame: `core_cent, core_velocity = core_center_corevel(bounded, k=7)`.
   `core_center_vel` weights positions by the inverse cube of the k-th
   nearest-neighbour distance and velocities by mass times that weight. This
   density weighting keeps distant stars from dragging the core centre (a
   plain center of mass can leave the core when a star is ejected).
4. Out-of-box candidates: `|position - core_cent| >= out_of_box_distance`.
5. Unbound: `0.5 * |velocity - core_velocity|**2 > |potential_in_code|`.
   `potential_in_code` is PH4's softened specific potential of the full star
   system (negative).
6. Outward: `(position - core_cent) . (velocity - core_velocity) > 0`.
7. Nearest-neighbour test: for each candidate, find its nearest neighbour in
   `self.particles`, build the pair, compute
   `Epot = two_particles.potential_energy(stars_code.smoothing_eps2)` (PH4
   softening) and the pair internal kinetic energy in the pair center-of-mass
   frame. Mark escaped when `|Epot / Ekin| <= 0.01`, meaning the pair is
   unbound enough that removing the candidate should not affect the
   neighbour. This is especially relevant for an ejected binary.
8. With `conserve_escaped=True` the star is only flagged (`escaped = True`);
   with `False` it is removed from `self.particles`, `nbody_particles` and the
   code particles.

The binary-neighbour refinement (if the nearest neighbour is itself part of a
binary, retry with the next nearest neighbour) is not implemented.

## Output files

All paths are under `<path>` (must end with `/`):

| File | Content |
| --- | --- |
| `stars_0`, `stars_<N>` | HDF5 snapshots (`write_set_to_file`, gzip compression, HDF5 timestamp = `model_time + t_start`) |
| `restart_stars` | HDF5 checkpoint written by `restart_codes` (not read by `setup`) |
| `sim_data/snapshot_info.csv` | `N_Snap,Time_nbody_yr,min_stars_tstep_yr,max_stars_tstep_yr,block_tsteps,sync_time_s,total_steps` |
| `sim_data/escaping_info.csv` | `N_snap,time_sim_yr,desc_pc,Index,mass_MSun,x_pc,y_pc,z_pc,vx [m/s],vy [m/s],vz [m/s],radius_RSun,Epot [m**2*s**-2],Ek [m**2*s**-2]` |
| `sim_data/Initial_parameters.txt` | PH4 parameter dump (appended at each `evolve_model` call) |
| `sim_data/collision_info.csv`, `sim_data/collision_energy_loss.csv` | written by `Gravity` |

`escaping_info.csv` logs `i.potential()` (AMUSE unsoftened Newtonian specific
potential) and `i.specific_kinetic_energy()` (origin frame), not the
`potential_in_code` / core-relative kinetic used in the selection. Headers
are written only when a file is empty; append mode means a fresh run in an
existing directory keeps old rows, and old `stars_<N>` files are not deleted.

## Time convention and `restart_codes`

The PH4 code always starts at `model_time = 0`. Absolute time is carried in
`self.time_simulation` and added to `model_time` for prints and CSV/HDF5
timestamps in this module and in `Gravity`. `Gravity.evolve_model(t_end)` uses
the code's own time coordinate.

`restart_codes(t_now)` writes `restart_stars` at timestamp `t_now`, stops the
wrapped PH4 code, rebuilds it with `initialize_code` (new `model_time = 0`)
and recreates the three channels. In `evolve_model`, it is called when
`iterations >= max_iter`; the loop then resets `t_now = 0`, updates
`t_start`, and adjusts `t_evolve`. Its `restart_stars` output is not consumed
by `setup(restart=True)`, which instead reads the last `stars_<N>` snapshot.

Verified behaviour (AMUSE 2023.4.1.dev0, PH4):

- The `max_iter` restart path works: particles and total mass are preserved,
  `restart_stars` and snapshots are written, `snapshot_info.csv` matches the
  HDF5 timestamps, and `Gravity` CSV files reopen without duplicate headers.
- The first snapshot after a restart can be delayed by one loop because
  `self.stars_code.model_time >= t_evolve` is an exact comparison and
  floating-point rounding makes the boundary value miss by a tiny amount.
- Calling `restart_codes(t_now=...)` directly outside `evolve_model` does
  not update `self.time_simulation`; subsequent `evolve_model` calls then
  lose the absolute epoch offset. Inside `evolve_model` the caller already
  tracks it, but setting `self.time_simulation = t_now` inside
  `restart_codes` would make direct use consistent.
- `print_parameters_nbody` produced a `RuntimeWarning: overflow encountered
  in scalar multiply` from AMUSE's generic unit converter in the test; not
  fatal.

### Could PH4 start at the current absolute time?

Runtime tests on PH4 show:

- `parameters.begin_time` alone is not enough: with the default `sync_time=0`,
  `commit_parameters` sets `jd->sync_time = 0 - begin_time`, cancelling the
  offset and leaving `model_time` at 0. Setting both `begin_time` and
  `sync_time` to the desired epoch before commit works.
- Setting `parameters.begin_time` after `commit_particles` (state `RUN`) or
  calling `code.set_time(t0)` works: `model_time` starts at `t0` and
  `evolve_model(t_end)` expects an absolute target. `code.set_time(t0)` sets
  `begin_time=0`, `sync_time=t0`.
- `force_sync=True` makes `evolve_model` hit exact targets, but calling it
  with a target earlier than the current time moves `model_time` backwards
  (no guard).

Making the code time absolute would require removing the `t_start` additions
in this module (escaping CSV, `snapshot_info.csv`, HDF5 timestamps, `Time Code`
print) and those in `Gravity` (collision logs and prints), and revisiting the
relative-time loop/restart arithmetic. It is a coherent future simplification
but not done here.

## Runtime checks (AMUSE 2023.4.1.dev0, PH4)

Verified with `debug` on 2026-12-15 using scratch output under `/tmp/opencode/`:

- After removing the unused `snapshot.snapshot_reader` import from
  `core_center_vel.py`, `import Ph4_Gravity` and `Ph4_Gravity.py --help` work
  from `Codes/`.
- `core_center_corevel` returns `VectorQuantity` shape (3,), center in `pc`
  and velocity in `km/s`; the subtraction, `.lengths()`, per-particle `.dot`
  and `check_escaping` all run without unit errors.
- With a particle moved to `x = 1e5 pc`, `vx = 1e4 km/s`, `check_escaping`
  flagged it, wrote an `escaping_info.csv` row, and
  `two_particles.potential_energy(stars_code.smoothing_eps2)` worked.
- `evolve_model` with `max_iter` restart completed a 15-star run
  (`100 MSun`, `r_scale = 1 pc`); `restart_stars` existed, particles/mass
  conserved, and timestamps in snapshots and `snapshot_info.csv` agreed.
- `core_center_vel` itself was verified with quantity inputs and raw inputs;
  the raw call pattern with `unit` set fails (`ndarray` has no `value_in`),
  so `Ph4_Gravity` passes quantities with `unit=units.pc`.

## Known limitations

- **Nearest-neighbour criterion**: single neighbour chosen over all
  `self.particles` (including already escaped when conserved); no
  `Ekin == 0` guard; no binary retry; the 1 % threshold is empirical
  (N-body6xx-like) and not derived in code.
- **Escape frame**: core velocity is density-weighted (intentional) rather
  than cluster center-of-mass velocity; `potential_in_code` is PH4's stored
  potential, which may not correspond exactly to synchronized positions in
  block-timestep mode (UNKNOWN without a direct check).
- **Boundary and flags**: `out_of_box_distance` grows monotonically (10x
  current bounded virial radius, not the "20x initial virial radius" mentioned
  in old comments); escaped flags are never cleared (no re-entry); if
  `conserve_escaped=False`, deletion removes mass/momentum/energy without
  bookkeeping and the mode-switch assertion forbids previously flagged
  snapshots.
- **Restart/CSV quirks**: post-restart snapshot drift and direct
  `restart_codes` epoch issue described above; `restart_stars` is not read;
  `STOP` is looked up in the current working directory, not `<path>`; `t_end`
  is not converted through the converter; a final snapshot is not forced when
  the loop ends; fresh runs do not clear old snapshots/CSV rows; open files
  are not explicitly closed.
- **Escape CSV definitions**: logged `Epot`/`Ek` differ from the selection
  quantities (unsoftened potential and origin-frame kinetic specific energy).
- **Print/diagnostics**: `print_parameters_nbody` appends duplicate dumps on
  every `evolve_model`, uses broad `except:` and has no timestamp;
  `print_stats` uses private `code._options['mode']` and assumes
  `n_workers_nbody` exists.
- **Plummer cutoffs**: 3.35 / 0.95535 are consistent but their physical
  motivation is not documented in the repository; they differ from AMUSE
  defaults (22.8 / 0.999).
- **Legacy references**: `sys.path.append('/home/bcuevas/')`; old comment
  claiming 20 virial radii was replaced in the module docstring.
