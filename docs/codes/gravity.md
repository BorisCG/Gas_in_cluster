# Codes/Gravity.py

`Gravity` wraps an initialized AMUSE N-body code (`ph4` in production, `petar`
through `PetarGravity`) and adds sticky-sphere collision handling. It is the
only place in `Codes/` that detects and merges stellar collisions.

## Place in the data flow

Instantiated by:

- `Ph4Gravity.initialize_code` (`Codes/Ph4_Gravity.py`)
- `PetarGravity.initialize_code` (`Codes/Petar_Gravity.py`)
- `NewBridgeGasStars.new_code_gravity` (`Codes/Bridge/NewTiger.py`)

Each driver creates the N-body code and sets its parameters *after*
`initialize_code()`; parameters assigned before `initialize_code()` are reset
by `ph4`. The driver then passes the star particle set and the simulation path
to `Gravity` and drives the system through `Gravity.evolve_model`.

`Gravity` writes two append-mode CSV files under `<path>sim_data/`:

| File | Columns |
| --- | --- |
| `collision_info.csv` | `Sim_time_yr,mass_MSun,x_pc,y_pc,z_pc,vx_km_s,vy_km_s,vz_km_s,rad_RSun,index,status` |
| `collision_energy_loss.csv` | `Sim_time_yr,Ek_ini_J,Ek_f_J,dif_Ek_perc,Ep_ini_J,Ep_f_J,dif_Ep_perc` |

Headers are written only when a file is empty. See
`docs/reference/output-files.md` for the global file contract.

Modules in `Codes/` import it as `from Gravity import Gravity` (working
directory `Codes/`); `NewTiger.py` imports it as `Codes.Gravity`.

## API

- `Gravity(gravity_code, bodies, t_start, path)`: adds `bodies` to the code,
  commits them, enables `collision_detection`, builds the local copy
  `local_bodies` and the two channels, and opens the CSV logs.
- `evolve_model(t_end)`: evolves the code, handling collisions in a loop.
- `solve_collision()`: merges every pair reported by the stopping condition.
- Properties mirroring the code: `model_time`, `model_name`, `parameters`,
  `recommit_particles`, `recompute_timesteps`, `stop`, `particles`,
  `nbody_particles` (`local_bodies`), `smoothing_eps2`.
- `kinetic_energy` and `potential_energy`: scalar snapshots taken in
  `__init__`, not live values.

## Collision handling

For each pair reported in `collision_detection.particles(0)` and
`particles(1)`:

1. the code particles are copied to `local_bodies` through `chan_to_part`;
2. the more massive particle is kept (larger `index` on ties);
3. the survivor's mass is the sum of both masses, its position and velocity
   are the pair's center of mass and center-of-mass velocity, and its radius
   is `r_0 * (m_total / m_0)**(1/3)` (constant-density scaling from particle
   `[0]` of the pair);
4. the other particle is removed from `code.particles` and `local_bodies`,
   and `chan_to_code.copy()` pushes the merged state back;
5. both particles are logged to `collision_info.csv`; energies of
   `local_bodies` before and after are logged to `collision_energy_loss.csv`.

`t_start` is only an epoch offset for prints and CSV timestamps;
`evolve_model(t_end)` uses the code's own time coordinate.

## Block timesteps and synchronization

`ph4` evolves particles with individual block timesteps. When a collision is
detected, `evolve_model` returns without synchronizing, so the particles are
at staggered times when the pair is merged. `synchronize_model()` advances all
particles to the current system time (that of the most evolved particle).
`Gravity` does not call it explicitly: `chan_to_code.copy()` leaves the code
in state `CHANGED`, and AMUSE's state machine invokes `synchronize_model` as
the transition back to `RUN` before the next evolution. `Ph4_Gravity.py`
additionally calls `self.stars_code.code.synchronize_model()` after
`evolve_model` when the code exposes it (`hasattr`).

## Runtime checks (AMUSE 2023.4.1.dev0, PH4)

Verified with `debug` on 2026-12-15 using temporary output under
`/tmp/opencode/gravity_check/`:

- All attributes assumed by `Gravity.__init__` exist on `ph4` (`model_time`,
  `model_name`, `parameters.epsilon_squared`, `recommit_particles`,
  `recompute_timesteps`, `stop`, `particles`, `kinetic_energy`,
  `potential_energy`, `get_gravity_at_point`, `get_potential_at_point`,
  `stopping_conditions.collision_detection`).
- `kinetic_energy` and `potential_energy` on `ph4` are quantity properties,
  not callables.
- `code.particles` attributes can be modified directly and through channels;
  `chan.copy()` updates the code immediately. After a channel copy PH4 is in
  state `CHANGED`; a following `evolve_model` synchronizes automatically via
  `synchronize_model`. `recommit_particles()` is only valid from `UPDATE`
  and is not needed after a channel copy.
- `code.particles.remove_particles(...)` works on PH4 and subsequent evolution
  works.
- End-to-end merge with two particles carrying `index = [1, 2]`: collision at
  `t = 0.0002439 yr`, one surviving particle of 3.0 MSun, total momentum
  conserved (`-50 MSun km/s`), both CSV files written.
- Without an `index` attribute on the input particles, a collision raises
  `AttributeError` at `solve_collision` (production ICs set `index`).
- `recommit_particles` is callable but raises from state `RUN`.

## Known limitations

- **Momentum assertion is vacuous**: `abs(new_linear_momentum -
  new_linear_momentum)` compares a value with itself and always passes;
  momentum conservation relies on the merge formula.
- **`new_radius` reference**: uses `bodies_in_encounter[0].radius`, so the
  result depends on the order of the stopping-condition pair, not necessarily
  on the survivor's radius.
- **Stale energies**: `Gravity` stores `self.kinetic_energy` and
  `self.potential_energy` at construction; drivers read these attributes
  during the run, so the stellar energies they report are the initial ones.
- **`sim_data/` precondition**: `Gravity` does not create the directory; the
  driver must create it and pass a `path` ending with `/`.
- **Loop guard**: if the code does not advance its `model_time`, `evolve_model`
  breaks after three such steps with a `Manual break` message and can return
  slightly before `t_end`.
- **Flush typo**: after writing `collision_energy_loss.csv`, the code flushes
  `collision_info` instead.
- `collision_detection` is disabled by default on PH4; `Gravity` enables it.
