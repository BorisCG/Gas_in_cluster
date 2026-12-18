# Codes/Gravity.py

`Gravity` wraps an initialized AMUSE N-body code (`ph4`) and adds sticky-sphere
collision handling. It is the only place in `Codes/` that detects and merges
stellar collisions.

## Place in the data flow

Instantiated by:

- `Ph4Gravity.initialize_code` (`Codes/Ph4_Gravity.py`)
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
  commits them, sets the absolute code epoch with `code.set_time(t_start)`,
  enables `collision_detection`, builds the local copy `local_bodies` and the
  two channels, and opens the CSV logs. If `bodies` do not carry `index`,
  `local_bodies.index` is created as `1..N`. The wrapped code must provide
  `set_time`.
- `evolve_model(t_end)`: evolves the code, handling collisions in a loop.
- `solve_collision()`: merges every pair reported by the stopping condition.
- Properties mirroring the code: `model_time`, `model_name`, `parameters`,
  `recommit_particles`, `recompute_timesteps`, `stop`, `particles`,
  `nbody_particles` (`local_bodies`), `smoothing_eps2`.
- `kinetic_energy` and `potential_energy`: properties delegating to the
  wrapped code, returning its current total energies.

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
5. both particles are logged to `collision_info.csv`; kinetic and potential
   energies of the wrapped code before and after are logged to
   `collision_energy_loss.csv`.

`t_start` is the absolute initial epoch passed to the wrapped code via
`code.set_time(t_start)` after the particles are committed; `evolve_model`
takes an absolute target time in that same coordinate, and all prints and CSV
timestamps use `code.model_time` directly. The wrapped code must provide
`set_time`.

The mass check and the linear-momentum check use a relative tolerance of
`1e-3` (momentum is compared by magnitude, using the larger of the before and
after values as scale, so a change of direction alone is not detected).

The collision energies are read from the wrapped code through
`self.potential_energy` and `self.kinetic_energy` (properties delegating to
the PH4 code), not recomputed on `local_bodies`. The potential is the code's
softened potential: PH4 includes `epsilon_squared` plus an internal
`_TINY_ = 2**-52` term in the squared distance (an effective floor of
`0.437 RSun**2` with the 1 pc converter), so absolute values differ from the
unsoftened Newtonian sum. Reading the code energies after
`chan_to_code.copy()` leaves the code in `RUN` via automatic
`synchronize_model`; do not read them while the code is in `UPDATE` between
`remove_particles` and the channel copy.

## Block timesteps and synchronization

`ph4` evolves particles with individual block timesteps. When a collision is
detected, `evolve_model` returns without synchronizing, so the particles are
at staggered times when the pair is merged. `synchronize_model()` advances all
particles to the current system time (that of the most evolved particle).
`Gravity` does not call it explicitly: `chan_to_code.copy()` leaves the code
in state `CHANGED`, and AMUSE's state machine invokes `synchronize_model` as
the transition back to `RUN` on the next evolution or attribute read (for
example, the first read from `code.particles` after the collision stop changes
`EVOLVED -> RUN` through `synchronize_model` as well). `Ph4_Gravity.py`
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
  not callables. The `Gravity` properties delegate to them: in a two-particle
  run without collision they changed from `2.98338e+36 J` and
  `-7.59211e+39 J` to `1.43676e+37 J` and `-7.60349e+39 J` after
  `evolve_model`, matching `g.code.kinetic_energy` and
  `g.code.potential_energy` exactly.
- `code.particles` attributes can be modified directly and through channels;
  `chan.copy()` updates the code immediately. After a channel copy PH4 is in
  state `CHANGED`; a following `evolve_model` synchronizes automatically via
  `synchronize_model`. `recommit_particles()` is only valid from `UPDATE`
  and is not needed after a channel copy.
- `code.particles.remove_particles(...)` works on PH4 and subsequent evolution
  works.
- Absolute time (2026-12-18): `Gravity(ph4, bodies, t_start=5|units.Myr)` sets
  `model_time = 5000000 yr` in both the wrapper and the code; `evolve_model`
  targets absolute times (`5 Myr + 1000 yr` reached exactly); a forced merge
  at `5 Myr + 0.00009 yr` logged absolute times in the collision CSVs and
  exercised `solve_collision` without the former `t_start` attribute; the
  manual-break path also printed absolute time.
- Input particles without `index` get `local_bodies.index = [1, 2]` in
  `Gravity.__init__`; `code.particles` does not keep a user-defined `index`
  channel.
- End-to-end merge with two particles without `index` (`1 MSun` and
  `2 MSun`): collision at `t = 0.0002439 yr`, one surviving particle of
  `3.0 MSun`, total momentum `[-50, 0, 0] MSun km/s` conserved to a relative
  difference of ~1e-14, the momentum assertion passes, and both CSV files are
  written and flushed.
- End-to-end collision test through `Gravity` with three particles (`1 + 2`
  MSun at 5 RSun plus a `1 MSun` star at 500 RSun) using
  `self.potential_energy`/`self.kinetic_energy`: no exceptions; two merges
  (`1+2 -> 3 MSun`, then `3+1 -> 4 MSun`) were logged. The first
  `collision_energy_loss.csv` row records `Ep_ini = -3.63199e+41 J` and
  `Ep_f = -2.28064e+39 J` (matching the PH4 code values and the expected
  `3 + 1 MSun` pair potential), `Ek_ini = 2.17848e+41 J` and
  `Ek_f = 8.27875e+38 J`; the final merge gives `Ep_f = 0 J` and
  `dif_Ep_perc = 100` without division problems. No `NaN` or `inf` values.
  A second `evolve_model` call after the collisions works.
- Reading `g.code.potential_energy` right after the merge works without
  exception (returns `0 J` for the single remaining particle). Reading either
  live code energy triggers the automatic state transition to `RUN`
  (`EVOLVED -> RUN` or `CHANGED -> RUN`, via `synchronize_model`); subsequent
  `evolve_model` calls still work.
- Kinematics of the code and local energies agree (`kinetic_energy` exactly),
  but the PH4 potential is softened and uses its cached force-evaluation
  potentials: in the test pair it was ~5 % smaller in magnitude than
  `local_bodies.potential_energy()` at contact and ~0.9 % at 5 RSun. Part of
  this offset comes from PH4's internal `_TINY_ = 2**-52` added to `r**2` in
  nbody units; with the 1 pc converter that is an effective floor of
  `0.437 RSun**2`, much larger than `epsilon_squared = 0.0025 RSun**2`.
- Reading `code.kinetic_energy` or `code.potential_energy` after
  `chan_to_code.copy()` (state `CHANGED`) triggers `CHANGED -> RUN` through
  `synchronize_model` and returns the recomputed values: with a third star at
  500 RSun, after merging 1 + 2 MSun the code potential changed from
  `-3.63e+41 J` (collision configuration) to `-2.28e+39 J` (merged star + third
  star), matching the expected pair potential to ~1e-6; moving the third star
  through a channel changed it to `-1.90e+39 J`. The potential is not stale.
  Do not read code energies while the code is in state `UPDATE` (between
  `remove_particles` and `chan_to_code.copy()`).
- `recommit_particles` is callable but raises from state `RUN`.

## Known limitations

- **`new_radius` reference**: uses `bodies_in_encounter[0].radius`, so the
  result depends on the order of the stopping-condition pair, not necessarily
  on the survivor's radius.
- **`sim_data/` precondition**: `Gravity` does not create the directory; the
  driver must create it and pass a `path` ending with `/`.
- **Loop guard**: if the code does not advance its `model_time`, `evolve_model`
  breaks after three such steps with a `Manual break` message and can return
  slightly before `t_end`.
- **Potential definition**: collision energies come from the PH4 code, so the
  potential includes `epsilon_squared` and the internal `_TINY_` floor; its
  absolute value differs from the unsoftened Newtonian sum (about 5 % for a
  ~2 RSun pair with the 1 pc converter and ~0.9 % at 5 RSun).
- `index` lives only on `local_bodies`, not on `code.particles`; code
  particles are matched to local ones by `key`.
- `collision_detection` is disabled by default on PH4; `Gravity` enables it.
