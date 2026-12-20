# Codes/Bridge/NewTiger.py

Main bridge driver for coupled SPH + N-body simulations of protostars in a
star-forming gas cloud. It combines three components:

- **Fi** (AMUSE SPH): self-gravitating hydrodynamics for the gas;
- **PH4** (AMUSE N-body), wrapped by `Codes/Gravity.py`: stellar gravity and
  sticky-sphere collisions;
- **Bridge** (`Codes/Bridge/Bridge.py`): second-order kick-drift-kick (KDK)
  gravitational coupling between gas and stars.

Each bridge step applies a half kick, drifts both codes independently, and
applies the trailing half kick. Collisions are handled inside
`Gravity.evolve_model` during the stellar drift. After each KDK step the
driver checks synchronization, flags escaping stars, updates the adaptive
bridge timestep and writes snapshots/logs. Fi integrates with the bridge
timestep; PH4 uses its own block-timestep scheme.

Dependencies: `Codes/Gravity.py`, `Codes/gas_stars_plummer.py`,
`Codes/core_center_vel.py`, `Codes/Bridge/Bridge.py` and its compiled
extensions (`kick_f`, `kick_gpu.so`; third-party, not in the repository).
`NewTiger` is run as a script (`main` + `new_option_parser`); no other Python
module imports it. The driver imports `core_center_vel` from
`Codes.core_center_vel` and exposes the module-level name
`NewTiger.core_center_vel` for compatibility. Local imports require the
repository root and `Codes/Bridge` on `sys.path`.

## Time convention

Time is absolute throughout the simulation:

- Fi starts at `begin_time = time_simulation`. This parameter is set while Fi
  is still in state `INITIALIZED` (before any gas particles are added);
  `add_particles` triggers `commit_parameters`/`muse_init`, which applies it.
- PH4 starts at the same epoch because `Gravity` receives
  `t_start=self.time_simulation` and calls `code.set_time(t_start)` after
  committing particles.
- `evolve_model` uses absolute `t_now`, `t_evolve = time_simulation +
  dt_snapshot` and absolute frame times in prints/snapshots/CSVs.

## Setup and parameters

`setup(mode_nbody, n_workers_nbody, gas_tstep_param)`:

1. Fresh run: calls `initialize_gas_stars_plummer`, which writes `gas_0` and
   `stars_0`. Restart: reads the highest-numbered pair of
   `gas_<N>`/`stars_<N>` snapshots (numeric suffix) and takes the epoch from
   the stellar HDF5 timestamp.
2. Calls `initialize_codes`: creates PH4 via `new_code_gravity` (sets
   `epsilon_squared=(0.05 RSun)**2`, `force_sync=True`,
   `timestep_parameter=0.01`, then wraps it in `Gravity` with absolute
   `t_start`), creates Fi via `new_code_sph` (sets `begin_time` immediately
   after `initialize_code`, optionally divides its initial timestep by
   `2**gas_tstep_param`), and calls `set_parameters_sph`.
3. `set_parameters_sph` applies Fi self-gravity, `eps_is_h_flag=True`,
   `use_hydro_flag=True`, radiation/entropy/isothermal/star-formation flags,
   `gamma` and the Fi data directory; it does not modify the Fi timestep.
4. Ensures `escaped` exists on the local stellar set, rebuilds `all_parts`
   from `gas_particles` and `particles`, adds the gas particles to Fi,
   creates the two gas channels, copies `channel_code_to_local` attributes
   from PH4 to the local stellar set, and prints `print_stats()`.

The stellar code attributes (`potential_in_code`, `timestep`) and `escaped`
live on the local set; `NewTiger.particles` is a property returning
`stars_code.nbody_particles` once the code exists (and the initial set before
that). The stellar channels are exposed as properties on the driver:
`chan_nb_stars` returns `stars_code.channel_code_to_local` (PH4 particles to
the local working stars) and `chan_stars_nb` returns
`stars_code.channel_local_to_code` (local working stars to PH4); both are
`None` before `stars_code` exists. The gas channels are
`channel_from_sph_to_gas` (Fi to working gas) and
`channel_from_gas_to_sph` (working gas to Fi). All four are passed explicitly
to `Bridge.evolve_system`. After each drift it uses the code-to-working
channels (`chan_nb_stars`, `channel_from_sph_to_gas`); after each kick it uses
the working-to-code channels (`chan_stars_nb`, `channel_from_gas_to_sph`).
`Bridge.evolve_system` no longer creates temporary star/gas channels per call
(only the collision branch still builds a temporary channel to copy
merged-particle attributes).

Parameter persistence was verified at setup, after one KDK step, after
`calculate_dt`, and across many `restart_codes` cycles: Fi flags/`gamma` and
PH4 parameters stay fixed; only the Fi timestep (by `calculate_dt`) and the
absolute `begin_time` (on a restart) change.

## Adaptive bridge timestep (`calculate_dt`)

Three timescales are used:

- `tff = sqrt(3*pi / (32*G*rho_max))`: gas free-fall time from maximum density;
- `dt_coup_g = min(sqrt(2*h_smooth / a_gas))`: gas Courant-like time using the
  gas-star acceleration stored in `acx/acy/acz`;
- `dt_coup_s = min(sqrt(eps_nb / a_stars))`: stellar Courant-like time using
  the same cross accelerations.

Both coupling times are multiplied by `f_coup` (smaller values give finer
resolution). `alpha = min(tff, dt_coup_g)` is compared with the current Fi
timestep: `alpha > 2*dt_gas` allows at most a doubling capped by `dt_ini`;
`alpha < dt_gas` uses `adjust_timestep`, which returns `dt_ini * 2**k`
(capped to powers of two and never larger than half the requested value);
otherwise the step is kept. An optional `dt_min` clamps the result after the
decision and after the `adaptive_tstep.csv` row is written.

Fresh runs: the pre-loop first `calculate_dt` call runs before any kick, so
`acx/acy/acz` do not exist yet; its `except` falls back to `dt_coup = tff`.
On restart runs, an explicit initial coupling estimate using
`Bridge.calc_accels` is made before the loop. During the early relaxation
phase (`t_now <= t_relax * t_rel_factor`, `t_rel_factor = 20`) the in-loop
call uses `dt_ini = dt_bridge/2**4` and `dt_min = dt_bridge/2**6` (the floor
is about 1.6 % of the n-body crossing time when `dt_bridge` is one n-body
time); gas starts from rest and can accelerate strongly, so the small initial
step prevents large early moves and grows as the physics allows.

## Synchronization (`sync_codes`)

`Bridge.evolve_system` reports `in_sync=False` if after a drift the code
times differ by at least `0.25*dt`. `sync_codes` then:

- **Case 1 (PH4 ahead):** advances Fi by the difference after temporarily
  reducing its timestep by powers of two until the substep is
  `<= min(0.5*time_dif, 0.01*dt_sph)` (max 10 halvings); restores the
  timestep, copies the gas channel, applies the half-step kick and copies
  velocities via `channel_local_to_code` and `channel_from_gas_to_sph`. If
  PH4 is still ahead by more than `0.01*dt_sph`, returns `True`
  (`reinitialize`).
- **Case 2 (Fi ahead, or Fi ended ahead after Case 1):** drifts PH4 to the
  target with `stars_code.evolve_model`, copies code-to-local attributes, and
  applies the half-step kick only if Case 1 did not already apply it. If the
  final absolute difference exceeds `0.01*dt_sph`, returns `True`.

Both branches use the 1 % of bridge-timestep tolerance. `synchronization.csv`
records initial/final times and `Sync_bool`. `evolve_model` refreshes `t_now`
from the synchronized model times and restarts the codes when
`sync_codes` returns `True`. With the power-of-two timestep setup, desync is
expected to be rare; the routine is a safety net.

## Escape detection (`check_escaping`)

Uses the bounded subset (`escaped == False`; returns False for three or fewer
stars). Boundary: `out_of_box_distance = max(10 * bounded.virial_radius(),
previous)`, monotone (intentional: the cluster expands by relaxation; an
ejected star eventually reaches 10 current virial radii without significantly
affecting its closest neighbour).

Core frame: `core_center_corevel(bounded, k=min(7, len(bounded)-1))`, a
wrapper around `Codes/core_center_vel.py:core_center_vel` that converts the
AMUSE channels to SI arrays and passes `k` as `k_neighbors`. The
density-weighted center/velocity uses inverse-cube k-th-neighbour weights so
that distant escaping stars cannot drag the core. A candidate outside the box
must have positive total specific energy in that core frame:
`0.5*|v - v_core|**2 > |potent|`, where `potent` is the **gas-only**
potential from `Bridge.kick_particles` plus the stellar `potential_in_code`
(the sum is intentional, not double counting), and must move radially
outward: `(r - r_core) . (v - v_core) > 0`.

Nearest-neighbour test (search over the full local `self.particles`, including
escaped stars when conserved): pair potential with PH4
`smoothing_eps2` versus pair internal kinetic energy in the pair CM frame;
flag escaped when `|Epot/Ekin| <= 0.01` (N-body6xx-like criterion). Escaped
flags are never cleared (no re-entry). The binary-neighbour retry is not
implemented; `Ekin == 0` is not guarded. With `conserve_escaped=False` the
star is removed from the local set and PH4. CSV columns `Epot`/`Ek` currently
store the summed specific potential and core-frame specific kinetic energy
with absolute `time_sim_yr`.

## Restart (`restart_codes`)

Called when `iterations >= max_iter` or when `sync_codes` requests
reinitialization. It copies code-to-local working sets for gas and stars,
stops both codes, rebuilds them with `initialize_codes(gas_tstep_param=0)` so
Fi receives `begin_time=t_now` and PH4 receives `set_time(t_now)` through
`Gravity`, copies PH4 attributes to the new local stellar set, restores the
previous Fi timestep, re-adds the gas particles, recreates the gas channels,
and rebuilds `all_parts`. No checkpoint files are written; restarting from
disk uses `setup(restart=True)` and the last `gas_<N>`/`stars_<N>` snapshots.

## Output files

All under `<path>` (must end with `/`), append mode:

| File | Columns / content |
| --- | --- |
| `gas_0`, `stars_0` | initial HDF5 snapshots (always written during setup) |
| `gas_<N>`, `stars_<N>` | evolution HDF5 snapshots (AMUSE `write_set_to_file`, timestamp = absolute `model_time`), written only with `save_snapshots=True` (default) |
| `sim_data/snapshot_info.csv` | `N_Snap,time_sph_yr,time_nbody_yr,maximum_density_gas [g*cm^-3]` |
| `sim_data/adaptive_tstep.csv` | `N_Snap,Gas_tstep_yr,min_stars_tstep_yr,max_stars_tstep_yr,tff_gas_yr,dt_coup_yr,time_sim_yr` |
| `sim_data/kdk_info.csv` | `N_Snap,t_kick_s,t_drift_s,t_copy_s,t_loop_s,In_sync,time_sim_yr` |
| `sim_data/synchronization.csv` | `N_snap,time_sim_yr,t_nbody_ini_yr,t_sph_ini_yr,t_nbody_fin_yr,t_sph_fin_yr,Sync_bool` |
| `sim_data/escaping_info.csv` | `N_snap,time_sim_yr,desc_pc,Index,mass_MSun,x_pc,y_pc,z_pc,vx [m/s],vy [m/s],vz [m/s],radius_RSun,Epot [m**2*s**-2],Ek [m**2*s**-2]` |
| `sim_data/parameters_codes.txt` | Fi and PH4 parameter dumps |
| `sim_data/collision_info.csv`, `sim_data/collision_energy_loss.csv` | written by `Gravity` |

`kdk_info.csv` `time_sim_yr` is the end-of-step time; its `t_loop_s` column
stores the total `Bridge.evolve_system` duration (`kdk_times[3]`).

`evolve_model(..., save_snapshots=False)` skips the HDF5 `gas_<N>`/`stars_<N>`
writes at snapshot events while still incrementing `last_snap` and writing
the `snapshot_info.csv` row; the initial `gas_0`/`stars_0` produced by `setup`
are always written.

## Runtime checks (AMUSE 2023.4.1.dev0, Python 3.12)

- Import works with the Python 3.12 compiled extensions and local `_HERE`
  paths; no `/home/bcuevas` dependency remains in `Bridge.py`.
- `setup` and parameter persistence pass: Fi/PH4 flags stay unchanged after a
  KDK step, after `calculate_dt`, and through 46 restart cycles; absolute
  `begin_time`/`model_time` agree on every restart.
- Injected-channel bridge runtime check: `chan_nb_stars` and
  `chan_stars_nb` point to `Gravity.channel_code_to_local` and
  `channel_local_to_code` (verified by channel `from_particles` /
  `to_particles`), and `Bridge.evolve_system` receives the four intended
  channels with matching directions. `test_bridge.py` passes (146 KDK steps,
  1 collision, energy breakdown as documented) and `test_bridge_sync.py`
  passes (direct synchronization cases and coupled `evolve_model`).
- Accretion was removed from the active bridge and `Codes/Bridge/Accretion.py`
  was deleted: `Bridge.evolve_system` takes
  `(starcode, gascode, stars, gas, four channels, eps, conv, dt, tnow, tend,
  mode)` and `NewTiger.evolve_model` passes no `gamma`/`mean_mwt`/accretion
  parameters. A KDK spy check recorded 146 calls, each with
  `kick(dt/2) -> drift(tnow+dt) -> kick(dt/2)`; `test_bridge.py` passes.
- GPU bridge smoke test works (RTX 2060 SUPER): 78 GPU kicks, 0 CPU fallback;
  `mode='gpu'` also survives `max_iter` restarts and preserves absolute time.
  The GPU and CPU kernels are intentionally different implementations (the
  author confirmed this): their accelerations/potentials differ substantially
  for the same particles, so `mode='cpu'` and `'gpu'` are not numerically
  interchangeable.
- `calculate_dt` after the first kick reproduces `a_gas/a_stars/tff/dt_coup`
  exactly; branch logic, power-of-two quantization, `dt_min` clamp and linear
  `f_coup` scaling were verified.
- `check_escaping`: with a forced escaping star, CSV `Epot` equals gas
  `potent` + `potential_in_code`; `escaped` is marked; with
  `conserve_escaped=False` the star is removed from local and PH4 sets.
- `sync_codes` (current thresholds, 1 %): manually desynchronized Fi ahead or
  behind by `dt/4`, `dt/8`, `dt/3` and `dt/9` was resynchronized in one call
  in every case (residual ≤ 0.174 % dt, `return False`, `Sync_bool=True`
  rows, no exceptions); repeats are idempotent. Fi rounds its drift to the
  nearest whole timestep, so a Case-1 correction can overshoot slightly and
  trigger Case 2 (e.g. behind `dt/3`: Fi lands at 500.82 yr instead of
  496.93 yr and PH4 is then advanced to 500.82 yr). A real `evolve_model` run
  after a manual Fi-ahead offset (`dt/4` and `dt/3`) synchronized on the first
  loop, completed with `In_sync=True` on every subsequent step and wrote
  snapshots normally. `reinitialize=True` was not reachable by quantization
  error because the reduced Fi substep keeps the residual below `dt/256`.
- `check_escaping` with 5, 4 and 3 stars: `core_center_corevel` receives
  `k=4`, `k=3` and the early return respectively; no `NaN`, no particle
  position/velocity was modified, and the forced escaper was flagged and
  logged with a well-formed CSV row.
- After removing the duplicate local `core_center_vel` definition:
  `NewTiger.core_center_vel` is the function from
  `Codes.core_center_vel`; `core_center_corevel` matches the direct call on
  test particles; `test_bridge.py` passes (146 KDK steps, 1 collision).

## Known limitations

- The first `calculate_dt` call of a fresh run happens before any kick, so
  `acx/acy/acz` do not exist and it falls back to `tff` only; the broad
  `except` would also hide genuine acceleration errors. The early-phase
  cap/floor (`dt_bridge/16`, `dt_bridge/64`) is applied only inside the loop.
- `dt_coup_g`/`dt_coup_s` use cross gas-star accelerations only; they are not
  an SPH hydrodynamic Courant/self-gravity criterion if Fi integrates at this
  same step (Fi internal adaptation is not established here). The `sqrt(2)`
  on the gas time and its absence on the stellar time are an intentional but
  undocumented asymmetry.
- The restart initial timestep branch uses `Bridge.calc_accels` and
  `dt_ini_gas`, writes `dt_new` in the `dt_coup_yr` column, and falls back to
  `2**-6` nbody time on error; it is a separate policy from `calculate_dt`.
- `t_end` is converted only for printing and is not clamped into the last
  bridge step, so the simulation can overshoot `t_end` by up to one bridge
  step.
- Snapshots use `max(gas_time, stars_time) >= t_evolve` without tolerance,
  while `t_now` uses `min(...)`; out-of-sync codes can give mismatched
  snapshot timestamps.
- `check_escaping`: nearest-neighbour search includes escaped stars; no binary
  neighbour retry; `Ekin == 0` unguarded; flags never cleared; deletion has no
  mass/momentum/energy bookkeeping; small bounded sets rely on
  `k=min(7, len(bounded)-1)`. The message still says "Less than 3 particles"
  for the `<= 3` guard.
- PH4 stellar softening is hardcoded to `(0.05 RSun)**2`; `eps_nb` (5 AU class
  default, 10 AU in `main`/CLI) is only used for the bridge and its help text
  says "for nbody and bridge", which is inaccurate.
- `t_rel_factor` is 20 in `evolve_model` (old comments/requests mentioned
  10/25). `kdk_info.csv` `t_loop_s` is the total bridge time; `parameters_codes.txt`
  includes dunder names; `escaping_info.csv` header still calls the logged
  specific energies `Epot`/`Ek`.
- `restart_codes` overwrites `dt_ini_gas` via `initialize_codes(gas_tstep_param=0)`
  and does not refresh `n_gas`/`n_stars` from loaded snapshots; `restart`
  assumes gas and star snapshots share the same timestamp. The accretion
  branch and its `gamma`/`mean_mwt`/`do_accretion`/`m_ini_sph`/`Cf_coup`
  arguments were removed from `Bridge.evolve_system` and `NewTiger`, and
  `Codes/Bridge/Accretion.py` was deleted; `recalculate_tstep_gas`/`Cf_coup`
  remain defined in `Bridge.py` but are not called by `evolve_system`.
- `sync_codes` temporarily lowers and then restores the Fi timestep without a
  `try/finally`; if `gas_code.evolve_model` raised inside Case 1 the reduced
  timestep would remain. Residuals ≤ 1 % are logged as `Synchronized` with
  `Sync_bool=True` even when slightly nonzero.
