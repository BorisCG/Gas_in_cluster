# Codes/Bridge/Bridge.py

Python interface for the gas-star coupling kernels and the kick-drift-kick
(KDK) bridge used by `Codes/Bridge/NewTiger.py`. It wraps the compiled
cross-gravity kernels (CPU via `kick_f`, GPU via `kick_gpu.so`). Accretion is
not part of the active bridge: `Accretion.py` was removed from the repository,
`Bridge.py` does not import it, and `evolve_system` has no accretion arguments.
The third-party Fortran/CUDA sources and compiled extensions are not part of
this repository and are not documented here.

## Public API

- `kick_gpu(...)`: ctypes wrapper around the GPU cross-force kernel.
- `pot_en_gpu(...)`: ctypes wrapper around the GPU interaction-potential
  kernel (returns the star-gas interaction potential in one-element array).
- `recalculate_tstep_gas(gas, Cf_coup)`: estimates a gas timestep from
  `h_smooth` and `acx/acy/acz` (legacy helper, not called by
  `evolve_system`).
- `calc_accels(stars, gas, conv, eps, mode='cpu')`: computes star-gas cross
  accelerations and potentials in SI units for `mode='cpu'` (`kick_f`) or
  `mode='gpu'` (`kick_gpu.so`).
- `kick_particles(gas, stars, eps, dt, conv, target_code='both', mode='cpu', retacc=False)`:
  applies a gravitational kick `a*dt` to the working gas/star sets and stores
  `acx`, `acy`, `acz`, `potent`.
- `potential_energy(starcode, gascode, eps_nb, conv, mode='cpu')`: total
  potential energy as the sum of the stellar self-potential, gas
  self-potential, and star-gas interaction potential. The interaction uses
  the coupling softening `eps_nb` and gas `h_smooth`; in GPU mode it calls
  `pot_en_gpu`, in CPU mode `kick_f.pot_spline`.
- `drift_codes(codes, tend, use_threading=False)`: advances each code
  independently to absolute time `tend`.
- `evolve_system(...)`: one KDK bridge step, described below.

## `evolve_system` channel contract

Signature:

```python
evolve_system(starcode, gascode, stars, gas,
              chan_nb_stars, chan_stars_nb, chan_sph_gas, chan_gas_sph,
              eps, conv, dt, tnow, tend, mode)
```

`stars` and `gas` are the working particle sets. The four channels are
provided by the caller and encode the copy directions; `evolve_system` no
longer creates temporary star/gas channels internally:

| Parameter | Direction (in `NewTiger`) | Used when |
| --- | --- | --- |
| `chan_nb_stars` | PH4 code particles → local working stars (`Gravity.channel_code_to_local`) | after each drift |
| `chan_stars_nb` | local working stars → PH4 code particles (`Gravity.channel_local_to_code`) | after kicks |
| `chan_sph_gas` | Fi code gas particles → working gas (`channel_from_sph_to_gas`) | after each drift |
| `chan_gas_sph` | working gas → Fi code gas particles (`channel_from_gas_to_sph`) | after kicks |

Thus, after a kick, the velocity update on the working stars is copied to the
code with `chan_stars_nb` (particles → code), not with the code-to-working
channel. After the drift, the updated code state is copied back into the
working sets with `chan_nb_stars` and `chan_sph_gas`. The working sets are
mutated in place. In the collision branch a temporary channel is still built
to copy merged-particle attributes from `starcode.nbody_particles` to
`stars`.

The routine returns `(in_sync, [t_kick_s, t_drift_s, t_copy_s, t_total_s])`.
It performs a half kick, drifts both codes to `tend`, copies the code state
to the working sets, and either performs the trailing half kick or breaks
early with `in_sync=False` when the code times differ by at least
`0.25*dt`.

## Place in the data flow

`NewTiger.py` drives the simulation:

1. `setup` initializes Fi and PH4 (`Gravity`) and creates the two gas channels
   plus the two stellar channels exposed as `chan_nb_stars` and
   `chan_stars_nb`.
2. `NewTiger.evolve_model` passes those channels and the working sets to
   `Bridge.evolve_system` once per KDK step.
3. `Bridge.evolve_system` uses `kick_particles`/`calc_accels` and
   `drift_codes`; collisions are handled inside `Gravity.evolve_model` during
   the stellar drift.
4. After each step `NewTiger` updates `t_now`, handles synchronization,
   escape detection, snapshots and `calculate_dt`.

Softening lengths differ per term: PH4 uses its own small `epsilon_squared`
for stellar self-gravity, Fi uses `h_smooth` for gas self-gravity, and the
star-gas coupling uses `eps_nb` together with gas `h_smooth`.

## Verification notes

- Channel directions were checked at runtime by comparing each channel's
  `from_particles`/`to_particles` sets with the intended code and working
  particle sets.
- `Codes/test/test_bridge.py` and `Codes/test/test_bridge_sync.py` pass with
  the injected-channel API.
- After removing accretion, a KDK spy test on `NewTiger` recorded 146 calls
  of `evolve_system`, each with the sequence `kick(dt/2)`,
  `drift(tnow + dt)`, `kick(dt/2)`; all calls were synchronized and
  `test_bridge.py` passed.
