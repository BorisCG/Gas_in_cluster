---
name: AMUSE idioms in this project
description: How AMUSE is actually used here (converters, units, particle sets, code lifecycle, bridge order, HDF5 I/O) and the mistakes to avoid when documenting it
---

# AMUSE idioms in this project

Use this to describe AMUSE code correctly. Do not invent API: if a method is not
in the file or in the installed AMUSE source under `$AMUSE_DIR/src`, mark it
`UNKNOWN` and check before writing.

## Converters

- `nbody_system.nbody_to_si(total_mass, r_scale)` defines the nbody-to-SI
  mapping. It must be created once and shared by every code in a bridge.
- Two different converters with the same particle set produce silently wrong
  physics, not an error. When documenting a coupling module, state which
  converter each code receives and where it was created.
- `GenericSystem`/`generic_unit_system` appears in several imports; note whether
  it is actually used or only imported.

## Units and quantities

- Positions, masses and times are AMUSE quantities, not floats.
- `.value_in(units.pc)` returns a plain float; after that point the value is
  unitless and its unit lives only in the variable name or the column header.
- Never compare a quantity to a bare number. `x > 0` on a quantity is a bug.
- `0. | units.yr` is the project style for zero quantities.

## Particle sets

- `Particles(n)` creates an empty set; `particles` is the AMUSE submodule.
- The bridge keeps a local copy (`local_bodies`) and synchronizes it through
  `new_channel_to(...)`. Document the synchronization direction explicitly.
- `add_particles` / `commit_particles` order matters: changes are not visible
  to the code until commit.
- `stopping_conditions.collision_detection` must be enabled and handled; note
  whether the handler preserves mass and momentum.

## Code lifecycle

- `initialize_code()`, then parameter changes, then `commit_particles()`.
- `redirection='none'` suppresses code output; mention it when it appears.
- `stop()` and `cleanup()` are distinct. Note which one the module calls and
  whether it is called on error paths.

## Bridge order

- The integrator is leapfrog: kick, drift, kick. Document the sequence in
  `Bridge.evolve_system` using `kick_particles` and `drift_codes`, and say which
  subsystem is kicked against which.
- `get_gravity_at_point` and `get_potential_at_point` are optional; several
  codes expose them via `try/except`. When documenting, state what happens if
  the call fails.

## I/O

- `write_set_to_file(particles, path, format='hdf5', timestamp=..., close_file=True)`.
- `read_set_from_file(path, format='hdf5')`; timestamps come from
  `get_timestamp()`.
- See the `output-schema` skill for file names and columns; do not duplicate it.

## Environment

- Simulations run through `/home/boris/amuse/amuse.sh`, which sets `PYTHONPATH`
  and uses the venv interpreter.
- Local imports require a specific working directory (`Codes/`,
  `Codes/Bridge/`, `Analysis/`). State it in module docstrings.
