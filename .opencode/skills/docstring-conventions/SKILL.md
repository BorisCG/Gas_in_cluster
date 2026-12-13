---
name: Docstring conventions
description: NumPy-style docstring and comment rules for this thesis codebase (English, units annotations, module headers, physics notes)
---

# Docstring conventions

Applies to every file documented by `scribe`, and to any new Python file.

## Language

- Docstrings and new comments in English.
- Spanish comments that already exist may stay; translate them only when you are
  already rewriting that block. Never translate code identifiers.

## Module docstring

Every module starts with one, before imports. Content checklist: purpose,
physical method, files read and written, working-directory assumption, units
convention, known limitations. Skip whatever is obvious.

    """SPH gas wrapper for the coupled cluster simulations.

    Wraps the AMUSE ``fi`` code, builds the gas particle set from a Plummer
    profile and hands it to the bridge.

    Notes
    -----
    Requires the working directory to be ``Codes/`` for the local imports.
    Reads ``<path_write>gas_0`` and writes snapshots under ``<path_write>``.
    """

## Functions, methods and classes

Use NumPy sections, in this order, and only when they add information:

    Parameters
    ----------
    name : type
        Meaning, and the unit.

    Returns
    -------
    type
        Meaning, and the unit.

    Raises
    ------
    ExceptionType
        Condition that triggers it.

    Notes
    -----
    Physics, assumptions, ordering, side effects.

    Examples
    --------
    Only when usage is genuinely non-obvious, and only if it runs.

Rules:

- First line is an imperative sentence, at most 79 characters, no "This
  function ...".
- One blank line after the summary, before the first section.
- The underline length must match the section title exactly. `Parameters:` with
  a colon is **not** NumPy style; write `Parameters` followed by `----------`.
- Do not restate the signature. Types live in the signature; the docstring
  gives meaning, units and physics.
- Private helpers (`_name`) get a one-line docstring, and only if the name plus
  the code do not already explain them.
- Do not document `__init__` arguments that are simply assigned to attributes
  with no transformation; document the ones with units, defaults or side
  effects.

## Units

Always name the unit. Never write "in physical units" or "in SI".

| Kind of value | How to write it |
| --- | --- |
| AMUSE Quantity | `eps : Quantity` and, in the description, ``softening length (``0.1 | units.AU`` style)`` |
| Plain float in SI | description starts with `[m]`, `[kg]`, `[s]`, `[K]` |
| Plain float in code units | description starts with `[nbody]` |
| Array | `x : array_like, shape (N,)` and `[pc]` |
| Value converted inside | say it: `converted with .value_in(units.pc)` |

For unit literals inside docstrings use double backticks: ``0 | units.yr``.
For a CSV column, the unit belongs to the column name (`Sim_time_yr`), so
mention it rather than repeating it in every parameter.

## Comments

- Keep the existing section style used in `Codes/`: `# --- Configurations ---`.
- Comments explain **why**, not what. Do not narrate obvious lines.
- Document non-obvious numeric choices where they appear: conversion factors,
  timestep criteria, index arithmetic, tolerances.
- For symbols imported from other files, add:
      # FROZEN: imported by <files> - do not rename or remove
- No `TODO` or `FIXME` unless the author asked for them.

## Before and after

Existing, inconsistent header (mix of Google and NumPy):

    """
    Extracts mass components from a star particle set.

    Parameters:
    ----------
    star_particles : ParticleSet
        Star particles from a snapshot.
    """

Corrected:

    """Extract the mass components of a stellar particle set.

    Parameters
    ----------
    star_particles : ParticleSet
        Stellar particles of one snapshot, with ``mass`` and ``escaped``
        channels. Masses are expected as AMUSE quantities.

    Returns
    -------
    tuple of Quantity
        ``(total_mass, cmo_mass, escaped_mass, black_hole_mass)``. The black
        hole mass is the maximum mass among bound stars.
    """

## Anti-patterns

- `Parameters:` with a colon, or underlines of the wrong length.
- Boilerplate such as "Args: None" or a Returns section for a function that
  returns nothing.
- Reformatting code that the task did not ask to document.
- Adding type hints: that changes the signature and is out of scope.
- Writing documentation for behaviour you have not verified in the code or in a
  `physicist` report.

## Final checklist

- [ ] Module docstring present.
- [ ] Every public class and function has one.
- [ ] Every numeric parameter states its unit.
- [ ] No section header uses a colon.
- [ ] The file still compiles:
      `/home/boris/Amuse-env/bin/python -m py_compile <file>`
