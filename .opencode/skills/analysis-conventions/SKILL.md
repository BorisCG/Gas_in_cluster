---
name: Analysis conventions
description: Structure and conventions of the Analysis package (tools, plot_utils, snapshot, driver scripts, model paths, imports, figures) and what must not be broken
---

# Analysis conventions

## Layout

| Directory | Role | Examples |
| --- | --- | --- |
| `snapshot/` | reading simulation output | `snapshot_reader.SnapshotReader` |
| `tools/` | computation on snapshots | `center_tracking`, `lagrangian_radius`, `mass_evolution`, `mass_scales` |
| `plot_utils/` | generic plotting helpers | `star_field_plotter`, `timestep_plotter`, `mass_evolution_plotter` |
| `legacy/` | historical scripts and model tables | `directories_dict.py`, `print_state.py`, `Critic_mass.py` |

The top level holds package metadata (`__init__.py` files) and no active
driver scripts. Historical driver scripts were moved to `legacy/`. They
execute work at import time and many have no `if __name__` guard:
`legacy/print_state.py` writes CSVs for several models just by being imported.
Never import a legacy script; run it or read it.

## Imports and path assumptions

- Active analysis modules assume `cwd = Analysis/` or `Analysis/` on
  `sys.path`: `from tools...`, `from snapshot...`, `from plot_utils...`.
- Legacy drivers in `Analysis/legacy/` import `directories_dict as dd` from
  that directory and contain stale absolute `sys.path.append(...)` paths from
  the cluster. Document them as environment dependencies; do not copy the
  pattern into active code.
- Some legacy scripts import modules that no longer exist; see the known
  broken imports list in `AGENTS.md`. Do not document them as working.

## Model paths

`Analysis/legacy/directories_dict.py` maps model names to simulation
directories, e.g.
`Model_A_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_A/sim_1/'}`.
Every value ends with `/`. Legacy scripts import this module, so the names are
`FROZEN`. Document the mapping, not just the variable. Active tools and
plotters receive paths explicitly and should not import `directories_dict`.

## Reading data

The standard entry point is:

    snap = SnapshotReader(path, stars_prefix, gas_prefix, r_scale, total_mass)

Note the parameter order (`stars_prefix` before `gas_prefix`) and that it
creates an `analysis/` directory inside the simulation path. See the
`output-schema` skill for the files it reads.

## Figures

- Axis labels carry units: `r [pc]`, `M [$M_\odot$]`, `t [yr]`.
- Log axes when the dynamic range demands it, and say so in the docstring.
- Save with explicit path and format; never rely on the current directory.
- Name figures `<Model>_<quantity>_<time>.pdf`.
- Do not commit generated figures outside `docs/figures/`.

## Rules for documentation work

- Do not rename or delete `Model_*` dicts, `tools.*` functions imported by
  legacy scripts, or `SnapshotReader` methods.
- Do not unify import styles: changing `import directories_dict as dd` to a
  package import would break the legacy scripts that rely on it.
- Document each driver's command-line interface by reading its `argparse`
  definition, not by guessing.
- Slurm scripts under `submit_plots/` are untracked. Document the command shape
  in `docs/reference/hpc.md` instead of copying the scripts.
