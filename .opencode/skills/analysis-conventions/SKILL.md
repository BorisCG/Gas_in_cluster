---
name: Analysis conventions
description: Structure and conventions of the Analysis package (tools, plot_utils, snapshot, driver scripts, model paths, imports, figures) and what must not be broken
---

# Analysis conventions

## Layout

| Directory | Role | Examples |
| --- | --- | --- |
| `snapshot/` | reading simulation output | `snapshot_reader.SnapshotReader` |
| `tools/` | computation on snapshots | `mass_info`, `lagrangian_radius`, `core_density` |
| `plot_utils/` | figures | `timestep`, `mass_evolution_plotter` |
| top level | driver scripts | `print_state.py`, `Critic_mass.py`, `Lrad_save.py` |

Driver scripts execute work at import time. Many have no `if __name__` guard:
`print_state.py` writes CSVs for several models just by being imported. Never
import a top-level script; run it or read it.

## Imports and path assumptions

- Driver scripts assume `cwd = Analysis/`: `import directories_dict as dd`,
  `from tools...`, `from snapshot...`.
- `sys.path.append('/home/bcuevas/Analysis/')` is a stale absolute path from the
  cluster. Document it as an environment dependency; do not copy the pattern.
- `Codes/Ph4_Gravity.py` imports `Analysis.tools.get_data`, which does not
  exist. That is a broken contract, not a convention.

## Model paths

`directories_dict.py` maps model names to simulation directories, e.g.
`Model_A_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_A/sim_1/'}`.
Every value ends with `/`. About 17 files import this module, so these names are
`FROZEN`. Document the mapping, not just the variable.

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
  drivers, or `SnapshotReader` methods.
- Do not unify import styles: changing `import directories_dict as dd` to a
  package import would break every driver.
- Document each driver's command-line interface by reading its
  `argparse` definition, not by guessing.
- Slurm scripts under `submit_plots/` are untracked. Document the command shape
  in `docs/reference/hpc.md` instead of copying the scripts.
