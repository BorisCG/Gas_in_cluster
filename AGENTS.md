# Project instructions

## What this project is

Simulation code for a thesis on gas and star clusters: SPH gas (AMUSE `fi`),
direct N-body gravity (`ph4`), and a custom bridge coupling both.

Two halves:
- `Codes/`    runs simulations and writes snapshots.
- `Analysis/` reads those snapshots, computes derived quantities and plots.

Data flow: `Codes` -> HDF5 snapshots + CSV info -> `Analysis` -> tables/figures.

## Layout

- `Codes/Gravity.py`            N-body wrapper used by the bridge
- `Codes/gas_stars_plummer.py`  initial conditions (gas + stars)
- `Codes/Fi_gas.py`             SPH gas code
- `Codes/Fi_gas_v2.py`          older variant, not the active path
- `Codes/Ph4_Gravity.py`        ph4 runs, collisions, ejections
- `Codes/Bridge/NewTiger.py`    main coupling driver
- `Codes/Bridge/Bridge.py`      low-level coupling routines
- `Analysis/tools/`             data extraction and derived quantities
- `Analysis/plot_utils/`        plotting routines
- `Analysis/snapshot/`          snapshot reader
- `docs/`                       documentation (target for this work)

## Environment

- Virtualenv: `/home/boris/Amuse-env` (Python 3.12, AMUSE installed).
- Every shell call starts a fresh shell, so `source activate` does not persist
  between calls. Use the absolute interpreter:
      /home/boris/Amuse-env/bin/python ...
- For running simulations, use the AMUSE launcher instead of plain `python3`:
      /home/boris/amuse/amuse.sh file.py
  It sets `PYTHONPATH` to the AMUSE sources and runs the venv interpreter.
  It does not activate the venv, so installing packages requires
  `/home/boris/Amuse-env/bin/pip`. Run it from the directory the script
  expects (see below).
- Do not install packages or modify the venv without asking.
- Several modules depend on the working directory:
      Codes/         -> `from Gravity import Gravity`
      Codes/Bridge/  -> `import Bridge`, `import kick_f`, `import Accretion`
      Analysis/      -> `import directories_dict`, `from tools...`, `from snapshot...`

## Rules for documentation work

Applies to `scribe`, `mapper` and `physicist`:
- Document, do not refactor: only docstrings, comments and files under `docs/`.
- Never change signatures, default values, numerical constants or call order.
- Never rename or delete module-level names; other files import them.
  Check first: `git grep -nw <name>`.
- Do not copy or document the third-party sources in `Codes/Bridge`
  (`*.f90`, `*.cu`). They are not part of this repository and are pending
  permission. Document only the Python interface that wraps them.
- Write docstrings and documentation in English.
- One commit per module, e.g. `docs: document Gravity.py`.

## Rules for cleanup work

Separate phase; never mix cleanup and documentation in one commit:
- Removing a module-level name requires proof: `git grep -nw <name>` plus
  `grep -rn <name>` over the workspace, including untracked scripts.
- Only function-local unused variables are safe to delete: `ruff check --select F841`.
- One commit per removal, so every change is individually revertible.
- Run `debug` (syntax + imports) after each removal.

## Known broken local imports

Real problems, to be fixed or reported, never documented as working:

- `Codes/Ph4_Gravity.py` imports `Analysis.tools.get_data`, which does not exist
  (`core_center_vel` is defined in `Codes/core_center_vel.py` and re-exported
  by `Codes/Bridge/NewTiger.py`).
- `Analysis/mesc_ebh_ncoll.py` and `Analysis/print_MMO.py` import
  `tools.statistic_sim`, which does not exist.
- `Analysis/adaptive_tstep_plot.py` imports `tools.plot`, which does not exist.
- `Analysis/velocity_prof.py` imports `tools.velocity_dispersion`, which does
  not exist.
- `Analysis/submit_save_lrad_10.py` is a bash script with a `.py` extension.

`import kick_f` and `import Accretion_f` are expected: they are compiled
extensions excluded from git.

## Frozen symbols

Do not rename or remove these without a repo-wide search:

- `Analysis/directories_dict.py`: every `Model_*` dict (~17 importing files).
- `Codes/Bridge/NewTiger.py`: `core_center_vel` (re-exported from
  `Codes/core_center_vel.py`).
- `Analysis/print_state.py`: `get_data_from_stars_particles`.

When documenting them, add: `# FROZEN: imported by <files>`.

## Verification

- Syntax: `/home/boris/Amuse-env/bin/python -m compileall -q Codes Analysis`
- Lint: `/home/boris/Amuse-env/bin/ruff check --select F401,F811,F821,F841 Codes Analysis`
- Never run a full simulation unless explicitly asked. Smoke tests must use
  small `n_gas`/`n_stars`, a short `t_end`, and `path_write` under
  `/tmp/opencode/`. Never write into `Analysis/output/`.
- Never run `submit_*.sh` or `sbatch`.

## Git

- `main` tracks `origin/main` at `github.com/BorisCG/Gas_in_cluster`.
- Commit messages in English, imperative mood.
- `Analysis/output/` and `Analysis/submit_plots/` are intentionally untracked.
