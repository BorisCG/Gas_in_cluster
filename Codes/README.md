# Codes

Simulation drivers and support modules for the coupled gas and star cluster
simulations. They read initial conditions or restart snapshots and write HDF5
particle snapshots plus CSV metadata under a caller-supplied output path.
`Analysis/` consumes those files.

Detailed per-module documentation is in `docs/codes/`:

- `docs/codes/gravity.md`
- `docs/codes/ph4_gravity.md`
- `docs/codes/bridge.md`
- `docs/codes/newtiger.md`

Installation instructions are in `INSTALL.md`.

## Method overview

- `Gravity` wraps an initialized AMUSE N-body code (`ph4`) and manages
  collisions between stars that have a physical radius. It detects and merges
  colliding stars using a sticky-sphere model, conserving total mass and
  linear momentum and rescaling the surviving radius.
- `Ph4Gravity` drives a standalone PH4 star cluster through `Gravity` and adds
  escape checking. Escaping stars are marked (`escaped = True`) and logged to
  `sim_data/escaping_info.csv`; with `--ConserveEscaped 1` they remain in the
  simulation as tagged particles, while `--ConserveEscaped 0` selects removal.
- `NewBridgeGasStars` in `Codes/Bridge/NewTiger.py` couples `Gravity` (stars)
  with AMUSE Fi (SPH gas) using the `Bridge` kick-drift-kick scheme (a
  second-order leapfrog integrator). Each bridge step applies a half kick,
  drifts both codes independently, and applies the trailing half kick. It also
  performs escape checking and updates a global adaptive timestep from the gas
  free-fall time and gas-star coupling timescales.

## Contents

| File | Role |
| --- | --- |
| `gas_stars_plummer.py` | Generates Plummer gas and star initial conditions and writes `gas_0` and `stars_0`. |
| `Fi_gas.py` | Standalone SPH gas driver (`NewGasCode`) using AMUSE `fi`; writes `gas_0`, `gas_<N>`, and gas metadata. |
| `Ph4_Gravity.py` | Standalone N-body star cluster driver (`Ph4Gravity`) using AMUSE `ph4` through `Gravity`. |
| `Gravity.py` | Adapter around an initialized AMUSE gravity code with sticky-sphere collision handling. |
| `core_center_vel.py` | Density-weighted core center and velocity helper. |
| `Bridge/Bridge.py` | Python interface for the kick-drift-kick gas-star coupling kernels. |
| `Bridge/NewTiger.py` | Main coupled SPH + N-body driver (`NewBridgeGasStars`). |
| `test/` | Standalone runtime tests for `Gravity`, `Ph4_Gravity`, the bridge, and synchronization. |

## Environment and dependencies

The simulation code requires Python 3 and AMUSE with the `fi` (SPH) and `ph4`
(N-body) community codes available. Follow `INSTALL.md` to install the
prerequisites, build AMUSE `v2023.4.0`, and prepare the bridge extensions.

Run AMUSE scripts through the `amuse.sh` launcher produced by the AMUSE build,
not through the system `python3`. The path below is a placeholder for your
AMUSE installation:

```bash
/path/to/amuse/amuse.sh file.py [options]
```

The launcher adds the AMUSE sources to `PYTHONPATH`, preserves existing
`PYTHONPATH` entries, and runs the Python interpreter used for the AMUSE
build.

The coupled bridge requires the compiled extensions in `Codes/Bridge/`
(`kick_f` and `kick_gpu.so`). They are external, third-party artifacts not
tracked by this repository, and only the Python interface in
`Codes/Bridge/Bridge.py` is documented here. Importing `Bridge` requires both
extensions to be present. See `INSTALL.md` for their installation boundary.

Working-directory and import requirements:

- `Ph4_Gravity.py` uses local imports `Gravity` and `core_center_vel`, so run
  it from `Codes/` or keep `Codes/` on `sys.path`.
- `NewTiger.py` imports `Codes.Gravity`, `Codes.gas_stars_plummer`,
  `Codes.core_center_vel`, and `Bridge`; both the repository root and
  `Codes/Bridge` must be importable. From the repository root, set
  `PYTHONPATH=.` and run `Codes/Bridge/NewTiger.py` (the script directory adds
  `Codes/Bridge` automatically).
- `Fi_gas.py` only needs the AMUSE environment.
- `Codes/test/` scripts add the repository root, `Codes/`, and
  `Codes/Bridge/` to `sys.path` themselves; run them from the repository root.

## Output path convention

Every driver receives `--path` (internally `path_write`). The value must end
with `/`: the code concatenates it with names such as `gas_0` and
`sim_data/snapshot_info.csv`. If the trailing slash is missing, files are
written into the parent directory.

On a fresh run, drivers create `<path>` if needed and create
`<path>sim_data/`. Existing files are not deleted; CSV logs are opened in
append mode and headers are written only when a file is empty. A restart
(`--Restart 1`) reads the latest numbered snapshot in `<path>` and continues
at its stored timestamp.

Typical output layout for `NewTiger.py`:

```text
<path>/
  gas_0, stars_0                 initial conditions
  gas_<N>, stars_<N>             evolution snapshots
  sim_data/
    snapshot_info.csv
    escaping_info.csv
    adaptive_tstep.csv
    synchronization.csv
    kdk_info.csv
    collision_info.csv
    collision_energy_loss.csv
    parameters_codes.txt
```

Standalone `Fi_gas.py` and `Ph4_Gravity.py` write their own subsets of these
files (`parameters_code.txt`, `Initial_parameters.txt`, `gas_<N>` or
`stars_<N>`, and the corresponding CSVs).

## Initial conditions

`gas_stars_plummer.initialize_gas_stars_plummer` creates a two-component
Plummer model:

```python
initialize_gas_stars_plummer(
    path, n_gas, n_stars, converter, gas_fraction, total_mass, r_stars
)
```

- `path` must end with `/`.
- Gas particle mass is `(total_mass / n_gas) * gas_fraction`.
- Star particle mass is `(total_mass / n_stars) * (1 - gas_fraction)`.
- Stars receive radius `r_stars`; `converter` sets the n-body-to-SI mapping
  shared by both codes.
- Writes `gas_0` and `stars_0` with timestamp `0 yr` and returns the two
  particle sets.

`NewBridgeGasStars`, `Ph4Gravity`, and `NewGasCode` use the same
`nbody_system.nbody_to_si(total_mass, r_scale)` convention for their
converters.

## Command-line configuration

Each runnable script exposes `new_option_parser()` using AMUSE's
`OptionParser`, so unit-bearing options are entered as plain numbers with the
unit named in the help text. Print the authoritative list with `--help`:

```bash
cd /path/to/Gas_in_cluster
PYTHONPATH=. /path/to/amuse/amuse.sh Codes/Bridge/NewTiger.py --help

cd Codes
/path/to/amuse/amuse.sh Ph4_Gravity.py --help
/path/to/amuse/amuse.sh Fi_gas.py --help
```

### Coupled bridge: `Codes/Bridge/NewTiger.py`

Common options and defaults from `new_option_parser()`:

| Option | Default | Unit / meaning |
| --- | --- | --- |
| `--path` | `''` | Output directory prefix; must end with `/`. |
| `--Mtot` | `1e5` | Total gas + star mass, `MSun`. |
| `--rscale` | `1.0` | Virial/scale radius, `pc`. |
| `--epsnb` | `10.0` | N-body and coupling softening, `AU`. |
| `--Ngas` | `10000` | Number of SPH gas particles. |
| `--Nstars` | `1000` | Number of star particles. |
| `--gasfrac` | `0.1` | Fraction of total mass in gas. |
| `--rstars` | `4.7` | Initial stellar radius, `RSun`. |
| `--gamma` | `5/3` | Gas polytropic index. |
| `--fcoup` | `1.0` | Coupling parameter for gas timesteps. |
| `--tend` | `1.0` | End time, `Myr`. |
| `--dt_snap` | `1.0` | Snapshot interval, `nbody_system.time`. |
| `--dt_bridge` | `1.0` | Maximum bridge timestep, `nbody_system.time`. |
| `--tstep_param` | `1.0` | Initial KDK timestep scaling: `gas_tstep / 2**tstep_param`. |
| `--Restart` | `0` | Restart from the latest snapshot (`0` or `1`). |
| `--ConserveEscaped` | `0` | Keep escaped stars in the code (`0` or `1`). |
| `--gpu` | `0` | Use GPU bridge kernels (`0` or `1`). |
| `--mode_nbody` | `cpu` | PH4 execution mode (`cpu` or `gpu`). |
| `--n_workers` | `8` | PH4 CPU workers. |
| `--iter_restart` | `200` | Maximum KDK iterations before a code restart. |
| `--random_seed` | `2025` | NumPy random seed. |

Small illustrative run. Use test-sized values and a scratch directory such as
`/tmp/gas_in_cluster_smoke/` for smoke tests; production runs use larger
`Ngas`/`Nstars` and longer `tend`:

```bash
cd /path/to/Gas_in_cluster
PYTHONPATH=. /path/to/amuse/amuse.sh Codes/Bridge/NewTiger.py \
  --path /tmp/gas_in_cluster_smoke/newtiger/ \
  --Mtot 100 --rscale 0.001 --gasfrac 0.1 \
  --Ngas 20 --Nstars 20 --rstars 50 \
  --tend 0.001 --dt_snap 0.0005 --dt_bridge 0.0005 \
  --random_seed 2025
```

### Standalone N-body: `Codes/Ph4_Gravity.py`

Options and defaults from `new_option_parser()`:

| Option | Default | Unit / meaning |
| --- | --- | --- |
| `--path` | `''` | Output directory prefix; must end with `/`. |
| `--Mtot` | `1e5` | Stellar mass, `MSun`. |
| `--rscale` | `1.0` | Virial/scale radius, `pc`. |
| `--Nstars` | `1000` | Number of stars. |
| `--rstars` | `4.7` | Initial stellar radius, `RSun`. |
| `--tend` | `1.0` | End time, `Myr`. |
| `--dt_output` | `1.0` | Evolution chunk per loop, `nbody_system.time`. |
| `--dt_snap` | `1.0` | Snapshot interval, `nbody_system.time`. |
| `--Restart` | `0` | Restart from the latest `stars_<N>` (`0` or `1`). |
| `--ConserveEscaped` | `0` | Keep escaped stars in the code (`0` or `1`). |
| `--mode_nbody` | `cpu` | PH4 execution mode (`cpu` or `gpu`). |
| `--n_workers` | `8` | PH4 CPU workers. |
| `--iter_restart` | `200` | Loop iterations before code restart. |
| `--random_seed` | `2025` | NumPy random seed. |

Example:

```bash
cd /path/to/Gas_in_cluster/Codes
/path/to/amuse/amuse.sh Ph4_Gravity.py \
  --path /tmp/gas_in_cluster_smoke/ph4/ \
  --Mtot 100 --rscale 0.001 --Nstars 20 --rstars 50 \
  --tend 0.001 --dt_output 0.001 --dt_snap 0.0005
```

### Standalone SPH gas: `Codes/Fi_gas.py`

Options and defaults from `new_option_parser()`:

| Option | Default | Unit / meaning |
| --- | --- | --- |
| `--path` | `''` | Output directory prefix; must end with `/`. |
| `--Mtot` | `1e5` | Total mass, `MSun`. |
| `--rscale` | `1.0` | Virial/scale radius, `pc`. |
| `--Ngas` | `10000` | Number of SPH particles. |
| `--gamma` | `5/3` | Gas polytropic index. |
| `--tend` | `1.0` | End time, `Myr`. |
| `--dt_snap` | `1.0` | Snapshot interval, `nbody_system.time`. |
| `--Restart` | `0` | Restart from the latest `gas_<N>` (`0` or `1`). |
| `--iter_restart` | `200` | Maximum iterations before code restart. |
| `--random_seed` | `2025` | NumPy random seed. |

Example:

```bash
cd /path/to/Gas_in_cluster/Codes
/path/to/amuse/amuse.sh Fi_gas.py \
  --path /tmp/gas_in_cluster_smoke/fi/ \
  --Mtot 100 --rscale 0.001 --Ngas 20 \
  --tend 0.001 --dt_snap 0.0005
```

## Python-class use

The scripts are thin wrappers around classes that can be imported for
programmatic runs:

- `NewBridgeGasStars(...)` in `Codes/Bridge/NewTiger.py`: call `setup(...)`,
  then `evolve_model(t_end=..., dt_snapshot=..., dt_bridge=...)`.
- `Ph4Gravity(...)` in `Codes/Ph4_Gravity.py`: call `setup(...)`, then
  `evolve_model(t_end=..., dt_output=..., dt_snapshot=...)`.
- `NewGasCode(...)` in `Codes/Fi_gas.py`: call `setup()`, then
  `evolve_model(t_end=..., dt_snapshot=...)`.
- `Gravity(gravity_code, bodies, t_start, path)` in `Codes/Gravity.py`: wraps
  an already initialized AMUSE gravity code and adds collision handling.

All classes expect AMUSE quantities for dimensional arguments and an output
`path` ending with `/`. `NewBridgeGasStars` and `Ph4Gravity` stop their AMUSE
codes at the end of `evolve_model`; read energies or particle sets before that
call returns when needed.

## Tests

The standalone tests use small systems, write to temporary directories under
`/tmp/`, and remove their output afterwards:

```bash
cd /path/to/Gas_in_cluster
/path/to/amuse/amuse.sh Codes/test/test_gravity.py
/path/to/amuse/amuse.sh Codes/test/test_ph4.py
/path/to/amuse/amuse.sh Codes/test/test_bridge.py
/path/to/amuse/amuse.sh Codes/test/test_bridge_sync.py
```

Do not run full simulations or cluster `submit_*.sh` scripts for routine
checks. Keep scratch outputs under `/tmp/` and do not write into
`Analysis/output/`.
