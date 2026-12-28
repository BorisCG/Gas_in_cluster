# Installation

This page describes how to install the AMUSE environment used by `Codes/`.
The simulation drivers require Python 3 and AMUSE with the `fi` (SPH) and
`ph4` (N-body) community codes available.

AMUSE project links:

- Website: <https://www.amusecode.org>
- Documentation: <https://amuse.readthedocs.io>
- Source code: <https://github.com/amusecode/amuse>

## AMUSE version

The simulations in this repository were run with the AMUSE `v2023.4.0`
release branch, which provides the `fi` and `ph4` code versions used here.
Newer AMUSE releases have different build and code configurations, so use
the same branch unless you are prepared to adapt the build:

```bash
git clone --branch v2023.4.0 https://github.com/amusecode/amuse.git
```

If you omit `--branch v2023.4.0`, Git clones the latest available version.
The upstream AMUSE README also documents `pip install amuse` for the latest
release; for this project, build `v2023.4.0` from source as described below
so that the `fi` and `ph4` code versions match the simulation setup.

## Prerequisites

AMUSE needs a C/C++ and Fortran 90 compiler, Python 3 with `pip` and
`virtualenv`/`venv`, HDF5, and an MPI implementation (OpenMPI or MPICH).
The following packages are needed for optional codes such as `fi` and `ph4`
and for the analysis scripts.

On Ubuntu/Debian:

```bash
sudo apt-get install build-essential gfortran python3-dev git
sudo apt-get install libopenmpi-dev openmpi-bin
sudo apt-get install libgsl-dev cmake libfftw3-3 libfftw3-dev
sudo apt-get install libgmp3-dev libmpfr6 libmpfr-dev
sudo apt-get install libhdf5-serial-dev hdf5-tools
sudo apt-get install libblas-dev liblapack-dev
sudo apt-get install python3-venv python3-pip
```

This installation uses OpenMPI. The AMUSE documentation describes equivalent
setups for MPICH and for other Linux distributions and macOS.

## Python virtual environment

Create and activate a virtual environment, then upgrade `pip` and install the
Python packages needed by AMUSE and the project:

```bash
python3 -m venv Amuse-env
. Amuse-env/bin/activate
pip install --upgrade pip
pip install numpy scipy pandas matplotlib h5py mpi4py pytest docutils
```

Python 3.12 was used for the current installation; AMUSE `v2023.4.0` requires
Python 3.7 or newer. If your workflow uses a pinned `requirements.txt`, install
it with `pip install -r requirements.txt`; if a package fails to build from the
pinned versions, install that package separately or comment it out until the
remaining environment is working.

## Building AMUSE from source

With the virtual environment active:

```bash
cd amuse
./configure --enable-cuda
make
```

Omit `--enable-cuda` for a CPU-only installation. GPU support also requires a
working CUDA toolkit with `nvcc`. Other configuration options are described in
the AMUSE documentation.

A successful configuration ends with:

```text
configure: Configuration done. Configuration written to config.mk
```

`make` prints the list of codes that compiled successfully and those that did
not. A single code can be rebuilt with:

```bash
make <code>.code
```

For example, the drivers in this repository use `fi.code` and `ph4.code`.

After compilation, the AMUSE directory contains `amuse.sh`. Use this launcher
to run Python scripts against the compiled AMUSE installation; it sets
`PYTHONPATH` to the AMUSE sources and runs the Python interpreter used for the
build. The path `/path/to/amuse` below is a placeholder:

```bash
/path/to/amuse/amuse.sh script.py [options]
```

Running `amuse.sh` without a script starts that Python interpreter
interactively.

## Bridge compiled extensions

`Codes/Bridge/Bridge.py` imports the compiled extension `kick_f` and loads
`kick_gpu.so`. Both files must exist in `Codes/Bridge/` before the bridge or
the coupled driver can be imported.

The compiled bridge extensions are built from external third-party sources.
Those sources are not part of this repository (permission is pending), and
the compiled `.so` files are excluded by `Codes/Bridge/.gitignore`. Do not add
the third-party sources or compiled artifacts to Git. On the original cluster,
the ignored local script `Codes/Bridge/compile.sh` holds the
environment-specific build commands; use it or the external source
documentation when you have access to those sources. Only the Python interface
in `Codes/Bridge/Bridge.py` is documented in this repository.

## Running a simulation

From the repository root, keep both the repository root and `Codes/Bridge` on
the import path. The script directory adds `Codes/Bridge`; setting `PYTHONPATH=.`
adds the repository root:

```bash
cd /path/to/Gas_in_cluster
PYTHONPATH=. /path/to/amuse/amuse.sh Codes/Bridge/NewTiger.py --help
```

For the standalone PH4 driver, run from `Codes/`:

```bash
cd /path/to/Gas_in_cluster/Codes
/path/to/amuse/amuse.sh Ph4_Gravity.py --help
```

For the standalone gas driver:

```bash
cd /path/to/Gas_in_cluster/Codes
/path/to/amuse/amuse.sh Fi_gas.py --help
```

See `Codes/README.md` for the option tables, examples, output layout, and
working-directory requirements.

## Local job helper

For repeated runs it is convenient to wrap the launcher in a shell script.
Use your own absolute paths and output file:

```bash
#!/bin/bash

ulimit -s unlimited

export OMP_NUM_THREADS=4
export OMPI_MCA_rmaps_base_oversubscribe=yes
export OMPI_MCA_mpi_warn_on_fork=0

output_file="/path/to/output.txt"

mpirun -n 1 --oversubscribe \
    /path/to/amuse/amuse.sh /path/to/Gas_in_cluster/Codes/Bridge/NewTiger.py \
    > "$output_file"
```

The `export` lines configure OpenMP and OpenMPI; `mpirun` allows MPI-parallel
runs when the script supports them. Keep outputs outside `Analysis/output/`
unless you intentionally want to write produced analysis files there.
