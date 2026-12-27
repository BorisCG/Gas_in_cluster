---
name: Naming and units
description: Identifier, file and plot-label conventions for this project, derived from the existing code. Codifies current practice; never triggers mass renames
---

# Naming and units

These conventions describe the existing code. They apply to new code and to
documentation. **Never rename existing identifiers to match them**: renames
break the bridge, the analysis drivers and reproducibility of published results.

## Identifiers

- `snake_case`, English, verbs for functions (`compute_*`, `get_*`, `plot_*`,
  `save_*`).
- Classes in `CamelCase`: `Gravity`, `Ph4Gravity`, `SnapshotReader`,
  `NewBridgeGasStars`.
- Existing compact physics names stay as they are: `mstar`, `xgas`, `eps_nb`,
  `Cf_coup`, `tff_gas`, `n_gas`, `n_stars`.
- Private helpers start with `_` only in new code. Do not add underscores to
  existing functions.

## Units in code

Suffix in the identifier, matching the CSV convention already in use:

| Quantity | Suffix | Example |
| --- | --- | --- |
| time | `_yr` | `Sim_time_yr`, `t_end_yr` |
| mass | `_MSun` | `mass_MSun` |
| radius/length | `_pc`, `_RSun`, `_AU` | `radius_RSun`, `desc_pc` |
| velocity | `_km_s` or `_m_s` | `vx_km_s` |
| energy | `_J` | `Ek_ini_J` |

When the value is an AMUSE quantity, the suffix is not needed; the unit is in
the object. Say so in the docstring (see `docstring-conventions`).

## Columns and files

- Column names are part of the `Codes`-`Analysis` contract. Do not rename them,
  even to fix `N_Snap` / `N_snap`. See `output-schema`.
- Snapshot files: `gas_<N>`, `stars_<N>`, no padding.
- Directories in `Analysis/legacy/directories_dict.py` end with `/`.

## Plot labels

- `r [pc]`, `M [kg]`, `v [km/s]`, `t [Myr]`.
- Solar masses in labels: `$M_\odot$`; in code and columns: `MSun`.
- Gas and stars always with the same colours across figures; state the choice in
  the first figure of each script.
- Title includes model and snapshot time, not the file name.

## What not to do

- No mass renames "for consistency".
- No translation of identifiers to Spanish.
- No unit suffixes in docstrings and unitless names at the same time: pick one
  per value and be consistent.
