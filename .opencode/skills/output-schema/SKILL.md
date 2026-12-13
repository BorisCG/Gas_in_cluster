---
name: Simulation output schema
description: Catalog of files written by Codes and consumed by Analysis (snapshots, sim_data CSVs, columns, units, header quirks). The Codes-Analysis contract
---

# Simulation output schema

This is the contract between the two halves of the project. Document it, read
it, but never rename columns or files: existing analysis code reads them.

## Path convention

`path_write` must end with `/`. The code concatenates
`self.path + 'gas_0'` and `self.path + 'sim_data/...'`, so a missing slash
silently writes into the parent directory.

`sim_data/` is created with `os.makedirs(..., exist_ok=True)` by the code that
owns it. All CSV files are opened in append mode and the header is written only
when `tell() == 0`, so restarting a simulation in the same directory appends
rows without duplicating the header.

## Particle snapshots (HDF5)

Written with `write_set_to_file(..., format='hdf5', timestamp=...)`.

| File | Written by | Content |
| --- | --- | --- |
| `gas_0`, `stars_0` | `gas_stars_plummer.initialize_gas_stars_plummer` | initial conditions |
| `gas_<N>`, `stars_<N>` | `Fi_gas`, `Ph4_Gravity`, `NewTiger` | snapshot N = `last_snap` |
| `restart_gas`, `restart_stars` | same classes, on restart | state at `t_now` |

`N` is an integer without zero padding: `gas_10` sorts after `gas_2`
alphabetically, which is why `snapshot_reader.sort_files` sorts by length.

## `sim_data/snapshot_info.csv`

This file has **four different column sets** depending on the driver:

| Producer | Columns |
| --- | --- |
| `Fi_gas` | `N_Snap,time_sph_yr,maximum_density_gas [g*cm^-3]` |
| `Ph4_Gravity` | `N_Snap,Time_nbody_yr,min_stars_tstep_yr,max_stars_tstep_yr,block_tsteps,sync_time_s,total_steps` |
| `Petar_Gravity` | `N_Snap,Time_nbody_yr,code_tstep_yr,r_bin_Rsun,r_out_Rsun,r_search_min_Rsun,ratio_r_cut` |
| `NewTiger` | `N_Snap,time_sph_yr,time_nbody_yr,maximum_density_gas [g*cm^-3]` |

`SnapshotReader.get_snapshot_index` requires `N_Snap` and accepts either
`time_nbody_yr` or `Time_nbody_yr`. That case difference is handled in code and
must be documented, not "fixed" by renaming.

## Other `sim_data` files

| File | Producer | Columns |
| --- | --- | --- |
| `escaping_info.csv` | `Ph4_Gravity`, `NewTiger` | `N_snap,time_sim_yr,desc_pc,Index,mass_MSun,x_pc,y_pc,z_pc,vx [m/s],vy [m/s],vz [m/s],radius_RSun,Epot [m**2*s**-2],Ek [m**2*s**-2]` |
| `collision_info.csv` | `Gravity` | `Sim_time_yr,mass_MSun,x_pc,y_pc,z_pc,vx_km_s,vy_km_s,vz_km_s,rad_RSun,index,status` |
| `collision_energy_loss.csv` | `Gravity` | `Sim_time_yr,Ek_ini_J,Ek_f_J,dif_Ek_perc,Ep_ini_J,Ep_f_J,dif_Ep_perc` |
| `adaptive_tstep.csv` | `NewTiger` | `N_Snap,Gas_tstep_yr,min_stars_tstep_yr,max_stars_tstep_yr,tff_gas_yr,dt_coup_yr,time_sim_yr` |
| `synchronization.csv` | `NewTiger` | `N_snap,time_sim_yr,t_nbody_ini_yr,t_sph_ini_yr,t_nbody_fin_yr,t_sph_fin_yr,Sync_bool` |
| `kdk_info.csv` | `NewTiger` | `N_Snap,t_kick_s,t_drift_s,t_copy_s,t_loop_s,In_sync,time_sim_yr` |
| `parameters_code.txt` | `Fi_gas` | AMUSE parameter dump, free text |
| `parameters_codes.txt` | `NewTiger` | both codes, free text |
| `Initial_parameters.txt` | `Ph4_Gravity` | AMUSE parameter dump, free text |

## Consumers

- `Analysis/snapshot/snapshot_reader.py`: reads `snapshot_info.csv`; requires
  `N_Snap`; creates `analysis/` inside the simulation directory.
- `Analysis/tools/mass_info.py`: reads `collision_info.csv`.
- `Analysis/plot_utils/timestep.py`: reads `adaptive_tstep.csv`.
- `Analysis/print_MMO.py`: reads `adaptive_tstep.csv` and `snapshot_info.csv`.

## Rules for documenting this

- State the unit of every column. The current headers mix styles:
  `_yr`, `_MSun`, `vx [m/s]`, `Epot [m**2*s**-2]`, and columns with no unit.
- Do not rename files or columns, not even to fix `N_snap`. Mark the
  inconsistency as `FROZEN` with a note about who depends on it.
- When a docstring claims an output, verify the literal string in the code.
- Record in `docs/reference/output-files.md`, one section per file, with
  producer, consumer and columns.
