# Analysis/plot_utils/timestep_plotter.py

Plotting utility for the star and gas timestep evolution written by
`NewTiger`.

## Function

- `plot_timestep_evolution(snapshot_reader, first_index=0, y_lim=None,
  x_lim=None, use_log_x=False)`
  Reads `<simulation_path>/sim_data/adaptive_tstep.csv` starting at row
  `first_index`, plots the minimum and maximum star timesteps, the gas
  timestep, the gas free-fall time and a dashed reference line at the maximum
  selected gas timestep, and returns `(fig, ax)`.

## Inputs and units

- Input source: `sim_data/adaptive_tstep.csv`.
- Columns used: `time_sim_yr`, `min_stars_tstep_yr`,
  `max_stars_tstep_yr`, `Gas_tstep_yr`, `tff_gas_yr`.
- The x-axis is simulation time in `Myr` (`time_sim_yr / 1e6`).
- The y-axis is timestep/time in `yr` on a logarithmic scale.
- `x_lim` is expressed in `Myr`; `y_lim` in `yr`.
- The function does not save or close the figure; the caller owns `(fig, ax)`.

## Test result

Tested with `Simulation/Model_B_test/`:

```text
returned types: Figure, Axes
plotted lines: 5
labels: Δt_stars,min; Δt_stars,max; Δt_gas; t_ff,gas; Δt_gas,max
x label: Simulation Time [Myr]
y label: log Δt [yr]
scales: x=linear (default), y=log
first_index=10, use_log_x=True -> xscale=log, requested limits applied
```

`x_lim=(0, 50)` with `use_log_x=True` produces a Matplotlib warning because
zero is not positive on a logarithmic axis; the positive upper limit is still
applied.

## Naming

The module was renamed from `timestep.py` to `timestep_plotter.py` to follow
the `*_plotter.py` convention used by the other modules in `plot_utils/`.
The function name `plot_timestep_evolution` is unchanged.
