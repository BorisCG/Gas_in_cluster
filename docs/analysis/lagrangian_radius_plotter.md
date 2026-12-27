# Analysis/plot_utils/lagrangian_radius_plotter.py

Plotting utilities for saved Lagrangian-radii HDF5 products.

## Functions

- `_extract_lagrangian_radii_data(filename)`
  Reads a saved `LagrangianRadii*.hdf5` file directly, sorts rows by
  timestamp, and returns `(mass_fractions, lagrangian_radii, timestamps)`.
- `plot_lagrangian_radii_simple(filename, ax, length_unit=units.pc,
  colormap=cm.viridis, mass_fractions=...)`
  Plots selected `Lrad_*` curves from one HDF5 file on a caller-supplied
  axis, adds default mass-fraction labels, and returns that axis. Axis
  labels, scales, limits, title and saving are left to the caller.
- `plot_lagrangian_radii_comparison(filenames_list, fig, axes,
  simulation_labels, length_unit=units.pc, colormap=cm.viridis,
  mass_fractions=...)`
  Draws one stacked comparison panel per HDF5 file onto caller-created
  `fig`/`axes` and returns `(fig, axes, simulation_data)`.

The path parameters are now complete file paths, not directory prefixes.

## Test data and plots

A 20-point Lagrangian-radii product was generated from
`Simulation/Model_B_test/` and copied into two temporary simulation
directories. Final test plots:

- `/tmp/opencode/lrad_plot_test/final_simple_plot.png`
- `/tmp/opencode/lrad_plot_test/final_comparison_plot.png`

Earlier generated plots:

- `/tmp/opencode/lrad_plot_test/simple_plot.png`
- `/tmp/opencode/lrad_plot_test/comparison_plot.png`

Tests with the current API:

```text
simple with full file path:
  lines = 4
  labels = 10%, 30%, 50%, 90%

simple with subset/reordered mass_fractions [0.5, 0.1]:
  lines = 2
  labels = 10%, 50%

comparison with full file paths and caller-created fig/axes:
  returned fig, axes, simulation_data
  lines per axis = [4, 4]
  top-axis labels = 10%, 30%, 50%, 90%

comparison with length_unit=units.AU:
  first y value = 346.1047 AU (matches pc -> AU conversion)
```

## Remaining issues

- `plot_lagrangian_radii_simple` does not add a legend. The curves carry
  labels like `10%`, `30%`, etc., but the caller must call `ax.legend()` if a
  legend is desired; this keeps legend placement/style in the user script.
- `plot_lagrangian_radii_comparison` does not display
  `simulation_labels` on the panels; the labels are only keys in
  `simulation_data`. Caller scripts can set panel titles after the call if
  desired, or the function could use `ax.set_title(label)`.
- For a single comparison panel, a single `Axes` is converted to a list and
  returned as a list; callers should be aware the return type varies between
  single and multiple axes.
- `amuse.datamodel.Particles` and `matplotlib.pyplot` are imported but
  unused; `ruff` reports both as `F401`.

## Design

The plotting functions now focus on extracting and drawing the Lagrangian
radii. Configuration such as titles, panel labels, axis scales, limits,
saving and displaying is left to the caller script, which owns the figure
and axes. Curve labels for mass fractions remain in the plotter because they
are intrinsic to the plotted series.
