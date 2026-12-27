# Analysis/plot_utils/mass_evolution_plotter.py

Plotting utilities for stellar mass-component evolution and collision
histories.

## Functions

- `_extract_mass_evolution_data(filename)`
  Reads a `Mass_info.hdf5` file, sorts rows by timestamp and returns
  `(timestamps, total_mass, escaped_mass, black_hole_mass, nsc_mass,
  cmo_mass)`.
- `plot_cluster_mass_evolution(snapshot_reader, filename)`
  Builds three stacked panels for one simulation: normalized
  total/NSC/escaped/MMO mass evolution, conserved/deleted collision masses
  versus time on a logarithmic axis, and escaped mass versus MMO mass.
  Returns `(fig, (ax0, ax1, ax2))`.
- `plot_simulation_dynamics_comparison(snapshot_reader_list, filename_list,
  simulation_labels)`
  Builds four stacked comparison panels: normalized escaped mass, normalized
  cumulative collisions (all and MMO), black-hole efficiency and MMO mass.
  Returns `(simulation_data, fig, axes)`.

## Units and styling

- Times are plotted in `Myr`; masses in `MSun`; normalized ratios are
  dimensionless.
- Both functions create their own figures and use specific titles, legends,
  colors and grid styling appropriate for mass-evolution diagnostics.
- The first panel of `plot_cluster_mass_evolution` uses a four-column legend
  (`ncol=4`); the other panel legends remain unchanged.
- Saving, final figure styling and axis limits are left to the caller. The
  shared x-axis limit adjustment code was removed.

## Test results

Generated a 20-snapshot `Mass_info.hdf5` from `Simulation/Model_B_test/` with
`save_mass_info_sequential` and copied it to a second temporary directory for
comparison.

```text
plot_cluster_mass_evolution (three-panel version):
  returned Figure and 3 Axes
  lines per axis: [4, 3, 3]
  ylabels:
    Normalized mass
    Mass [MSun]
    Mass [MSun]
  final xlabel: Time [Myr]
  middle panel x tick labels hidden; bottom panel x tick labels visible

plot_simulation_dynamics_comparison:
  returned simulation_data keys: ['sim_A', 'sim_B']
  returned Figure and 4 Axes
  lines per axis: [2, 4, 2, 2]
  ylabels:
    M_esc/M
    N_coll/N
    epsilon_BH
    M_BH (MSun)
```

Generated plots:

- `/tmp/opencode/mass_evo_plot_test/mass_evolution_cluster_3panel.png`
- `/tmp/opencode/mass_evo_plot_test/mass_evolution_cluster_legend4.png`
- `/tmp/opencode/mass_evo_plot_test/mass_evolution_comparison.png`
- `/tmp/opencode/mass_evo_compare_test/mass_evolution_comparison_distinct.png`

The last comparison plot was generated with two distinct synthetic variants
of Model B test data (different escaped mass, MMO mass and collision history);
it verifies that the two simulation colors and collision curves are
distinguishable. The earlier comparison plot used the same simulation for
both labels, so its curves overlapped.

## Notes

- In the three-panel `plot_cluster_mass_evolution`, only the middle panel's
  x-tick labels are hidden; the bottom panel keeps its time-axis labels.
- `plot_simulation_dynamics_comparison` was verified with two distinct
  synthetic Model B test variants; their escaped-mass curves end at
  normalized values `0.0060` and `0.0102`, so the colors are distinguishable.
- `plot_simulation_dynamics_comparison` validates that all three input lists
  have equal length.
- It consumes `get_collision_history` from `tools.collisions`; the fifth
  returned value (MMO collision-tree counts) is currently ignored.
- The comparison function creates and returns its own figure/axes, unlike the
  Lagrangian comparison plotter which accepts caller-created axes. Axis
  limits and saving are left to the caller in both cases.
