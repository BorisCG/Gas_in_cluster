# Analysis/plot_utils/star_field_plotter.py

Sky-like visualisations of stellar positions and projected velocity fields.

## Functions

- `plot_star_positions(snapshot_reader, index, ax, zoom, ...)`
  Draws pale-yellow star points on a dark background. Supports a static 2D/3D
  `center` or a raw automatic centre via `method_center='density_center'`,
  `'com'` or `'bound_com'`. Returns the supplied `ax`.
- `plot_star_velocities(snapshot_reader, index, ax, zoom, ...)`
  Draws velocity arrows coloured by the 3D speed, with an automatic colorbar.
  Only particles with projected speed greater than 10% of their 3D speed are
  drawn. Arrow length grows from one third of the reference length near the
  threshold to the full length for in-plane motion. Supports the same centre
  options as `plot_star_positions`.
- `plot_snapshot_sequence(snapshot_reader, snapshot_indices, plot_function,
  save_path, ...)`
  Creates one figure per snapshot, calls a single-snapshot plotting function,
  saves it and closes the figure. It can calculate centres for the requested
  index sequence with `compute_snapshot_centers`, optionally smoothed, and
  injects the per-frame 3D centre into the plotting call.

## Plot properties

- Dark background `#050510`; light star colour `#fff4c8`.
- No x/y ticks or tick labels; equal aspect ratio.
- White scale bar with text at the upper right.
- Snapshot time in scientific notation with `yr` at the lower left.
- Positions project as: `view_axis='x' -> (y,z)`, `'y' -> (x,z)`,
  `'z' -> (x,y)`.
- Velocity arrows use projected velocity directions; colour represents
  three-dimensional speed. The colorbar is created inside
  `plot_star_velocities`.
- `length_scale` is an AMUSE unit (or a quantity whose `.unit` is used);
  positions, `zoom` and centres are expressed in that unit.

## Centre handling

- `center=(cx, cy)` gives a fixed projected centre.
- `center=(cx, cy, cz)` is projected according to `view_axis`.
- `center=None` and `method_center=None` uses `(0, 0)`.
- `center=None` and `method_center` set computes a raw centre for that
  snapshot in `plot_star_positions`/`plot_star_velocities`.
- Smoothed centres require a sequence: `plot_snapshot_sequence` calls
  `compute_snapshot_centers(snapshot_reader, snapshot_indices,
  method=method_center, smooth=smooth_center, **center_kwargs)` and passes
  each frame's cleaned 3D centre to the plot function.

Example:

```python
plot_snapshot_sequence(
    snapshot_reader=reader,
    snapshot_indices=list(range(100)),
    plot_function=plot_star_positions,
    save_path='/tmp/opencode/star_frames/',
    function_kwargs={'zoom': 0.05 | units.pc, 'view_axis': 'z'},
    method_center='density_center',
    smooth_center=True,
    center_kwargs={'use_parallel': True, 'n_workers': 8, 'chunk_size': 10},
    figure_kwargs={'figsize': (6, 6), 'facecolor': '#050510'},
    savefig_kwargs={'dpi': 150},
)
```

## Verification outputs

Generated with `Simulation/Model_B_test/`:

```text
positions zoom 0.03 pc:
  /tmp/opencode/star_field_test/star_positions_zoom_0p03pc.png

velocities zoom 0.03 pc, inferno:
  /tmp/opencode/star_field_test/star_velocities_zoom_0p03pc_inferno.png

velocities with default arrows:
  /tmp/opencode/star_field_test/star_velocities_defaults.png

velocities with colorbar inside function:
  /tmp/opencode/star_field_test/star_velocities_with_colorbar_inside.png

100 positions zoom 0.05 pc, smoothed density centre:
  /tmp/opencode/star_center_smooth_test/positions/

100 velocities zoom 0.05 pc, smoothed density centre:
  /tmp/opencode/star_center_smooth_test/velocities/

200 velocities zoom 0.05 pc, first-snapshot color limits:
  /tmp/opencode/star_center_smooth_200/velocities/

300 positions zoom 0.05 pc, smoothed density centre:
  /tmp/opencode/star_center_smooth_300/positions/

1000 positions zoom 0.05 pc, smoothed density centre:
  /tmp/opencode/star_center_smooth_1000/positions/

1000 positions zoom 0.1 pc, smoothed density centre:
  /tmp/opencode/star_center_smooth_1000_zoom01/positions/

1000 positions zoom 0.1 pc, no automatic centre:
  /tmp/opencode/star_center_none_1000/positions/
```

The comparison with no automatic centre showed the cluster leaving the frame,
while the smoothed density-centre sequence kept the cluster centered with
smooth frame-to-frame motion.

## Notes and limitations

- `plot_star_velocities` currently uses a fixed 10% projected-speed threshold
  for drawing arrows; particles below it are omitted (no red markers).
- `vmin`/`vmax` default to the minimum/maximum 3D speed of the selected
  particle set; passing values fixes the color scale across frames.
- `plot_snapshot_sequence` calculates smoothed centres for the full sequence
  before rendering; it does not recompute centres per frame.
- The time label uses scientific notation such as
  `$3.3\times10^{4}$ yr`.
- Figure creation/saving is still inside `plot_snapshot_sequence`, which fits
  batched frame generation, while individual plot functions only draw on a
  supplied axis and return it.
