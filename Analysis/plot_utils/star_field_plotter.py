"""Sky-like plots of stellar positions and velocity fields.

The module draws stellar positions and projected velocity arrows on a dark
background. Both single-snapshot functions accept a caller-supplied
Matplotlib axis and return it, leaving figure saving and final styling to the
caller. ``plot_snapshot_sequence`` applies either plot function to a sequence
of snapshot indices, optionally using raw or smoothed density/COM centres.
"""

import numpy as np
from amuse.units import units
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import os
from tools.snapshot_processing import _normalize_snapshot_indices
from tools.center_tracking import compute_snapshot_centers, _raw_center


_VIEW_AXES = {
    'x': ('y', 'z', 'vy', 'vz'),
    'y': ('x', 'z', 'vx', 'vz'),
    'z': ('x', 'y', 'vx', 'vy'),
}

_VIEW_CENTER_INDICES = {
    'x': (1, 2),  # (y, z)
    'y': (0, 2),  # (x, z)
    'z': (0, 1),  # (x, y)
}

_DARK_BACKGROUND = '#050510'
_STAR_COLOR = '#fff4c8'

def _value_in(value, unit):
    if hasattr(value, 'value_in'):
        return value.value_in(unit)
    return float(value)

def _length_unit(length_scale):
    """Return an AMUSE unit from either a unit or a scalar quantity."""
    return getattr(length_scale, 'unit', length_scale)


def _projection(view_axis):
    if view_axis not in _VIEW_AXES:
        raise ValueError("view_axis must be 'x', 'y' or 'z'")
    return _VIEW_AXES[view_axis]


def _setup_sky_axes(ax, background=_DARK_BACKGROUND):
    ax.set_facecolor(background)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(
        axis='both', which='both',
        bottom=False, left=False, right=False, top=False,
        labelbottom=False, labelleft=False,
    )
    ax.set_aspect('equal', adjustable='box')


def _set_zoom(ax, center, zoom_value):
    cx, cy = center
    ax.set_xlim(cx - zoom_value, cx + zoom_value)
    ax.set_ylim(cy - zoom_value, cy + zoom_value)

def _format_time_yr(time_yr):
    """Format time in years as LaTeX scientific notation."""
    if time_yr <= 0:
        return r'$0$ yr'

    exponent = int(np.floor(np.log10(time_yr)))
    mantissa = time_yr / (10 ** exponent)

    if round(mantissa, 2) >= 10.0:
        mantissa /= 10.0
        exponent += 1

    return (
        r'$' + f'{mantissa:.2g}' +
        r'\times10^{' + str(exponent) + r'}$ yr'
    )


def _draw_time_label(ax, time_yr):
    """Draw the snapshot time in the bottom-left corner."""
    ax.text(
        0.02,
        0.03,
        _format_time_yr(time_yr),
        transform=ax.transAxes,
        color='white',
        ha='left',
        va='bottom',
        fontsize=10,
    )

def _draw_scale_bar(ax, bar_value, label):
    if bar_value <= 0:
        return

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_range = xlim[1] - xlim[0]
    y_range = ylim[1] - ylim[0]
    if x_range <= 0 or y_range <= 0:
        return

    fraction = bar_value / x_range
    x1 = 0.94
    x0 = x1 - fraction
    y0 = 0.92

    ax.plot(
        [x0, x1], [y0, y0],
        transform=ax.transAxes,
        color='white',
        linewidth=2,
        solid_capstyle='butt',
    )
    ax.text(
        (x0 + x1) / 2, y0 + 0.025,
        label,
        transform=ax.transAxes,
        color='white',
        ha='center',
        va='bottom',
        fontsize=10,
    )


def _get_plot_data(
    snapshot_reader,
    index,
    view_axis,
    length_unit,
    center,
    method_center=None,
    center_kwargs=None,
):
    stars = snapshot_reader.get_stars_snapshot(index)
    h_axis, v_axis, _, _ = _projection(view_axis)

    x = getattr(stars, h_axis).value_in(length_unit)
    y = getattr(stars, v_axis).value_in(length_unit)

    if center is None:
        if method_center is None:
            center = (0.0, 0.0)
        else:
            center_kwargs = {} if center_kwargs is None else dict(center_kwargs)
            center = _raw_center(
                stars,
                method=method_center,
                length_unit=length_unit,
                k_neighbors=center_kwargs.get('k_neighbors', 6),
            )
    else:
        center = tuple(_value_in(c, length_unit) for c in center)

    if len(center) == 3:
        h_idx, v_idx = _VIEW_CENTER_INDICES[view_axis]
        center = (center[h_idx], center[v_idx])
    elif len(center) != 2:
        raise ValueError('center must have 2 or 3 components')

    return stars, x, y, center


def plot_star_positions(
    snapshot_reader,
    index,
    ax,
    zoom,
    view_axis='x',
    length_scale=units.pc,
    center=None,
    method_center=None,
    center_kwargs=None,
    star_color=_STAR_COLOR,
    alpha=0.55,
    marker_size=8,
    scale_bar_length=None,
    scale_bar_label=None,
):
    """Plot stellar positions on a dark sky-like background.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader for the simulation.
    index : int
        Snapshot index to plot.
    ax : matplotlib.axes.Axes
        Axis on which to draw the plot.
    zoom : amuse.units.quantity.Quantity
        Half-width of the plotted region. For a centre ``(cx, cy)`` the limits
        are ``(cx - zoom, cx + zoom)`` and ``(cy - zoom, cy + zoom)``.
    view_axis : {'x', 'y', 'z'}, optional
        Viewing axis. ``'x'`` plots ``(y, z)``, ``'y'`` plots ``(x, z)`` and
        ``'z'`` plots ``(x, y)``. Default is ``'x'``.
    length_scale : amuse.units.unit or Quantity, optional
        Coordinate unit used through ``value.value_in(length_scale)``.
        Default is ``units.pc``.
    center : tuple of two or three numbers or AMUSE quantities, optional
        Plot centre. Two components are interpreted as projected
        coordinates; three components are interpreted as ``(x, y, z)`` and
        projected according to ``view_axis``. If ``None`` and
        ``method_center=None``, uses ``(0, 0)``.
    method_center : {'density_center', 'com', 'bound_com'}, optional
        If provided and ``center is None``, compute the raw centre of this
        snapshot using :mod:`tools.center_tracking`. Default is ``None``.
    center_kwargs : dict, optional
        Extra options passed to the raw-centre calculation, for example
        ``{'k_neighbors': 6}``.
    star_color : str, optional
        Color of the star points. Default is pale yellow.
    alpha : float, optional
        Point transparency. Default is 0.55.
    marker_size : float, optional
        Scatter marker size. Default is 8.
    scale_bar_length : amuse.units.quantity.Quantity or float, optional
        Physical length represented by the white scale bar. If ``None``, uses
        one quarter of the plotted width.
    scale_bar_label : str, optional
        Text above the scale bar. If ``None``, formats the numeric length and
        length unit.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axis.

    Notes
    -----
    The scale bar is drawn in the upper-right corner and the snapshot time
    (formatted in scientific notation with ``yr``) in the lower-left corner.
    The caller owns figure creation, saving and final styling.
    """
    length_unit = _length_unit(length_scale)
    zoom_value = zoom.value_in(length_unit)

    if center is not None and method_center is not None:
        raise ValueError('Use either center or method_center, not both')

    stars, x, y, center = _get_plot_data(
        snapshot_reader,
        index,
        view_axis,
        length_unit,
        center,
        method_center=method_center,
        center_kwargs=center_kwargs,
    )

    _setup_sky_axes(ax)

    ax.scatter(
        x, y,
        s=marker_size,
        c=star_color,
        alpha=alpha,
        edgecolors='none',
    )

    _set_zoom(ax, center, zoom_value)

    if scale_bar_length is None:
        bar_value = 0.5 * zoom_value

    if scale_bar_label is None:
        scale_bar_label = f'{bar_value:g} {length_unit}'

    _draw_scale_bar(ax, bar_value, scale_bar_label)

    time_yr = stars.get_timestamp().value_in(units.yr)
    _draw_time_label(ax, time_yr)

    return ax


def plot_star_velocities(
    snapshot_reader,
    index,
    ax,
    zoom,
    view_axis='x',
    length_scale=units.pc,
    center=None,
    method_center=None,
    center_kwargs=None,
    colormap='viridis',
    vmin=None,
    vmax=None,
    alpha=0.8,
    arrow_length=None,
    arrow_width=0.0012,
    arrow_headwidth=5,
    arrow_headlength=6,
    scale_bar_length=None,
    scale_bar_label=None,
):
    """Plot stellar velocity arrows colored by velocity magnitude.

    The optical styling, projection/zoom and scale bar follow
    :func:`plot_star_positions`. Arrow directions use the projected velocity
    components; colors encode the three-dimensional velocity magnitude. A
    colorbar is added automatically inside the function.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader for the simulation.
    index : int
        Snapshot index to plot.
    ax : matplotlib.axes.Axes
        Axis on which to draw the plot.
    zoom : amuse.units.quantity.Quantity
        Half-width of the plotted region.
    view_axis : {'x', 'y', 'z'}, optional
        Viewing axis. Default is ``'x'``.
    length_scale : amuse.units.unit or Quantity, optional
        Coordinate unit for positions and centre coordinates. Default is
        ``units.pc``.
    center : tuple of two or three numbers or AMUSE quantities, optional
        Static or precomputed plot centre. Three components are projected
        according to ``view_axis``. If ``None`` and ``method_center=None``,
        uses ``(0, 0)``.
    method_center : {'density_center', 'com', 'bound_com'}, optional
        Raw centre method for this snapshot when ``center is None``. Default
        is ``None``.
    center_kwargs : dict, optional
        Extra options passed to the raw-centre calculation.
    colormap : str or matplotlib.colormap, optional
        Colormap for velocity magnitude. Default is ``'viridis'``.
    vmin, vmax : float or None, optional
        Colormap limits in ``km/s``. If ``None``, use the minimum/maximum
        three-dimensional speed of the particle set. ``vmin`` must be smaller
        than ``vmax``.
    alpha : float, optional
        Arrow transparency. Default is 0.8.
    arrow_length : amuse.units.quantity.Quantity or float, optional
        Maximum arrow length for in-plane motion. If ``None``, uses a
        fraction of ``zoom``.
    arrow_width : float, optional
        Quiver shaft width. Default is 0.0012.
    arrow_headwidth, arrow_headlength : float, optional
        Arrow head dimensions. Defaults are 5 and 6.
    scale_bar_length : amuse.units.quantity.Quantity or float, optional
        Physical length represented by the white scale bar.
    scale_bar_label : str, optional
        Text above the scale bar.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axis with velocity arrows and colorbar.

    Notes
    -----
    Only particles whose projected velocity is above 10% of their total
    three-dimensional speed are drawn as arrows. For the selected particles,
    arrow length grows from one third of the reference length near the
    projection threshold to the full reference length for motion in the
    plotting plane.
    """
    length_unit = _length_unit(length_scale)
    zoom_value = zoom.value_in(length_unit)

    if center is not None and method_center is not None:
            raise ValueError('Use either center or method_center, not both')
    
    stars, x, y, center = _get_plot_data(
        snapshot_reader,
        index,
        view_axis,
        length_unit,
        center,
        method_center=method_center,
        center_kwargs=center_kwargs,
    )
    _, _, vh_name, vv_name = _projection(view_axis)

    vx = stars.vx.value_in(units.km / units.s)
    vy = stars.vy.value_in(units.km / units.s)
    vz = stars.vz.value_in(units.km / units.s)
    vh = getattr(stars, vh_name).value_in(units.km / units.s)
    vv = getattr(stars, vv_name).value_in(units.km / units.s)

    speed_3d = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    projected_speed = np.sqrt(vh ** 2 + vv ** 2)

    fraction = np.divide(
        projected_speed,
        speed_3d,
        out=np.zeros_like(projected_speed),
        where=speed_3d > 0,
    )
    fraction = np.clip(fraction, 0.0, 1.0)

    # Flechas para proyecciones por encima del umbral
    min_projected_fraction = 0.1
    in_plane = fraction > min_projected_fraction

    u_dir = np.zeros_like(vh)
    v_dir = np.zeros_like(vv)
    nonzero = projected_speed > 0
    u_dir[nonzero] = vh[nonzero] / projected_speed[nonzero]
    v_dir[nonzero] = vv[nonzero] / projected_speed[nonzero]

    if arrow_length is None:
        arrow_length_value = 0.08 * zoom_value

    # Largo: l/3 para proyeccion justo sobre el umbral, l para movimiento
    # completamente en el plano
    arrow_lengths = np.zeros_like(fraction)
    span = 1.0 - min_projected_fraction
    interpolation = np.clip(
        (fraction[in_plane] - min_projected_fraction) / span,
        0.0,
        1.0,
    )
    arrow_lengths[in_plane] = arrow_length_value * (
        1.0 / 3.0 + (2.0 / 3.0) * interpolation
    )

    _setup_sky_axes(ax)

    if vmin is None:
        vmin = float(np.nanmin(speed_3d))
    if vmax is None:
        vmax = float(np.nanmax(speed_3d))
    
    if vmin >= vmax:
        raise ValueError("vmin must be smaller than vmax")

    speed_norm = Normalize(vmin=float(vmin), vmax=float(vmax))

    quiver = ax.quiver(
        x[in_plane],
        y[in_plane],
        u_dir[in_plane] * arrow_lengths[in_plane],
        v_dir[in_plane] * arrow_lengths[in_plane],
        speed_3d[in_plane],
        cmap=colormap,
        norm=speed_norm,
        alpha=alpha,
        angles='xy',
        scale_units='xy',
        scale=1.0,
        width=arrow_width,
        headwidth=arrow_headwidth,
        headlength=arrow_headlength,
        headaxislength=arrow_headlength * 0.9,
    )

    _set_zoom(ax, center, zoom_value)

    if scale_bar_length is None:
        bar_value = 0.5 * zoom_value

    if scale_bar_label is None:
        scale_bar_label = f'{bar_value:g} {length_unit}'

    _draw_scale_bar(ax, bar_value, scale_bar_label)

    time_yr = stars.get_timestamp().value_in(units.yr)
    _draw_time_label(ax, time_yr)

    cbar_kwargs = {'fraction': 0.046, 'pad': 0.04}
    cbar = ax.figure.colorbar(quiver, ax=ax, **cbar_kwargs)
    cbar.set_label('v [km/s]', color='white')
    cbar.ax.yaxis.set_tick_params(color='white', labelcolor='white')
    cbar.outline.set_edgecolor('white')
    cbar.ax.set_facecolor(ax.get_facecolor())
    
    return ax

_RESERVED_PLOT_KWARGS = {'snapshot_reader', 'index', 'ax'}

def plot_snapshot_sequence(
    snapshot_reader,
    snapshot_indices,
    plot_function,
    save_path,
    function_kwargs=None,
    filename_template='{name}_{index:06d}.png',
    figure_kwargs=None,
    savefig_kwargs=None,
    method_center=None,
    smooth_center=False,
    center_kwargs=None,
):
    """Render and save one figure per requested snapshot index.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader for the simulation.
    snapshot_indices : array_like
        Snapshot indices to process. Negative indices are normalized;
        duplicates are removed and indices are processed in ascending order.
    plot_function : callable
        Single-snapshot plotter called as
        ``plot_function(snapshot_reader, index, ax, **function_kwargs)``.
        Expected examples are :func:`plot_star_positions` and
        :func:`plot_star_velocities`.
    save_path : str
        Directory where the rendered PNG files are written.
    function_kwargs : dict, optional
        Keyword arguments passed to ``plot_function``.
    filename_template : str, optional
        Format string for output names; available fields are ``name`` and
        ``index``. Default is ``'{name}_{index:06d}.png'``.
    figure_kwargs : dict, optional
        Keyword arguments passed to ``matplotlib.pyplot.subplots``.
    savefig_kwargs : dict, optional
        Keyword arguments passed to ``Figure.savefig``. ``bbox_inches``
        defaults to ``'tight'`` and ``facecolor`` defaults to the figure
        facecolor.
    method_center : {'density_center', 'com', 'bound_com'}, optional
        If provided, compute centres for the whole requested index sequence
        using :func:`tools.center_tracking.compute_snapshot_centers` and
        inject the appropriate 3D ``center`` into every call.
    smooth_center : bool, optional
        If ``True``, smooth the computed centre sequence with a spline before
        plotting. Requires ``method_center``. Default is ``False``.
    center_kwargs : dict, optional
        Extra keyword arguments for ``compute_snapshot_centers`` (for example
        ``smoothing_factor``, ``k_neighbors``, ``use_parallel``, ``n_workers``
        and ``chunk_size``).

    Returns
    -------
    list of str
        Paths of the saved figures in processing order.

    Notes
    -----
    The figure is always closed after saving. The function does not pass
    ``method_center`` or ``smooth_center`` to ``plot_function``; it converts
    them into a per-frame ``center`` argument. If ``method_center`` is set,
    centres are calculated only for the requested ``snapshot_indices``.
    """
    if not callable(plot_function):
        raise TypeError('plot_function must be callable')

    function_kwargs = {} if function_kwargs is None else dict(function_kwargs)
    figure_kwargs = {} if figure_kwargs is None else dict(figure_kwargs)
    savefig_kwargs = {} if savefig_kwargs is None else dict(savefig_kwargs)

    reserved = _RESERVED_PLOT_KWARGS.intersection(function_kwargs)
    if reserved:
        raise ValueError(
            f'function_kwargs must not contain reserved keys: {sorted(reserved)}'
        )

    os.makedirs(save_path, exist_ok=True)

    normalized_indices = _normalize_snapshot_indices(snapshot_reader, snapshot_indices)

    saved_paths = []

    if smooth_center and method_center is None:
        raise ValueError(
            'smooth_center=True requires method_center'
        )

    centers_by_index = None

    if method_center is not None:
        center_kwargs = {} if center_kwargs is None else dict(center_kwargs)

        length_scale = (
            function_kwargs.get('length_scale', units.pc)
            if function_kwargs is not None else units.pc
        )
        length_unit = _length_unit(length_scale)

        centers = compute_snapshot_centers(
            snapshot_reader,
            normalized_indices,
            method=method_center,
            length_unit=length_unit,
            smooth=smooth_center,
            **center_kwargs,
        )
        centers_by_index = dict(zip(normalized_indices, centers))

    for snapshot_index in normalized_indices:
        fig, ax = plt.subplots(**figure_kwargs)

        try:
            call_kwargs = dict(function_kwargs or {})
            if centers_by_index is not None:
                call_kwargs['center'] = centers_by_index[snapshot_index]
            
            plot_function(
                snapshot_reader,
                snapshot_index,
                ax,
                **call_kwargs,
            )

            filename = filename_template.format(
                name=plot_function.__name__,
                index=snapshot_index,
            )
            output_path = os.path.join(save_path, filename)

            kwargs = dict(savefig_kwargs)
            kwargs.setdefault('bbox_inches', 'tight')
            kwargs.setdefault('facecolor', fig.get_facecolor())

            fig.savefig(output_path, **kwargs)
            saved_paths.append(output_path)

        finally:
            plt.close(fig)

    return saved_paths