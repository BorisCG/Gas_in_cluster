"""Plotting utilities for saved Lagrangian-radii products.

The module reads ``LagrangianRadii_<particle_type>.hdf5`` files written by
``tools.lagrangian_radius`` and plots either one simulation on a supplied
Matplotlib axis or several simulations in stacked comparison panels.

Inputs
------
Saved Lagrangian-radii HDF5 directories, a Matplotlib axis/axes or figure
objects, particle type (``'stars'``, ``'gas'`` or ``'all'``), length unit,
and selected mass fractions.

Outputs
-------
Matplotlib axes/figure containing the curves and the extracted data. The
plot functions do not save files; the caller is responsible for titles,
limits, saving or displaying the figure.

Units
-----
Timestamps are plotted in ``Myr``. Radii are converted to ``length_unit``
(``pc`` by default).

Known limitations
-----------------
``plot_lagrangian_radii_simple`` does not add a legend; the caller must call
``ax.legend()`` after customizing the axis. ``plot_lagrangian_radii_comparison``
receives caller-created ``fig`` and ``axes``, returns the extracted data, and
does not write simulation labels on the panels. See
``docs/analysis/lagrangian_radius_plotter.md`` for details.
"""

# Data loading
from amuse.io import read_set_from_file
from amuse.units import units

# Numerical libraries
import numpy as np

# Plotting
import matplotlib.cm as cm


def _extract_lagrangian_radii_data(filename):
    """
    Extract Lagrangian radii data from saved HDF5 file.

    Parameters
    ----------
    filename : str
        Complete path to a saved Lagrangian-radii HDF5 file.

    Returns
    -------
    mass_fractions : numpy.ndarray
        Mass fractions corresponding to each radius attribute.
    lagrangian_radii : list
        Radius arrays for each mass fraction.
    timestamps : amuse.units.quantity.Quantity
        Timestamps for each snapshot, sorted by timestamp.
    """

    # Load and sort by timestamp
    data = read_set_from_file(filename, 'hdf5').sorted_by_attribute('timestamp')

    # Extract timestamps
    timestamps = data.timestamp

    # Extract all attributes starting with 'Lrad_'
    lagrangian_radii = []
    mass_fractions = []

    for attr in data.stored_attributes():
        if attr.startswith('Lrad_'):
            # Extract percentage (e.g., 'Lrad_10' -> 10)
            percentage = int(attr.split('_')[1])
            mass_fraction = percentage / 100.0
            mass_fractions.append(mass_fraction)

            # Get radius values
            radii = getattr(data, attr)
            lagrangian_radii.append(radii)

    # Sort by mass fraction
    sorted_indices = np.argsort(mass_fractions)
    mass_fractions = np.array(mass_fractions)[sorted_indices]
    lagrangian_radii = [lagrangian_radii[i] for i in sorted_indices]

    return mass_fractions, lagrangian_radii, timestamps


def plot_lagrangian_radii_simple(filename, ax, length_unit=units.pc, colormap=cm.viridis, 
                                 mass_fractions=np.array([0.1, 0.3, 0.5, 0.9])):
    """Plot Lagrangian radii from one saved simulation on one axis.

    Parameters
    ----------
    filename : str
        Complete path to a saved Lagrangian-radii HDF5 file.
    ax : matplotlib.axes.Axes
        Axis on which to draw the curves.
    length_unit : amuse.units.unit, optional
        Unit for radial distances. Default is ``units.pc``.
    colormap : matplotlib.colormap, optional
        Colormap used to color mass-fraction curves. Default is
        ``cm.viridis``.
    mass_fractions : array_like, optional
        Mass fractions to include. Default is ``[0.1, 0.3, 0.5, 0.9]``.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axis after adding the curves and default mass-fraction
        labels.

    Notes
    -----
    Timestamps are plotted in ``Myr`` and radii in ``length_unit``. Axis
    labels, scales, limits, title, legend, saving and display are left to the
    caller after this function returns. The plotted curves carry mass-fraction
    labels that can be shown with ``ax.legend()``.
    """
    # Extract data
    available_mf, lagrangian_radii, timestamps = _extract_lagrangian_radii_data(
        filename
    )

    # Generate colors
    colors = colormap(np.linspace(0, 1, len(lagrangian_radii)))[::-1]

    # Plot each Lagrangian radius
    for i, radii in enumerate(lagrangian_radii):

        mf_value = available_mf[i]
        
        # Check if this mass fraction is in the requested list (with tolerance)
        # Find index of matching mass fraction in mass_fractions
        matching_indices = np.where(np.isclose(mass_fractions, mf_value, atol=1e-6))[0]
        
        if len(matching_indices) == 0:
            continue  # Skip if not requested
        
        ax.plot(timestamps.value_in(units.Myr), radii.value_in(length_unit),
                 color=colors[i], label=f'{int(mf_value * 100)}%')

    return ax


def plot_lagrangian_radii_comparison(filenames_list, fig, axes, simulation_labels, 
                                     length_unit=units.pc, colormap=cm.viridis, 
                                     mass_fractions=np.array([0.1, 0.3, 0.5, 0.9])):
    """Plot Lagrangian radii from several simulations in stacked panels.

    Parameters
    ----------
    filenames_list : list of str
        Complete paths to the saved Lagrangian-radii HDF5 files.
    fig : matplotlib.figure.Figure
        Caller-created figure for the comparison panels.
    axes : matplotlib.axes.Axes or array_like of Axes
        Caller-created axes, one per simulation, or a single Axes for one
        simulation.
    simulation_labels : list of str
        Labels associated with the simulations. They are used as keys in the
        returned ``simulation_data`` and must have the same length as
        ``filenames_list``; they are not currently written on the axes.
    length_unit : amuse.units.unit, optional
        Unit for radial distances. Default is ``units.pc``.
    colormap : matplotlib.colormap, optional
        Colormap for the mass-fraction curves. Default is ``cm.viridis``.
    mass_fractions : array_like, optional
        Mass fractions to plot. Default is ``[0.1, 0.3, 0.5, 0.9]``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The supplied figure.
    axes : list or array of matplotlib.axes.Axes
        Axes used for the comparison panels.
    simulation_data : dict
        Extracted data indexed by simulation label, each containing
        ``timestamps``, ``lagrangian_radii``, ``mass_fractions`` and
        ``label``.

    Raises
    ------
    ValueError
        If ``filenames_list`` and ``simulation_labels`` have different
        lengths.

    Notes
    -----
    The caller creates the figure and axes and can modify titles, scales,
    limits and save the figure afterwards. Simulation labels are not shown
    on the panels in the current implementation.
    """

    # Initialize data storage
    simulation_data = {}

    # Process each simulation
    for i, (filename, label) in enumerate(zip(filenames_list, simulation_labels)):
        mf_arr, lagrangian_radii, timestamps = _extract_lagrangian_radii_data(
            filename
        )

        simulation_data[label] = {
            'timestamps': timestamps,
            'lagrangian_radii': lagrangian_radii,
            'mass_fractions': mf_arr,
            'label': label
        }
    
    fig.subplots_adjust(hspace=0.0)

    # Handle single subplot case
    if len(simulation_labels) == 1:
        axes = [axes]

    # Generate colors
    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    # Create plots
    for ax_idx, (ax, label) in enumerate(zip(axes, simulation_labels)):
        data = simulation_data[label]
        times = data['timestamps'].value_in(units.Myr)
        available_mf = data['mass_fractions']

        for j, radii in enumerate(data['lagrangian_radii']):
            mf_value = available_mf[j]

            # Check if this mass fraction is in the requested list (with tolerance)
            # Find index of matching mass fraction in mass_fractions
            matching_indices = np.where(np.isclose(mass_fractions, mf_value, atol=1e-6))[0]

            if len(matching_indices) == 0:
                continue  # Skip if not requested

            # Get the color index from the position in mass_fractions
            color_idx = matching_indices[0]

            y_data = radii.value_in(length_unit)
            label_str = f'{int(mf_value * 100)}%'

            # Add legend only for top subplot
            if ax_idx == 0:
                ax.plot(times, y_data, color=colors[color_idx], linewidth=1.5, label=label_str)
            else:
                ax.plot(times, y_data, color=colors[color_idx], linewidth=1.5)

        ax.tick_params(axis='y', which='both', left=True, right=True, labelleft=True)

        # Add legend for top subplot
        if ax_idx == 0:
            handles, labels_legend = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc='upper left', ncol=len(handles), fontsize=9, framealpha=0.9)

        # Hide x-axis ticks for all but bottom subplot
        if ax_idx < len(axes) - 1:
            ax.tick_params(axis='x', which='both', length=0)

    # Set x-axis label for bottom subplot
    axes[-1].set_xlabel('Time (Myr)', fontsize=12)

    # Final formatting
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.0)

    return fig, axes, simulation_data