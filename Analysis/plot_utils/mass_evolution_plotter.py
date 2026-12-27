"""Plotting utilities for mass-component and collision evolution.

Builds figures from saved ``Mass_info.hdf5`` files and collision-log
statistics. Both functions create their own figures and return them so the
caller can adjust titles, limits, scales, labels or save the result.

Inputs
------
Complete paths to saved ``Mass_info.hdf5`` files, ``SnapshotReader``
instances, and simulation labels.

Outputs
-------
Matplotlib figures/axes and, for the comparison function, a dictionary with
the extracted simulation data.

Units
-----
Times are plotted in ``Myr`` and masses in ``MSun``. Normalized quantities
are dimensionless ratios.

Dependencies
------------
AMUSE, ``numpy``, Matplotlib and ``tools.collisions``.
"""

from amuse.io import read_set_from_file
from amuse.units import units
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from tools.collisions import get_collision_statistics, get_collision_history


def _extract_mass_evolution_data(filename):
    """Extract mass evolution data from a saved HDF5 file.

    Parameters
    ----------
    filename : str
        Complete path to a ``Mass_info.hdf5`` file.

    Returns
    -------
    timestamps : amuse.units.quantity.Quantity
        Snapshot timestamps, sorted by timestamp.
    total_mass : amuse.units.quantity.Quantity
        Total stellar mass per snapshot.
    escaped_mass : amuse.units.quantity.Quantity
        Escaped stellar mass per snapshot.
    black_hole_mass : amuse.units.quantity.Quantity
        Most massive object mass per snapshot.
    nsc_mass : amuse.units.quantity.Quantity
        Nuclear star cluster mass per snapshot.
    cmo_mass : amuse.units.quantity.Quantity
        Central massive object mass per snapshot.
    """
    # Load and sort by timestamp
    data = read_set_from_file(filename, 'hdf5').sorted_by_attribute('timestamp')

    # Extract attributes
    timestamps = data.timestamp
    total_mass = data.M_tot
    escaped_mass = data.M_esc
    black_hole_mass = data.M_BH
    nsc_mass = data.M_NSC
    cmo_mass = data.M_CMO

    return timestamps, total_mass, escaped_mass, black_hole_mass, nsc_mass, cmo_mass


def plot_cluster_mass_evolution(snapshot_reader, filename):
    """Plot three panels of cluster mass evolution for one simulation.

    The panels show normalized total/NSC/escaped/MMO mass evolution,
    conserved/deleted collision masses versus time on a logarithmic axis, and
    escaped mass versus MMO mass.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader for the simulation; used to read initial stellar properties
        and the collision log.
    filename : str
        Complete path to the ``Mass_info.hdf5`` mass-evolution file.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the three panels.
    axes : tuple of matplotlib.axes.Axes
        Axes ``(ax0, ax1, ax2)`` for the three panels.

    Notes
    -----
    The function does not save the figure or adjust shared x-limits; the
    caller can modify and save the returned objects. Titles, legends, colors
    and grid style are defined here because this is a specific mass-evolution
    diagnostic plot.
    """
    # Get initial data
    initial_stars = snapshot_reader.get_stars_snapshot(0)
    initial_mass = initial_stars.total_mass()
    min_star_mass = initial_stars.mass.min().value_in(units.MSun)

    # Get collision statistics
    (
        collision_numbers, 
        collision_times,
        conserved_masses, 
        deleted_masses
    ) = get_collision_statistics(snapshot_reader)

    # Extract mass evolution data
    timestamps, total_mass, escaped_mass, black_hole_mass, nsc_mass, cmo_mass = _extract_mass_evolution_data(
        filename
    )

    # Convert times to Myr
    times_myr = timestamps.value_in(units.yr) / 1e6
    collision_times_myr = collision_times.value_in(units.yr) / 1e6

    # Create figure with custom spacing
    fig = plt.figure(figsize=(8, 7))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1])
    fig.subplots_adjust(hspace=0)

    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=None)
    ax2 = fig.add_subplot(gs[2], sharex=ax1)

    # --- Panel 1: Normalized mass evolution ---
    ax0.plot(times_myr, (nsc_mass + escaped_mass + black_hole_mass) / initial_mass,
             label=r'$M_{tot}$', color='navy')
    ax0.plot(times_myr, nsc_mass / initial_mass, label=r'$M_{NSC}$', color='gold')
    ax0.plot(times_myr, escaped_mass / initial_mass, label=r'$M_{Esc}$', color='green')
    ax0.plot(times_myr, black_hole_mass / initial_mass, label=r'$M_{MMO}$', color='darkred')
    ax0.legend(loc='center left', ncol=4)
    ax0.grid(True, linestyle=':')
    ax0.set_ylabel('Normalized mass')
    ax0.autoscale(enable=True, axis='both', tight=False)

    # --- Panel 2: Conserved/deleted collision masses (log scale) ---
    ax1.axhline(y=min_star_mass, color='black', linestyle='--', linewidth=0.8, 
                alpha=0.9, label=r'$m_0$')
    ax1.plot(collision_times_myr, conserved_masses.value_in(units.MSun), '.', label='Conserved')
    ax1.plot(collision_times_myr, deleted_masses.value_in(units.MSun), '.', label='Deleted')
    ax1.legend()
    ax1.grid(True, linestyle=':')
    ax1.set_yscale('log')
    ax1.set_ylabel(r'Mass [M$_\odot$]')
    ax1.autoscale(enable=True, axis='both', tight=False)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # --- Panel 3: Escaped mass vs MMO comparison ---
    ax2.axhline(y=min_star_mass, color='black', linestyle='--', linewidth=0.8, 
                alpha=0.9, label=r'$m_0$')
    ax2.plot(times_myr, black_hole_mass.value_in(units.MSun), '-', label='MMO', color='darkred')
    ax2.plot(times_myr, escaped_mass.value_in(units.MSun), '-', label=r'$M_{esc}$', color='darkgreen')
    ax2.legend()
    ax2.grid(True, linestyle=':')
    ax2.set_ylabel(r'Mass [M$_\odot$]')
    ax2.set_xlabel('Time [Myr]')
    ax2.autoscale(enable=True, axis='both', tight=False)

    # Align y-labels
    fig.align_ylabels([ax0, ax1, ax2])

    return fig, (ax0, ax1, ax2)


def plot_simulation_dynamics_comparison(snapshot_reader_list, filename_list, simulation_labels):
    """Compare mass and collision dynamics across multiple simulations.

    Creates four vertically stacked subplots showing normalized escaped mass,
    cumulative collisions (all and MMO), black-hole efficiency and MMO mass.

    Parameters
    ----------
    snapshot_reader_list : list of snapshot.snapshot_reader.SnapshotReader
        One reader per simulation, used to extract initial mass and collision
        history.
    filename_list : list of str
        Complete paths to the ``Mass_info.hdf5`` files, one per simulation.
    simulation_labels : list of str
        Labels used in the legend and as keys in the returned data dictionary.

    Returns
    -------
    simulation_data : dict
        Extracted data for each simulation, keyed by label, including
        timestamps, mass components, collision histories, efficiencies,
        initial mass, star count and assigned color.
    fig : matplotlib.figure.Figure
        Figure containing the comparison panels.
    axes : numpy.ndarray of matplotlib.axes.Axes
        Four comparison axes.

    Raises
    ------
    ValueError
        If the three input lists do not have the same length.

    Notes
    -----
    The function creates its own figure and axes and does not save or adjust
    axis limits. Titles, panel styling and saving are left to the caller.
    The collision-history fifth return value (MMO collision-tree counts) is
    currently not stored or plotted.
    """
    # Color palette
    COLOR_PALETTE = [
        'blue',  # Blue
        'green',  # Green
        'red',  # Red
        'purple',  # Purple
        '#ff7f0e',  # Orange
        '#8c564b',  # Brown
        '#e377c2',  # Pink
        '#7f7f7f',  # Gray
        '#bcbd22',  # Olive
        '#17becf',  # Cyan
        '#aec7e8',  # Light blue
        '#ffbb78'  # Light orange
    ]

    # Validate input
    if len(filename_list) != len(simulation_labels):
        raise ValueError("Number of save_directories must match number of labels")
    
    if len(snapshot_reader_list) != len(simulation_labels):
        raise ValueError("Number of snapshot_readers must match number of labels")

    if len(filename_list) > len(COLOR_PALETTE):
        print(f"Warning: More simulations ({len(filename_list)}) than colors ({len(COLOR_PALETTE)})")

    # Initialize data storage
    simulation_data = {}

    # Process each simulation
    for i, (snapshot_reader, filename, label) in enumerate(
            zip(snapshot_reader_list, filename_list, simulation_labels)):
        print(f"\nProcessing simulation: {label}", flush=True)
        print("-" * 40, flush=True)

        # Extract mass evolution data
        (
            timestamps, 
            total_mass, 
            escaped_mass, 
            bh_mass, 
            nsc_mass, 
            cmo_mass 
        ) = _extract_mass_evolution_data(filename)

        # Get initial data
        initial_stars = snapshot_reader.get_stars_snapshot(0)
        initial_total_mass = initial_stars.total_mass()
        min_star_mass = initial_stars.mass.min()
        star_count = int(round(initial_total_mass / min_star_mass))

        print(f"Initial total mass: {initial_total_mass.value_in(units.MSun):.3f} M_sun")
        print(f"Initial star count: {star_count}")

        # Get collision history
        (
            collision_times,
            cumulative_collisions,
            mmo_times,
            mmo_cumulative_collisions,
            mmo_collision_tree_counts
        ) = get_collision_history(snapshot_reader)

        # Calculate black hole efficiency
        bh_efficiency = 1 / (1 + nsc_mass / bh_mass)

        # Store all data
        simulation_data[label] = {
            'timestamps': timestamps,
            'escaped_mass': escaped_mass,
            'bh_mass': bh_mass,
            'nsc_mass': nsc_mass,
            'cmo_mass': cmo_mass,
            'collision_times': collision_times,
            'cumulative_collisions': cumulative_collisions,
            'mmo_times': mmo_times,
            'mmo_cumulative_collisions': mmo_cumulative_collisions,
            'mmo_collision_tree': mmo_collision_tree_counts,
            'bh_efficiency': bh_efficiency,
            'initial_total_mass': initial_total_mass,
            'star_count': star_count,
            'color': COLOR_PALETTE[i % len(COLOR_PALETTE)]
        }

    # Create figure
    fig, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    fig.subplots_adjust(hspace=0)

    # Plot configurations
    plot_configs = [
        {'data_key': 'escaped_mass', 'normalize': True,
         'ylabel': r'$M_{esc}/M$', 'legend': True},
        {'data_key': 'cumulative_collisions', 'normalize': True,
         'ylabel': r'$N_{coll}/N$', 'legend': True},
        {'data_key': 'bh_efficiency', 'normalize': False,
         'ylabel': r'$\epsilon_{BH}$', 'legend': False},
        {'data_key': 'bh_mass', 'normalize': False,
         'ylabel': r'$M_{BH}$ (M$_\odot$)', 'legend': False}
    ]

    # Create plots
    for ax_idx, (ax, config) in enumerate(zip(axes, plot_configs)):
        for label in simulation_labels:
            data = simulation_data[label]
            color = data['color']

            if config['data_key'] == 'cumulative_collisions':
                # Special handling for collision data (two lines per simulation)
                x_data = data['collision_times'].value_in(units.Myr)
                y_data = data['cumulative_collisions'] / data['star_count']

                x_data_2 = data['mmo_times'].value_in(units.Myr)
                y_data_2 = data['mmo_cumulative_collisions'] / data['star_count']

                ax.plot(x_data, y_data, color=color, linestyle='-',
                        linewidth=1.5, label=f'{label} (all)')
                ax.plot(x_data_2, y_data_2, color=color, linestyle='--',
                        linewidth=1.5, label=f'{label} (MMO)')

            else:
                # Regular data plotting
                x_data = data['timestamps'].value_in(units.Myr)
                y_data = data[config['data_key']]

                if config['normalize']:
                    y_data = y_data / data['initial_total_mass']
                else:
                    y_data = y_data.value_in(units.MSun) if hasattr(y_data, 'value_in') else y_data

                ax.plot(x_data, y_data, color=color, linestyle='-',
                        linewidth=1.5, label=label)

        ax.set_ylabel(config['ylabel'], fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(axis='y', which='both', left=True, right=True, labelleft=True)

        # Add legend for top subplot
        if config['legend'] and ax_idx == 0:
            ax.legend(loc='best', fontsize=9, framealpha=0.9, ncol=4)

        # Hide x-axis ticks for all but bottom subplot
        if ax_idx < 3:
            ax.tick_params(axis='x', which='both', length=0)

    # Add legend for collision plot styles
    legend_elements = [
        Line2D([0], [0], color='black', linestyle='-', linewidth=2, label='Total'),
        Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='MMO')
    ]
    axes[1].legend(handles=legend_elements, loc='best', fontsize=9, framealpha=0.9)

    # Set x-axis label for bottom subplot
    axes[-1].set_xlabel('Time (Myr)', fontsize=12)

    # Final formatting
    fig.tight_layout()

    return simulation_data, fig, axes