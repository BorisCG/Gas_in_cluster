from amuse.io import read_set_from_file
from amuse.units import units
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D

from Analysis.tools.mass_evolution import get_collision_statistics, get_collision_history


def _extract_mass_evolution_data(save_directory):
    """
    Extract mass evolution data from saved HDF5 file.

    Parameters:
    ----------
    save_directory : str
        Directory where the Mass_info.hdf5 file is stored.

    Returns:
    -------
    tuple
        (timestamps, total_mass, escaped_mass, black_hole_mass, nsc_mass, cmo_mass)
    """
    # Load and sort by timestamp
    filename = f'{save_directory}Mass_info.hdf5'
    data = read_set_from_file(filename, 'hdf5').sorted_by_attribute('timestamp')

    # Extract attributes
    timestamps = data.timestamp
    total_mass = data.M_tot
    escaped_mass = data.M_esc
    black_hole_mass = data.M_BH
    nsc_mass = data.M_NSC
    cmo_mass = data.M_CMO

    return timestamps, total_mass, escaped_mass, black_hole_mass, nsc_mass, cmo_mass


def plot_cluster_mass_evolution(snapshot_reader, save_directory, save=False, save_path='', x_lim=None):
    """
    Generate 4 vertical plots showing the stellar cluster mass evolution.

    Plots:
    - Collision masses (conserved vs deleted)
    - Normalized mass evolution (total, NSC, escaped, MMO)
    - Most massive object mass evolution (log scale)
    - Escaped mass vs MMO mass comparison

    Parameters:
    ----------
    snapshot_reader : SnapshotReader
        SnapshotReader instance for the simulation.
    save_directory : str
        Directory where the Mass_info.hdf5 file is stored.
    save : bool, optional
        If True, saves the figure. Default is False.
    save_path : str, optional
        Directory for saving the figure. Default is ''.
    x_lim : tuple, optional
        X-axis limits (min, max) in Myr. Default is None.

    Returns:
    -------
    None
        Displays or saves the figure.
    """
    # Get initial data
    initial_stars = snapshot_reader.get_stars_snapshot(0)
    initial_mass = initial_stars.total_mass()
    min_star_mass = initial_stars.mass.min().value_in(units.MSun)

    # Get collision statistics and history
    collision_numbers, collision_times, conserved_masses, deleted_masses = get_collision_statistics(
        snapshot_reader
    )

    # Extract mass evolution data
    timestamps, total_mass, escaped_mass, black_hole_mass, nsc_mass, cmo_mass = _extract_mass_evolution_data(
        save_directory
    )

    # Convert times to Myr
    times_myr = timestamps.value_in(units.yr) / 1e6
    collision_times_myr = collision_times.value_in(units.yr) / 1e6

    # Create figure with custom spacing
    fig = plt.figure(figsize=(8, 9))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1])
    plt.subplots_adjust(hspace=0)

    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=None)
    ax2 = fig.add_subplot(gs[2], sharex=ax1)
    ax3 = fig.add_subplot(gs[3], sharex=ax1)

    # --- Graph 1: Collision masses ---
    ax0.axhline(y=min_star_mass, color='black', linestyle='--', linewidth=0.8, alpha=0.9, label=r'$m_*^0$')
    ax0.plot(conserved_masses.value_in(units.MSun), '.', label='Conserved')
    ax0.plot(deleted_masses.value_in(units.MSun), '.', label='Deleted')
    ax0.legend(loc='upper left')
    ax0.grid(True, linestyle=':')
    ax0.set_ylabel(r'Mass [M$_\odot$]')
    ax0.autoscale(enable=True, axis='both', tight=False)

    # --- Graph 2: Normalized mass evolution ---
    ax1.plot(times_myr, (nsc_mass + escaped_mass + black_hole_mass) / initial_mass,
             label='Total', color='navy')
    ax1.plot(times_myr, nsc_mass / initial_mass, label='NSC', color='gold')
    ax1.plot(times_myr, escaped_mass / initial_mass, label='Escaped', color='green')
    ax1.plot(times_myr, black_hole_mass / initial_mass, label='MMO', color='darkred')
    ax1.legend(loc='center left')
    ax1.grid(True, linestyle=':')
    ax1.set_ylabel('Normalized mass')
    ax1.autoscale(enable=True, axis='both', tight=False)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # --- Graph 3: Most Massive Object evolution (log scale) ---
    ax2.axhline(y=min_star_mass, color='black', linestyle='--', linewidth=0.8, alpha=0.9, label=r'$m_*^0$')
    ax2.plot(times_myr, black_hole_mass.value_in(units.MSun), '-', label='MMO', color='darkred')
    ax2.plot(collision_times_myr, conserved_masses.value_in(units.MSun), '.', label='Conserved')
    ax2.plot(collision_times_myr, deleted_masses.value_in(units.MSun), '.', label='Deleted')
    ax2.legend()
    ax2.grid(True, linestyle=':')
    ax2.set_yscale('log')
    ax2.set_ylabel(r'Mass [M$_\odot$]')
    ax2.autoscale(enable=True, axis='both', tight=False)
    plt.setp(ax2.get_xticklabels(), visible=False)

    # --- Graph 4: Escaped mass vs MMO comparison ---
    ax3.axhline(y=min_star_mass, color='black', linestyle='--', linewidth=0.8, alpha=0.9, label=r'$m_*^0$')
    ax3.plot(times_myr, black_hole_mass.value_in(units.MSun), '-', label='MMO', color='darkred')
    ax3.plot(times_myr, escaped_mass.value_in(units.MSun), '-', label=r'$M_{esc}$', color='darkgreen')
    ax3.legend()
    ax3.grid(True, linestyle=':')
    ax3.set_ylabel(r'Mass [M$_\odot$]')
    ax3.set_xlabel('Time [Myr]')
    ax3.autoscale(enable=True, axis='both', tight=False)

    # Synchronize x-axis limits
    if x_lim is not None:
        x_min, x_max = x_lim
    else:
        x_min = min(min(times_myr), min(collision_times_myr))
        x_max = max(max(times_myr), max(collision_times_myr))

    ax1.set_xlim(x_min, x_max)

    # Align y-labels
    fig.align_ylabels([ax0, ax1, ax2, ax3])

    # Save figure
    if save:
        filename = f'{save_path}cluster_mass_evolution.png'
        fig.savefig(filename, dpi=350, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {filename}")
        plt.close()
    else:
        plt.show()


def plot_simulation_dynamics_comparison(snapshot_readers, save_directories, simulation_labels,
                                        save=False, save_path='', time_limit=None, y_limits=None):
    """
    Compare mass and collision dynamics across multiple simulations.

    Creates 4 subplots showing:
    - Escaped mass evolution (normalized)
    - Collision evolution (normalized)
    - Black hole efficiency
    - Black hole mass evolution

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    save_directories : list
        List of directories where Mass_info.hdf5 files are stored.
    simulation_labels : list
        Labels for each simulation.
    save : bool, optional
        If True, saves the figure. Default is False.
    save_path : str, optional
        Directory for saving the figure. Default is ''.
    time_limit : Amuse quantity, optional
        Time limit for x-axis in years. Default is None.
    y_limits : list of tuples, optional
        Y-axis limits for each subplot. Default is None.

    Returns:
    -------
    dict
        Processed data from the simulations.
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
    if len(save_directories) != len(simulation_labels):
        raise ValueError("Number of save_directories must match number of labels")

    if len(snapshot_readers) != len(simulation_labels):
        raise ValueError("Number of snapshot_readers must match number of labels")

    if len(save_directories) > len(COLOR_PALETTE):
        print(f"Warning: More simulations ({len(save_directories)}) than colors ({len(COLOR_PALETTE)})")

    # Initialize data storage
    simulation_data = {}

    # Process each simulation
    for i, (snapshot_reader, save_directory, label) in enumerate(
            zip(snapshot_readers, save_directories, simulation_labels)):
        print(f"\nProcessing simulation: {label}", flush=True)
        print("-" * 40, flush=True)

        # Extract mass evolution data
        timestamps, total_mass, escaped_mass, bh_mass, nsc_mass, cmo_mass = _extract_mass_evolution_data(
            save_directory
        )

        # Get initial data
        initial_stars = snapshot_reader.get_stars_snapshot(0)
        initial_total_mass = initial_stars.total_mass()
        min_star_mass = initial_stars.mass.min()
        star_count = int(round(initial_total_mass / min_star_mass))

        print(f"Initial total mass: {initial_total_mass.value_in(units.MSun):.3f} M_sun")
        print(f"Initial star count: {star_count}")

        # Get collision history
        collision_times, cumulative_collisions, mmo_times, mmo_cumulative_collisions = get_collision_history(
            snapshot_reader
        )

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
            'bh_efficiency': bh_efficiency,
            'initial_total_mass': initial_total_mass,
            'star_count': star_count,
            'color': COLOR_PALETTE[i % len(COLOR_PALETTE)]
        }

    # Create figure
    fig, axes = plt.subplots(4, 1, figsize=(6, 9), sharex=True)
    plt.subplots_adjust(hspace=0.1)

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

    # Set x-axis limits
    if time_limit is not None:
        plt.xlim(0, time_limit.value_in(units.yr) / 1e6)

    # Set y-axis limits
    if y_limits is not None:
        for i, ax in enumerate(axes):
            if i < len(y_limits):
                ax.set_ylim(y_limits[i])
    else:
        # Auto-adjust top limits for first three subplots
        for i, ax in enumerate(axes):
            if i < 3:
                ymin, ymax = ax.get_ylim()
                new_ymax = max(ymax, 0.05)
                ax.set_ylim(ymin, new_ymax)

    # Final formatting
    plt.tight_layout()

    if save:
        filename = f'{save_path}{len(simulation_labels)}_simulations_dynamics_comparison.png'
        plt.savefig(filename, bbox_inches='tight', dpi=300, facecolor='white')
        print(f"Plot saved as: {filename}")
        plt.close()
    else:
        plt.show()

    return simulation_data