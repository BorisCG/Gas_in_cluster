# Data loading
from amuse.io import read_set_from_file
from amuse.units import units
from amuse.datamodel import Particles

# Numerical libraries
import numpy as np

# Plotting
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def _extract_lagrangian_radii_data(save_directory, particle_type, use_bound_only=False):
    """
    Extract Lagrangian radii data from saved HDF5 file.

    Parameters:
    ----------
    save_directory : str
        Directory where the Lagrangian radii file is stored.
    particle_type : str
        Type of particles ('stars', 'gas', 'all').
    use_bound_only : bool, optional
        If True, use only bound stars data. Default is False.

    Returns:
    -------
    tuple
        (mass_fractions, lagrangian_radii, timestamps)
        - mass_fractions: Array of mass fractions corresponding to each radius.
        - lagrangian_radii: List of radius arrays for each mass fraction.
        - timestamps: Array of timestamps for each snapshot.
    """
    # Construct filename
    if use_bound_only:
        filename = f'{save_directory}LagrangianRadii_Ligated_{particle_type}.hdf5'
    else:
        filename = f'{save_directory}LagrangianRadii_{particle_type}.hdf5'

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


def plot_lagrangian_radii_simple(save_directory, particle_type='stars', length_unit=units.pc,
                                 save=False, use_log_scale=False, colormap=cm.viridis,
                                 xlim=None, ylim=None, set_limits=False, save_path='', use_bound_only=False):
    """
    Create a simple plot of Lagrangian radii over time for a single simulation.

    Parameters:
    ----------
    save_directory : str
        Directory where the Lagrangian radii file is stored.
    particle_type : str, optional
        Type of particles ('stars', 'gas', 'all'). Default is 'stars'.
    length_unit : Amuse unit, optional
        Unit for radial distances. Default is units.pc.
    save : bool, optional
        If True, save the figure instead of displaying. Default is False.
    use_log_scale : bool, optional
        If True, use logarithmic scale for y-axis. Default is False.
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.
    xlim : tuple, optional
        X-axis limits (min, max) in units of Myr. Default is None.
    ylim : tuple, optional
        Y-axis limits (min, max) in length_unit. Default is None.
    set_limits : bool, optional
        If True, apply xlim and ylim. Default is False.
    save_path : str, optional
        Directory for saving the figure. Default is ''.
    use_bound_only : bool, optional
        If True, use only bound stars data. Default is False.

    Returns:
    -------
    None
        Displays or saves the figure.
    """
    # Extract data
    mass_fractions, lagrangian_radii, timestamps = _extract_lagrangian_radii_data(
        save_directory, particle_type, use_bound_only
    )

    # Create figure
    plt.figure(figsize=(8, 2))
    plt.grid(which='minor')

    if set_limits and xlim is not None:
        plt.xlim(xlim.value_in(units.Myr))
    if set_limits and ylim is not None:
        plt.ylim(ylim.value_in(length_unit))

    # Generate colors
    colors = colormap(np.linspace(0, 1, len(lagrangian_radii)))[::-1]

    # Plot each Lagrangian radius
    for i, radii in enumerate(lagrangian_radii):
        plt.plot(timestamps.value_in(units.Myr), radii.value_in(length_unit),
                 color=colors[i], label=f'{int(mass_fractions[i] * 100)}%')

    plt.xlabel('t [Myr]')
    plt.ylabel(f'r [{length_unit}]')
    plt.title(f'Lagrangian radii of {particle_type}')

    if use_log_scale:
        plt.yscale('log')

    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))

    if save:
        filename = f'{save_path}lagrangian_radii_{particle_type}.png'
        plt.savefig(filename, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()


def plot_lagrangian_radii_comparison(save_directories, simulation_labels, particle_type='stars',
                                     mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]),
                                     save=False, save_path='', collisional_timescale=None,
                                     relaxation_timescale=None, use_bound_only=False,
                                     xlim=None, ylim=None, colormap=cm.viridis):
    """
    Compare Lagrangian radii across multiple simulations.

    Parameters:
    ----------
    save_directories : list
        List of directories where Lagrangian radii files are stored.
    simulation_labels : list
        Labels for each simulation.
    particle_type : str, optional
        Type of particles ('stars', 'gas', 'all'). Default is 'stars'.
    mass_fractions : array_like, optional
        Mass fractions to plot. Default is [0.1, 0.3, 0.5, 0.9].
    save : bool, optional
        If True, save the figure instead of displaying. Default is False.
    save_path : str, optional
        Directory for saving the figure. Default is ''.
    collisional_timescale : Amuse quantity, optional
        Collisional timescale for reference line. Default is None.
    relaxation_timescale : Amuse quantity, optional
        Relaxation timescale for reference line. Default is None.
    use_bound_only : bool, optional
        If True, use only bound stars data. Default is False.
    xlim : tuple, optional
        X-axis limits (min, max) in units of Myr. Default is None.
    ylim : tuple, optional
        Y-axis limits (min, max) in pc. Default is None.
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    # Validate input
    if len(save_directories) != len(simulation_labels):
        raise ValueError("Number of save_directories must match number of labels")

    # Initialize data storage
    simulation_data = {}

    # Print timescale information
    if collisional_timescale is not None:
        print(f'Collisional timescale: {collisional_timescale.value_in(units.Myr):.2f} [Myr]')
    if relaxation_timescale is not None:
        print(f'Relaxation timescale: {relaxation_timescale.value_in(units.Myr):.2f} [Myr]')

    # Process each simulation
    for i, (save_directory, label) in enumerate(zip(save_directories, simulation_labels)):
        mf_arr, lagrangian_radii, timestamps = _extract_lagrangian_radii_data(
            save_directory, particle_type, use_bound_only
        )

        simulation_data[label] = {
            'timestamps': timestamps,
            'lagrangian_radii': lagrangian_radii,
            'mass_fractions': mf_arr,
            'label': label
        }

    # Create figure with subplots for each simulation
    fig, axes = plt.subplots(len(simulation_labels), 1, figsize=(8, 3 * len(simulation_labels)),
                             sharex=True)
    plt.subplots_adjust(hspace=0.0)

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

            y_data = radii.value_in(units.pc)
            label_str = f'{int(mf_value * 100)}%'

            # Add legend only for top subplot
            if ax_idx == 0:
                ax.plot(times, y_data, color=colors[color_idx], linewidth=1.5, label=label_str)
            else:
                ax.plot(times, y_data, color=colors[color_idx], linewidth=1.5)

        ax.set_yscale('log')
        ax.set_ylabel(f'r [pc]   ({label})', fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(axis='y', which='both', left=True, right=True, labelleft=True)

        # Add timescale reference lines
        if collisional_timescale is not None:
            ax.axvline(x=collisional_timescale.value_in(units.Myr), color='mediumblue',
                       linestyle='dashed', linewidth=1, alpha=0.7, label=r'$t_{coll}$')
        if relaxation_timescale is not None:
            ax.axvline(x=relaxation_timescale.value_in(units.Myr), color='green',
                       linestyle='dashdot', linewidth=1, alpha=0.7, label=r'$t_{rel}$')

        # Set limits
        if xlim is not None:
            ax.set_xlim(xlim.value_in(units.Myr))
        if ylim is not None:
            ax.set_ylim(ylim.value_in(units.pc))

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

    # Set overall title
    if particle_type == 'stars':
        fig.suptitle('Stars Lagrangian Radii', fontsize=14)
    elif particle_type == 'gas':
        fig.suptitle('Gas Lagrangian Radii', fontsize=14)
    else:
        fig.suptitle('Gas + Stars Lagrangian Radii', fontsize=14)

    # Final formatting
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.0)

    if save:
        filename = f'{save_path}lagrangian_radii_{particle_type}_comparison.png'
        plt.savefig(filename, bbox_inches='tight', dpi=300, facecolor='white')
        print(f"Plot saved as: {filename}")
        plt.close()
    else:
        plt.show()

    return simulation_data