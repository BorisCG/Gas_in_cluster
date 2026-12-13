import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def plot_timestep_evolution(snapshot_reader, first_index=0, save=False, save_path='',
                            gas_fraction_label='10', y_lim=None, x_lim=None, use_log_x=False):
    """
    Plot the evolution of timesteps from the simulation.

    Displays:
    - Minimum and maximum star timesteps
    - Gas timestep
    - Gas freefall time
    - Maximum gas timestep (reference line)

    Parameters:
    ----------
    snapshot_reader : SnapshotReader
        SnapshotReader instance for the simulation.
    first_index : int, optional
        Starting index for reading the timestep data. Default is 0.
    save : bool, optional
        If True, saves the figure. Default is False.
    save_path : str, optional
        Directory for saving the figure. Default is ''.
    gas_fraction_label : str, optional
        Label for gas fraction in filename. Default is '10'.
    y_lim : tuple, optional
        Y-axis limits (min, max) in years. Default is None.
    x_lim : tuple, optional
        X-axis limits (min, max) in Myr. Default is None.
    use_log_x : bool, optional
        If True, use logarithmic scale for x-axis. Default is False.

    Returns:
    -------
    None
        Displays or saves the figure.
    """
    # Load timestep data
    timestep_data = pd.read_csv(snapshot_reader.path + 'sim_data/adaptive_tstep.csv')[first_index:]

    # Extract data
    simulation_time_myr = np.array(timestep_data['time_sim_yr']) / 1e6
    stars_min_tstep_yr = np.array(timestep_data['min_stars_tstep_yr'])
    stars_max_tstep_yr = np.array(timestep_data['max_stars_tstep_yr'])
    gas_tstep_yr = np.array(timestep_data['Gas_tstep_yr'])
    gas_freefall_time_yr = np.array(timestep_data['tff_gas_yr'])
    gas_max_tstep_yr = np.ones(len(gas_tstep_yr)) * np.max(gas_tstep_yr)

    # Generate colors
    colormap = cm.viridis
    colors = colormap(np.linspace(0.2, 0.8, 4))[::-1]

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 3))

    # Plot timestep evolution
    ax.plot(simulation_time_myr, stars_min_tstep_yr, color=colors[0],
            label=r'$\Delta t_{stars, min}$')
    ax.plot(simulation_time_myr, stars_max_tstep_yr, color=colors[1],
            label=r'$\Delta t_{stars, max}$')
    ax.plot(simulation_time_myr, gas_tstep_yr, color='blue',
            label=r'$\Delta t_{gas}$')
    ax.plot(simulation_time_myr, gas_freefall_time_yr, color=colors[3],
            label=r'$t_{ff, gas}$')
    ax.plot(simulation_time_myr, gas_max_tstep_yr, '--', color='black',
            label=r'$\Delta t_{gas, max}$')

    # Formatting
    ax.set_title("Timestep Evolution")
    ax.set_ylabel(r"log $\Delta t$ [yr]")
    ax.set_xlabel("Simulation Time [Myr]")
    ax.set_yscale('log')

    if use_log_x:
        ax.set_xscale('log')

    ax.grid(True)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)

    # Set axis limits
    if y_lim is not None:
        ax.set_ylim(y_lim)
    if x_lim is not None:
        ax.set_xlim(x_lim)

    # Save or display
    if save:
        filename = f'{save_path}timestep_gas_fraction_{gas_fraction_label}.png'
        plt.savefig(filename, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()

    plt.close()