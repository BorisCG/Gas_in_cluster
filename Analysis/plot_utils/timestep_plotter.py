"""Timestep evolution plotting utility.

Reads ``sim_data/adaptive_tstep.csv`` through a
:class:`~snapshot.snapshot_reader.SnapshotReader` and builds a figure showing
the minimum and maximum stellar timesteps, the gas timestep, the gas
free-fall time and a reference line at the maximum gas timestep.

The function returns the Matplotlib ``(fig, ax)`` pair so callers can
customize or save the figure themselves. Timeline values are expressed in
Myr on the x-axis; timestep and time-axis limits use years and Myr
respectively.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def plot_timestep_evolution(snapshot_reader, first_index=0, 
                            y_lim=None, x_lim=None, use_log_x=False):
    """Plot the evolution of star and gas timesteps.

    Parameters
    ----------
    snapshot_reader : snapshot.snapshot_reader.SnapshotReader
        Reader whose ``path`` points to a simulation directory containing
        ``sim_data/adaptive_tstep.csv``.
    first_index : int, optional
        First row of the timestep table to include. Default is 0.
    y_lim : tuple of float, optional
        Y-axis limits ``(min, max)`` in years. Default is ``None``.
    x_lim : tuple of float, optional
        X-axis limits ``(min, max)`` in Myr. Default is ``None``.
    use_log_x : bool, optional
        If ``True``, use a logarithmic x-axis. Default is ``False``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    ax : matplotlib.axes.Axes
        Axes containing the timestep evolution curves.

    Notes
    -----
    The plotted quantities are ``min_stars_tstep_yr``,
    ``max_stars_tstep_yr``, ``Gas_tstep_yr`` and ``tff_gas_yr`` from
    ``adaptive_tstep.csv``; the last curve is a horizontal line at the
    maximum selected ``Gas_tstep_yr``. The y-axis is always logarithmic.
    When ``use_log_x=True``, avoid ``x_lim`` values ``<= 0`` because
    Matplotlib ignores non-positive limits on a logarithmic axis.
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

    return fig, ax