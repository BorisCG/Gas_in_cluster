"""
Plotting utilities for black hole formation mass criteria.

This module provides functions to visualize critical mass, relaxation mass,
BH efficiency, and other quantities related to black hole formation.
"""

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from amuse.units import units

import sys

sys.path.append('/home/bcuevas/Analysis/')
from tools.bh_formation_mass_criteria import compute_model_statistics

import directories_dict as dd


def adjust_to_data(x_data, y_data):

    def model(x, x_0, k, a):
        A = -k * (np.log10(x) - np.abs(x_0))
        return (1 + np.exp(A)) ** a

    popt, pcov = curve_fit(model, x_data, y_data, p0=[4, 4.63, -0.1])
    x_ = pow(10, np.linspace(np.log10(np.min(x_data)), np.log10(np.max(x_data)), 1000))
    y_ = model(x_, *popt)
    return x_, y_, popt, pcov

def get_data(model_names, target_time):
    # Compute statistics
    models_list = []
    virial_radii = []
    total_masses = []

    for model_name in model_names:
        model_dict, ic = dd.get_model(model_name)
        virial_radii.append(ic['rscale'])
        total_masses.append(ic['Mass'])
        models_list.append(model_dict)

    critical_masses, relaxation_masses, efficiencies, bh_masses, escaped_masses, timestamp = compute_model_statistics(
        models_list, model_names, virial_radii, total_masses, target_time
    )

    return critical_masses, relaxation_masses, efficiencies, bh_masses, escaped_masses, timestamp



def get_quantity(quantity_name, critical_masses, efficiencies, bh_masses, escaped_masses, timestamp,
                 model_names, target_time):

    # Y limit and initial mass
    y_lim = (-0.1, 1)
    m_ini = np.array([critical_masses[name]['Initial_mass'].value_in(units.MSun)
                      for name in model_names])

    # Simulation times for filtering
    t_sim_0 = np.array([timestamp[name]['0%'].value_in(units.yr)
                        for name in model_names]) | units.yr
    t_sim_5 = np.array([timestamp[name]['5%'].value_in(units.yr)
                        for name in model_names]) | units.yr
    t_sim_10 = np.array([timestamp[name]['10%'].value_in(units.yr)
                         for name in model_names]) | units.yr
    t_sim_20 = np.array([timestamp[name]['20%'].value_in(units.yr)
                         for name in model_names]) | units.yr

    if quantity_name == 'efficiency':
        y0 = np.array([efficiencies[name]['0%'] for name in model_names])
        y5 = np.array([efficiencies[name]['5%'] for name in model_names])
        y10 = np.array([efficiencies[name]['10%'] for name in model_names])
        y20 = np.array([efficiencies[name]['20%'] for name in model_names])
        label = r'$\epsilon_{BH}$'
        suffix = 'ebh'

    elif quantity_name == 'bh_fraction':
        y0 = np.array([bh_masses[name]['0%'].value_in(units.MSun) / m_ini[i]
                       for i, name in enumerate(model_names)])
        y5 = np.array([bh_masses[name]['5%'].value_in(units.MSun) / m_ini[i]
                       for i, name in enumerate(model_names)])
        y10 = np.array([bh_masses[name]['10%'].value_in(units.MSun) / m_ini[i]
                        for i, name in enumerate(model_names)])
        y20 = np.array([bh_masses[name]['20%'].value_in(units.MSun) / m_ini[i]
                        for i, name in enumerate(model_names)])
        label = r'$M_{BH}/M_{stars}$'
        suffix = 'bh_fraction'

    elif quantity_name == 'escaped_fraction':
        y0 = np.array([escaped_masses[name]['0%'].value_in(units.MSun) / m_ini[i]
                       for i, name in enumerate(model_names)])
        y5 = np.array([escaped_masses[name]['5%'].value_in(units.MSun) / m_ini[i]
                       for i, name in enumerate(model_names)])
        y10 = np.array([escaped_masses[name]['10%'].value_in(units.MSun) / m_ini[i]
                        for i, name in enumerate(model_names)])
        y20 = np.array([escaped_masses[name]['20%'].value_in(units.MSun) / m_ini[i]
                        for i, name in enumerate(model_names)])
        label = r'$M_{esc}/M_{stars}$'
        suffix = 'escaped_fraction'

    elif quantity_name == 'normalized_efficiency':
        y0 = np.array([efficiencies[name]['0%'] / efficiencies[name]['0%'] for name in model_names]) - 1
        y5 = np.array([efficiencies[name]['5%'] / efficiencies[name]['0%'] for name in model_names]) - 1
        y10 = np.array([efficiencies[name]['10%'] / efficiencies[name]['0%'] for name in model_names]) - 1
        y20 = np.array([efficiencies[name]['20%'] / efficiencies[name]['0%'] for name in model_names]) - 1
        label = r'$\epsilon_{BH}/\epsilon_{BH,0} - 1$'
        suffix = 'ebh_normalized'
        y_lim = None

    elif quantity_name == 'normalized_bh_mass':
        y0 = np.array([bh_masses[name]['0%'] / bh_masses[name]['0%'] - 1 for name in model_names])
        y5 = np.array([bh_masses[name]['5%'] / bh_masses[name]['0%'] - 1 for name in model_names])
        y10 = np.array([bh_masses[name]['10%'] / bh_masses[name]['0%'] - 1 for name in model_names])
        y20 = np.array([bh_masses[name]['20%'] / bh_masses[name]['0%'] - 1 for name in model_names])
        label = r'$M_{BH}/M_{BH,0} - 1$'
        suffix = 'normalized_bh_mass'
        y_lim = None

    else:
        raise ValueError("quantity must be 'efficiency', 'bh_fraction', 'escaped_fraction', 'normalized_efficiency' or 'normalized_bh_mass'")

    # Filter simulations that didn't reach target time
    y0[t_sim_0 < target_time * 0.95] = np.nan
    y5[t_sim_5 < target_time * 0.95] = np.nan
    y10[t_sim_10 < target_time * 0.95] = np.nan
    y20[t_sim_20 < target_time * 0.95] = np.nan

    return y0, y5, y10, y20, label, suffix, y_lim

def use_as_x(x_name, critical_masses, relaxation_masses, timestamp,
             model_names, target_time):

    # Simulation times for filtering
    t_sim_0 = np.array([timestamp[name]['0%'].value_in(units.yr)
                        for name in model_names]) | units.yr
    t_sim_5 = np.array([timestamp[name]['5%'].value_in(units.yr)
                        for name in model_names]) | units.yr
    t_sim_10 = np.array([timestamp[name]['10%'].value_in(units.yr)
                         for name in model_names]) | units.yr
    t_sim_20 = np.array([timestamp[name]['20%'].value_in(units.yr)
                         for name in model_names]) | units.yr

    m_ini = np.array([critical_masses[name]['Initial_mass'].value_in(units.MSun)
                      for name in model_names])

    m_crit_0 = np.array([critical_masses[name]['0%'].value_in(units.MSun)
                         for name in model_names])
    m_crit_5 = np.array([critical_masses[name]['5%'].value_in(units.MSun)
                         for name in model_names])
    m_crit_10 = np.array([critical_masses[name]['10%'].value_in(units.MSun)
                          for name in model_names])
    m_crit_20 = np.array([critical_masses[name]['20%'].value_in(units.MSun)
                          for name in model_names])

    m_relax_0 = np.array([relaxation_masses[name]['0%'].value_in(units.MSun)
                          for name in model_names])
    m_relax_5 = np.array([relaxation_masses[name]['5%'].value_in(units.MSun)
                          for name in model_names])
    m_relax_10 = np.array([relaxation_masses[name]['10%'].value_in(units.MSun)
                           for name in model_names])
    m_relax_20 = np.array([relaxation_masses[name]['20%'].value_in(units.MSun)
                           for name in model_names])

    if x_name=='Mrelax_rate':
        x_0 = m_ini / m_relax_0
        x_5 = m_ini * 1.05 / m_relax_5
        x_10 = m_ini * 1.1 / m_relax_10
        x_20 = m_ini * 1.2 / m_relax_20
        x_label = r'$M_{ini}/M_{relax}$'
        filename_x = 'Mrelax'
    elif x_name=='Mcrit_rate':
        x_0 = m_ini / m_crit_0
        x_5 = m_ini * 1.05 / m_crit_5
        x_10 = m_ini * 1.1 / m_crit_10
        x_20 = m_ini * 1.2 / m_crit_20
        x_label = r'$M_{ini}/M_{crit}$'
        filename_x = 'Mcrit'
    elif x_name=='gas_fraction':
        x_0 = (m_ini / m_ini)*0
        x_5 = x_0 + .05
        x_10 = x_0 + .1
        x_20 = x_0 + .2
        x_label = r'$M_{gas}/M_{stars}$'
        filename_x = 'gas_fraction'
    elif x_name=='Mcrit_rate_norm':
        x_0 = (m_ini/m_crit_0)/(m_ini/m_crit_0)
        x_5 = (m_ini*1.05/m_crit_5)/(m_ini/m_crit_0)
        x_10 = (m_ini*1.1/m_crit_10)/(m_ini/m_crit_0)
        x_20 = (m_ini*1.2/m_crit_20)/(m_ini/m_crit_0)
        x_label = r'$(M/M_{crit})/(M_0/M_{crit,0})$'
        filename_x = 'Mcrit_Mrelax_rate'
    else:
        raise ValueError("x_name must be 'Mrelax_rate', 'Mcrit_rate', 'gas_fraction' or 'Mcrit_rate_norm'")

    # Filter simulations that didn't reach target time
    x_0[t_sim_0 < target_time * 0.95] = np.nan
    x_5[t_sim_5 < target_time * 0.95] = np.nan
    x_10[t_sim_10 < target_time * 0.95] = np.nan
    x_20[t_sim_20 < target_time * 0.95] = np.nan

    return x_0, x_5, x_10, x_20, x_label, filename_x


def plot_quantity_vs_mass_ratio_unified(model_names, model_symbols, target_time, computed_data = None, quantity='efficiency',
                                        save_path='', show_plot=True):
    """
    Plot a quantity against mass ratio with two panels:
    - Left panel: x = M_ini / M_relax, vertical line at x=1
    - Right panel: x = M_ini / M_crit, vertical line at x=1
    All models are shown in both panels (no filtering by M < Mcrit or M > Mcrit).

    Model legend is placed above the left panel only (Option A).

    Parameters:
    ----------
    model_names : list
        List of model names (e.g., ['A', 'B', 'C']).
    model_symbols : list
        List of marker symbols for each model.
    target_time : Amuse quantity
        Hubble time or simulation time to evaluate.
    computed_data : dict, optional
        Dictionary of computed data. Default is None. If None, data is calculated.
    quantity : str, optional
        Quantity to plot: 'efficiency', 'bh_fraction', 'escaped_fraction', 'normalized_efficiency', 'normalized_bh_mass'.
        Default is 'efficiency'.
    save_path : str, optional
        Directory to save the figure. Default is ''.
    show_plot : bool, optional
        If True, display the plot. Default is True.

    Returns:
    -------
    tuple
        (fig, axes) for further customization if needed.
    """
    if computed_data is None:
        # Compute statistics
        critical_masses, relaxation_masses, efficiencies, bh_masses, escaped_masses, timestamp = get_data(model_names, target_time)

    else:
        critical_masses = computed_data['critical_masses']
        relaxation_masses = computed_data['relaxation_masses']
        efficiencies = computed_data['efficiencies']
        bh_masses = computed_data['bh_mass']
        escaped_masses = computed_data['escaped_masses']
        timestamp = computed_data['timestamp']

    # Data to plot
    y_0, y_5, y_10, y_20, y_label, filename_suffix, y_lim = get_quantity(quantity_name = quantity, critical_masses = critical_masses,
                                                              efficiencies = efficiencies, bh_masses = bh_masses,
                                                              escaped_masses = escaped_masses, timestamp = timestamp,
                                                              model_names = model_names, target_time = target_time)

    x_relax_0, x_relax_5, x_relax_10, x_relax_20, x_label, filename_x = use_as_x(x_name='Mrelax_rate',
                                                                                 critical_masses = critical_masses,
                                                                                 relaxation_masses = relaxation_masses,
                                                                                 timestamp = timestamp,
                                                                                 target_time = target_time,
                                                                                 model_names = model_names)

    x_crit_0, x_crit_5, x_crit_10, x_crit_20, x_label, filename_x = use_as_x(x_name='Mcrit_rate',
                                                                             critical_masses=critical_masses,
                                                                             timestamp = timestamp,
                                                                             target_time = target_time,
                                                                             relaxation_masses=relaxation_masses,
                                                                             model_names=model_names)

    # Create figure with two panels (share y-axis)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    plt.subplots_adjust(wspace=0.3)

    colors = ['blue', 'green', 'red', 'purple']
    gas_labels = ['0%', '5%', '10%', '20%']

    # Plot left panel (x = M_ini / M_relax)
    for i, name in enumerate(model_names):
        axes[0].plot(x_relax_0[i], y_0[i], marker=model_symbols[i], ls='', color=colors[0], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[0].plot(x_relax_5[i], y_5[i], marker=model_symbols[i], ls='', color=colors[1], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[0].plot(x_relax_10[i], y_10[i], marker=model_symbols[i], ls='', color=colors[2], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[0].plot(x_relax_20[i], y_20[i], marker=model_symbols[i], ls='', color=colors[3], markersize=8, markeredgecolor='black', markeredgewidth=0.5)

    # Plot right panel (x = M_ini / M_crit)
    for i, name in enumerate(model_names):
        axes[1].plot(x_crit_0[i], y_0[i], marker=model_symbols[i], ls='', color=colors[0], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[1].plot(x_crit_5[i], y_5[i], marker=model_symbols[i], ls='', color=colors[1], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[1].plot(x_crit_10[i], y_10[i], marker=model_symbols[i], ls='', color=colors[2], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[1].plot(x_crit_20[i], y_20[i], marker=model_symbols[i], ls='', color=colors[3], markersize=8, markeredgecolor='black', markeredgewidth=0.5)

    # Add adjusted model
    if quantity=='efficiency':
        mask_0 = ~np.isnan(y_0)
        mask_5 = ~np.isnan(y_5)
        mask_10 = ~np.isnan(y_10)
        mask_20 = ~np.isnan(y_20)

        x_data = np.array(list(x_crit_0[mask_0]) + list(x_crit_5[mask_5]) + list(x_crit_10[mask_10]) + list(x_crit_20[mask_20]))
        y_data = np.array(list(y_0[mask_0]) + list(y_5[mask_5]) + list(y_10[mask_10]) + list(y_20[mask_20]))
        x_model, y_model, popt, pcov = adjust_to_data(x_data, y_data)
        axes[1].plot(x_model, y_model, ls='-.', color='black')
        print('Model parameters', flush=True)
        print(f'x_0: {popt[0]} | k: {popt[1]} | a: {popt[2]}')

    # Add vertical lines at x=1
    axes[0].axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.7)
    axes[1].axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.7)

    # Add color legend to left panel (inside)
    color_legend_elements = [Line2D([0], [0], marker='o', color='w',
                                    markerfacecolor=colors[j], label=gas_labels[j])
                             for j in range(4)]
    color_legend = axes[0].legend(handles=color_legend_elements, title='gas %',
                                  loc='upper right', framealpha=0.8, fontsize=9)

    # Add model legend above left panel
    model_legend_elements = [Line2D([0], [0], marker=model_symbols[i], color='w',
                                    markerfacecolor='black', label=model_names[i], markersize=8)
                             for i in range(len(model_names))]

    axes[0].legend(handles=model_legend_elements, title='Model',
                   loc='upper center', bbox_to_anchor=(0.5, 1.15),
                   ncol=min(6, len(model_names)), framealpha=0.8, fontsize=8, title_fontsize=9)

    # Re-add color legend (it gets overwritten by the model legend)
    axes[0].add_artist(color_legend)

    # Labels and scales
    axes[0].set_ylabel(y_label)
    axes[1].set_ylabel('')  # No y-label on right panel (share y-axis)
    axes[0].set_xlabel(r'$M_{ini}/M_{relax}$')
    axes[1].set_xlabel(r'$M_{ini}/M_{crit}$')

    axes[0].set_xscale('log')
    axes[1].set_xscale('log')

    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[1].grid(True, alpha=0.3, linestyle='--')

    # Set same y-limits for both panels
    if y_lim is not None:
        axes[0].set_ylim(y_lim)
        axes[1].set_ylim(y_lim)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)  # Space for top legend

    if save_path:
        filename = f'{save_path}{filename_suffix}_vs_mass_ratio_unified.png'
        plt.savefig(filename, dpi=300)
        print('Figure saved to', filename, flush=True)

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig, axes


def plot_two_quantities_vs_mass_ratio(model_names, model_symbols, target_time, computed_data = None, left_quantity='efficiency',
                                      right_quantity='bh_fraction', x_quantity='Mcrit_rate', save_path='', show_plot=True):
    """
    Plot two different quantities against mass ratio, one per panel.
    Both panels share the same x-axis (M_ini/M_crit or M_ini/M_relax).

    Model legend is placed above the left panel (Option A).

    Parameters:
    ----------
    model_names : list
        List of model names (e.g., ['A', 'B', 'C']).
    model_symbols : list
        List of marker symbols for each model.
    target_time : Amuse quantity
        Hubble time or simulation time to evaluate.
    computed_data : dict, optional
        Dictionary of computed data. Default is None. If None, data is calculated.
    left_quantity : str, optional
        Quantity for left panel: 'efficiency', 'bh_fraction', 'escaped_fraction', 'normalized_efficiency', 'normalized_bh_mass'.
        Default is 'efficiency'.
    right_quantity : str, optional
        Quantity for right panel: 'efficiency', 'bh_fraction', 'escaped_fraction', 'normalized_efficiency', 'normalized_bh_mass'.
        Default is 'bh_fraction'.
    x_quantity : str, optional
        Quantity for x-axis: 'Mcrit_rate', 'Mrelax_rate', 'gas_fraction', 'Mcrit_rate_norm'.
        Default is 'Mcrit_rate'
    save_path : str, optional
        Directory to save the figure. Default is ''.
    show_plot : bool, optional
        If True, display the plot. Default is True.

    Returns:
    -------
    tuple
        (fig, axes) for further customization if needed.
    """
    if computed_data is None:
        # Compute statistics
        critical_masses, relaxation_masses, efficiencies, bh_masses, escaped_masses, timestamp = get_data(model_names,
                                                                                                          target_time)

    else:
        critical_masses = computed_data['critical_masses']
        relaxation_masses = computed_data['relaxation_masses']
        efficiencies = computed_data['efficiencies']
        bh_masses = computed_data['bh_mass']
        escaped_masses = computed_data['escaped_masses']
        timestamp = computed_data['timestamp']

    # Extract data

    # Get quantities
    (y_left_0, y_left_5, y_left_10, y_left_20,
     y_left_label, left_suffix, y_lim) = get_quantity(quantity_name=left_quantity,
                                                      critical_masses=critical_masses,
                                                      efficiencies=efficiencies,
                                                      bh_masses=bh_masses,
                                                      escaped_masses=escaped_masses,
                                                      timestamp=timestamp,
                                                      model_names=model_names,
                                                      target_time=target_time)

    (y_right_0, y_right_5, y_right_10, y_right_20,
     y_right_label, right_suffix, y_lim) = get_quantity(quantity_name=right_quantity,
                                                        critical_masses=critical_masses,
                                                        efficiencies=efficiencies,
                                                        bh_masses=bh_masses,
                                                        escaped_masses=escaped_masses,
                                                        timestamp=timestamp,
                                                        model_names=model_names,
                                                        target_time=target_time)

    x_0, x_5, x_10, x_20, x_label, filename_x = use_as_x(x_name = x_quantity,
                                                         critical_masses=critical_masses,
                                                         relaxation_masses=relaxation_masses,
                                                         timestamp=timestamp,
                                                         model_names=model_names,
                                                         target_time=target_time)

    # Create figure with two panels (share x-axis)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharex=True)
    plt.subplots_adjust(wspace=0.3)

    colors = ['blue', 'green', 'red', 'purple']
    gas_labels = ['0%', '5%', '10%', '20%']


    # Modified logaritmic scale for 'Mcrit_rate_norm'
    if x_quantity == 'Mcrit_rate_norm':
        x_0 = np.log10(x_0)
        x_5 = np.log10(x_5)
        x_10 = np.log10(x_10)
        x_20 = np.log10(x_20)
        x_label = f'np.log10[{x_label}]'

    # Plots lines for each model:
    if x_quantity in ['gas_fraction', 'Mcrit_rate_norm']:
        for i, name in enumerate(model_names):
            x_model = np.array([x_0[i], x_5[i], x_10[i], x_20[i]])
            y_model_left = np.array([y_left_0[i], y_left_5[i], y_left_10[i], y_left_20[i]])
            y_model_right = np.array([y_right_0[i], y_right_5[i], y_right_10[i], y_right_20[i]])
            axes[0].plot(x_model, y_model_left, ls='--', color='grey', markersize=8)
            axes[1].plot(x_model, y_model_right, ls='--', color='grey', markersize=8)

    # Plot vertical lines
    if x_quantity in ['Mrelax_rate', 'Mcrit_rate']:
        axes[0].axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.7)
        axes[1].axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.7)


    # Plot left and right panel
    for i, name in enumerate(model_names):
        if left_quantity not in ['normalized_efficiency', 'normalized_bh_mass']:
            axes[0].plot(x_0[i], y_left_0[i], marker=model_symbols[i], ls='', color=colors[0],
                         markersize=8,markeredgecolor='black', markeredgewidth=0.5)

        if right_quantity not in ['normalized_efficiency', 'normalized_bh_mass']:
            axes[1].plot(x_0[i], y_right_0[i], marker=model_symbols[i], ls='', color=colors[0], markersize=8,
                         markeredgecolor='black', markeredgewidth=0.5)

        # Left quantity
        axes[0].plot(x_5[i], y_left_5[i], marker=model_symbols[i], ls='', color=colors[1], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[0].plot(x_10[i], y_left_10[i], marker=model_symbols[i], ls='', color=colors[2], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[0].plot(x_20[i], y_left_20[i], marker=model_symbols[i], ls='', color=colors[3], markersize=8, markeredgecolor='black', markeredgewidth=0.5)

        # Right quantity
        axes[1].plot(x_5[i], y_right_5[i], marker=model_symbols[i], ls='', color=colors[1], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[1].plot(x_10[i], y_right_10[i], marker=model_symbols[i], ls='', color=colors[2], markersize=8, markeredgecolor='black', markeredgewidth=0.5)
        axes[1].plot(x_20[i], y_right_20[i], marker=model_symbols[i], ls='', color=colors[3], markersize=8, markeredgecolor='black', markeredgewidth=0.5)

    # Add adjusted model
    if left_quantity == 'efficiency' and x_quantity=='Mcrit_rate':
        mask_0 = ~np.isnan(y_left_0)
        mask_5 = ~np.isnan(y_left_5)
        mask_10 = ~np.isnan(y_left_10)
        mask_20 = ~np.isnan(y_left_20)

        x_data = np.array(list(x_0[mask_0]) + list(x_5[mask_5]) + list(x_10[mask_10]) + list(x_20[mask_20]))
        y_data = np.array(list(y_left_0[mask_0]) + list(y_left_5[mask_5]) + list(y_left_10[mask_10]) + list(y_left_20[mask_20]))
        x_model, y_model, popt, pcov = adjust_to_data(x_data, y_data)
        axes[0].plot(x_model, y_model, ls='-.', color='black')
        print('Model parameters', flush=True)
        print(f'x_0: {popt[0]} | k: {popt[1]} | a: {popt[2]}')

    if right_quantity == 'efficiency' and x_quantity == 'Mcrit_rate':
        mask_0 = ~np.isnan(y_right_0)
        mask_5 = ~np.isnan(y_right_5)
        mask_10 = ~np.isnan(y_right_10)
        mask_20 = ~np.isnan(y_right_20)

        x_data = np.array(list(x_0[mask_0]) + list(x_5[mask_5]) + list(x_10[mask_10]) + list(x_20[mask_20]))
        y_data = np.array(list(y_right_0[mask_0]) + list(y_right_5[mask_5]) + list(y_right_10[mask_10]) + list(y_right_20[mask_20]))
        x_model, y_model, popt, pcov = adjust_to_data(x_data, y_data)
        axes[1].plot(x_model, y_model, ls='-.', color='black')
        print('Model parameters', flush=True)
        print(f'x_0: {popt[0]} | k: {popt[1]} | a: {popt[2]}')

    # Add color legend to left panel (inside)
    color_legend_elements = [Line2D([0], [0], marker='o', color='w',
                                    markerfacecolor=colors[j], label=gas_labels[j])
                             for j in range(4)]
    color_legend = axes[0].legend(handles=color_legend_elements, title='gas %',
                                  framealpha=0.8, fontsize=9)

    # Add model legend above left panel
    model_legend_elements = [Line2D([0], [0], marker=model_symbols[i], color='w',
                                    markerfacecolor='black', label=model_names[i], markersize=8)
                             for i in range(len(model_names))]

    axes[0].legend(handles=model_legend_elements, title='Model',
                   loc='upper center', bbox_to_anchor=(0.5, 1.15),
                   ncol=min(6, len(model_names)), framealpha=0.8, fontsize=8, title_fontsize=9)

    # Re-add color legend (it gets overwritten by the model legend)
    axes[0].add_artist(color_legend)

    # Labels and scales
    axes[0].set_ylabel(y_left_label)
    axes[1].set_ylabel(y_right_label)

    # Position y-labels: left on left, right on right
    axes[0].yaxis.set_label_position('left')
    axes[1].yaxis.set_label_position('right')

    # X-label (shared, only on bottom)
    axes[1].set_xlabel(x_label)
    axes[0].set_xlabel('')  # No x-label on left panel (shared)

    if x_quantity not in ['gas_fraction', 'Mcrit_rate_norm']:
        axes[0].set_xscale('log')
        axes[1].set_xscale('log')
        xmin = min(axes[0].get_xlim()[0], axes[1].get_xlim()[0])
    else:
        xmin = min(axes[0].get_xlim()[0], axes[1].get_xlim()[0])

    xmax = max(axes[0].get_xlim()[1], axes[1].get_xlim()[1])

    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[1].grid(True, alpha=0.3, linestyle='--')

    # Set same x-limits for both panels
    axes[0].set_xlim(xmin, xmax)
    axes[1].set_xlim(xmin, xmax)

    if y_lim is not None:
        axes[0].set_ylim(y_lim)
        axes[1].set_ylim(y_lim)

    else:
        ymin = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
        ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
        axes[0].set_ylim(ymin, ymax)
        axes[1].set_ylim(ymin, ymax)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)  # Space for top legend

    if save_path:
        filename = f'{save_path}{left_suffix}_{right_suffix}_vs_{filename_x}_two_panels.png'
        plt.savefig(filename, dpi=300)
        print(f'Figure saved to {filename}', flush=True)

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig, axes
