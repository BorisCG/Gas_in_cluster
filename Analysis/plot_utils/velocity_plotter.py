import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from Analysis.tools.snapshot_processing import (
    cumulative_velocity_dispersion,
    cumulative_momentum,
    cumulative_kinetic_energy,
    velocity_dispersion_at_lagrangian_radii,
    momentum_at_lagrangian_radii,
    kinetic_energy_at_lagrangian_radii,
    radial_momentum_flux_at_lagrangian_radii,
    apply_function_to_snapshots
)
from amuse.units import units


def _prepare_and_plot_profiles(snapshot_readers, simulation_labels, analysis_function,
                               colors, function_kwargs=None, index_spacing=1,
                               use_parallel=False, n_workers=1, chunk_size=10,
                               y_label='', title='', save=False, save_path='',
                               set_xlim=False, set_ylim=False, xlim=(0, 0), ylim=(0, 0),
                               invert_data=False, use_log_y=True):
    """
    Internal function to prepare data and plot profiles from multiple simulations.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    analysis_function : callable
        Function to apply to each snapshot.
    colors : list
        List of colors for different mass fraction lines.
    function_kwargs : dict, optional
        Keyword arguments for the analysis function. Default is None.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    y_label : str, optional
        Label for y-axis. Default is ''.
    title : str, optional
        Title for the plot. Default is ''.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim : bool, optional
        If True, set x-axis limits. Default is False.
    set_ylim : bool, optional
        If True, set y-axis limits. Default is False.
    xlim : tuple, optional
        X-axis limits (min, max). Default is (0, 0).
    ylim : tuple, optional
        Y-axis limits (min, max). Default is (0, 0).
    invert_data : bool, optional
        If True, invert the order of mass fractions. Default is False.
    use_log_y : bool, optional
        If True, use logarithmic scale for y-axis. Default is True.

    Returns:
    -------
    dict
        Dictionary containing the processed data for each simulation.
    """
    # Validate input
    if len(snapshot_readers) != len(simulation_labels):
        raise ValueError("Number of snapshot readers must match number of labels")

    # Initialize data storage
    simulation_data = {}
    mass_fractions = function_kwargs.get('mass_fractions')

    if mass_fractions is None:
        raise ValueError("mass_fractions must be provided in function_kwargs")

    # Process each simulation
    for i, (snapshot_reader, label) in enumerate(zip(snapshot_readers, simulation_labels)):
        print(f"\nProcessing simulation: {label}", flush=True)
        print("-" * 40, flush=True)

        data_i, timestamps_i = apply_function_to_snapshots(
            snapshot_reader=snapshot_reader,
            analysis_function=analysis_function,
            function_kwargs=function_kwargs,
            index_spacing=index_spacing,
            use_parallel=use_parallel,
            n_workers=n_workers,
            chunk_size=chunk_size
        )

        # Store all data
        simulation_data[label] = {
            'timestamps': timestamps_i,
            'data': data_i,
            'label': label
        }

    # Create figure with subplots for each simulation
    fig, axes = plt.subplots(len(simulation_labels), 1, figsize=(8, 3 * len(simulation_labels)),
                             sharex=True)

    # Handle single subplot case
    if len(simulation_labels) == 1:
        axes = [axes]

    plt.subplots_adjust(hspace=0.0)
    time_factor = (1 | units.s).value_in(units.yr)

    # Create plots
    for ax_idx, (ax, label) in enumerate(zip(axes, simulation_labels)):
        times = simulation_data[label]['timestamps'] * time_factor
        y_data = simulation_data[label]['data']

        for j, mf in enumerate(mass_fractions):
            # Invert order if requested
            idx = len(mass_fractions) - j - 1 if invert_data else j
            mf_value = mass_fractions[idx] if invert_data else mf

            x_to_plot = times[1:]
            y_to_plot = y_data[idx, :][1:]

            # Handle flux plots with positive values only for log scale
            if title.endswith('flux') and use_log_y:
                positive_mask = y_to_plot > 0
                x_to_plot = x_to_plot[positive_mask]
                y_to_plot = y_to_plot[positive_mask]

            # Remove NaN values
            valid_mask = ~np.isnan(y_to_plot)

            ax.plot(x_to_plot[valid_mask] / 1e6, y_to_plot[valid_mask],
                    color=colors[j], label=f'{mf_value:.2f}' if ax_idx == 0 else "")

        if use_log_y:
            ax.set_yscale('log')

        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(axis='y', which='both', left=True, right=True, labelleft=True)

        if set_xlim:
            ax.set_xlim(xlim)

        if set_ylim:
            ax.set_ylim(ylim)

    # Set consistent y-limits across all subplots
    all_ymins = []
    all_ymaxs = []
    for ax in axes:
        ymin, ymax = ax.get_ylim()
        all_ymins.append(ymin)
        all_ymaxs.append(ymax)

    global_ymin = min(all_ymins)
    global_ymax = max(all_ymaxs)

    for ax in axes:
        ax.set_ylim(global_ymin, global_ymax)

    # Set labels
    axes[-1].set_xlabel('Time (Myr)', fontsize=12)

    # Add legend only for top subplot
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02),
                   ncol=len(mass_fractions), frameon=True, fancybox=True)

    # Final formatting
    plt.tight_layout()
    plt.ylabel(y_label, fontsize=12)
    plt.subplots_adjust(hspace=0.0)

    if save:
        filename = title.replace(' ', '_') + '.png'
        plt.savefig(save_path + filename, bbox_inches='tight', dpi=300, facecolor='white')
        print(f"Plot saved as: {save_path + filename}")

    plt.show()

    return simulation_data


def plot_cumulative_velocity_dispersion(snapshot_readers, simulation_labels, mass_fractions,
                                        velocity_unit=units.km / units.s, use_bound_only=False,
                                        index_spacing=1, use_parallel=False, n_workers=1,
                                        chunk_size=10, save=False, save_path='',
                                        set_xlim=False, set_ylim=False, xlim=(0, 0), ylim=(0, 0),
                                        colormap=cm.viridis):
    """
    Plot cumulative velocity dispersion profiles for multiple simulations.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    mass_fractions : array_like
        Mass fractions at which to calculate velocity dispersion.
    velocity_unit : Amuse unit, optional
        Velocity unit for output. Default is units.km/units.s.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim, set_ylim : bool, optional
        If True, set axis limits. Default is False.
    xlim, ylim : tuple, optional
        Axis limits. Default is (0, 0).
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    function_kwargs = {
        'mass_fractions': mass_fractions,
        'velocity_unit': velocity_unit,
        'use_bound_only': use_bound_only
    }

    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    return _prepare_and_plot_profiles(
        snapshot_readers=snapshot_readers,
        simulation_labels=simulation_labels,
        analysis_function=cumulative_velocity_dispersion,
        colors=colors,
        function_kwargs=function_kwargs,
        index_spacing=index_spacing,
        use_parallel=use_parallel,
        n_workers=n_workers,
        chunk_size=chunk_size,
        y_label=r'$km/s$',
        title='Velocity dispersion',
        save=save,
        save_path=save_path,
        set_xlim=set_xlim,
        set_ylim=set_ylim,
        xlim=xlim,
        ylim=ylim,
        invert_data=False
    )


def plot_cumulative_momentum(snapshot_readers, simulation_labels, mass_fractions,
                             velocity_unit=units.km / units.s, mass_unit=units.MSun,
                             use_bound_only=False, use_density=False,
                             index_spacing=1, use_parallel=False, n_workers=1,
                             chunk_size=10, save=False, save_path='',
                             set_xlim=False, set_ylim=False, xlim=(0, 0), ylim=(0, 0),
                             colormap=cm.viridis):
    """
    Plot cumulative momentum profiles for multiple simulations.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    mass_fractions : array_like
        Mass fractions at which to calculate momentum.
    velocity_unit : Amuse unit, optional
        Velocity unit for output. Default is units.km/units.s.
    mass_unit : Amuse unit, optional
        Mass unit for output. Default is units.MSun.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_density : bool, optional
        If True, calculate specific momentum (momentum per mass). Default is False.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim, set_ylim : bool, optional
        If True, set axis limits. Default is False.
    xlim, ylim : tuple, optional
        Axis limits. Default is (0, 0).
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    function_kwargs = {
        'mass_fractions': mass_fractions,
        'velocity_unit': velocity_unit,
        'mass_unit': mass_unit,
        'use_bound_only': use_bound_only,
        'use_density': use_density
    }

    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    if use_density:
        y_label = r'$km/s$'
        title = 'Specific momentum profile'
    else:
        y_label = r'$M_{\odot} km/s$'
        title = 'Cumulative momentum profile'

    return _prepare_and_plot_profiles(
        snapshot_readers=snapshot_readers,
        simulation_labels=simulation_labels,
        analysis_function=cumulative_momentum,
        colors=colors,
        function_kwargs=function_kwargs,
        index_spacing=index_spacing,
        use_parallel=use_parallel,
        n_workers=n_workers,
        chunk_size=chunk_size,
        y_label=y_label,
        title=title,
        save=save,
        save_path=save_path,
        set_xlim=set_xlim,
        set_ylim=set_ylim,
        xlim=xlim,
        ylim=ylim,
        invert_data=False
    )


def plot_cumulative_kinetic_energy(snapshot_readers, simulation_labels, mass_fractions,
                                   velocity_unit=units.km / units.s, mass_unit=units.MSun,
                                   use_bound_only=False, use_density=False,
                                   index_spacing=1, use_parallel=False, n_workers=1,
                                   chunk_size=10, save=False, save_path='',
                                   set_xlim=False, set_ylim=False, xlim=(0, 0), ylim=(0, 0),
                                   colormap=cm.viridis):
    """
    Plot cumulative kinetic energy profiles for multiple simulations.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    mass_fractions : array_like
        Mass fractions at which to calculate kinetic energy.
    velocity_unit : Amuse unit, optional
        Velocity unit for output. Default is units.km/units.s.
    mass_unit : Amuse unit, optional
        Mass unit for output. Default is units.MSun.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_density : bool, optional
        If True, calculate specific kinetic energy (kinetic energy per mass).
        Default is False.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim, set_ylim : bool, optional
        If True, set axis limits. Default is False.
    xlim, ylim : tuple, optional
        Axis limits. Default is (0, 0).
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    function_kwargs = {
        'mass_fractions': mass_fractions,
        'velocity_unit': velocity_unit,
        'mass_unit': mass_unit,
        'use_bound_only': use_bound_only,
        'use_density': use_density
    }

    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    if use_density:
        y_label = r'$km^2/s^2$'
        title = 'Specific kinetic energy profile'
    else:
        y_label = r'$M_{\odot} km^2/s^2$'
        title = 'Cumulative kinetic energy profile'

    return _prepare_and_plot_profiles(
        snapshot_readers=snapshot_readers,
        simulation_labels=simulation_labels,
        analysis_function=cumulative_kinetic_energy,
        colors=colors,
        function_kwargs=function_kwargs,
        index_spacing=index_spacing,
        use_parallel=use_parallel,
        n_workers=n_workers,
        chunk_size=chunk_size,
        y_label=y_label,
        title=title,
        save=save,
        save_path=save_path,
        set_xlim=set_xlim,
        set_ylim=set_ylim,
        xlim=xlim,
        ylim=ylim,
        invert_data=False
    )


def plot_velocity_dispersion_profile(snapshot_readers, simulation_labels, mass_fractions,
                                     velocity_unit=units.km / units.s, use_bound_only=False,
                                     use_mass_fraction_envelope=False, particles_per_envelope=10,
                                     envelope_mass_fraction=0.1, index_spacing=1,
                                     use_parallel=False, n_workers=1, chunk_size=10,
                                     save=False, save_path='', set_xlim=False, set_ylim=False,
                                     xlim=(0, 0), ylim=(0, 0), colormap=cm.viridis):
    """
    Plot velocity dispersion profiles at Lagrangian radii for multiple simulations.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    mass_fractions : array_like
        Mass fractions at which to calculate velocity dispersion.
    velocity_unit : Amuse unit, optional
        Velocity unit for output. Default is units.km/units.s.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_mass_fraction_envelope : bool, optional
        If True, use mass fraction envelope method. Default is False.
    particles_per_envelope : int, optional
        Number of particles per envelope. Default is 10.
    envelope_mass_fraction : float, optional
        Mass percentage in the envelope. Default is 0.1.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim, set_ylim : bool, optional
        If True, set axis limits. Default is False.
    xlim, ylim : tuple, optional
        Axis limits. Default is (0, 0).
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    function_kwargs = {
        'mass_fractions': mass_fractions,
        'velocity_unit': velocity_unit,
        'use_bound_only': use_bound_only,
        'use_mass_fraction_envelope': use_mass_fraction_envelope,
        'particles_per_envelope': particles_per_envelope,
        'envelope_mass_fraction': envelope_mass_fraction
    }

    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    return _prepare_and_plot_profiles(
        snapshot_readers=snapshot_readers,
        simulation_labels=simulation_labels,
        analysis_function=velocity_dispersion_at_lagrangian_radii,
        colors=colors,
        function_kwargs=function_kwargs,
        index_spacing=index_spacing,
        use_parallel=use_parallel,
        n_workers=n_workers,
        chunk_size=chunk_size,
        y_label=r'$km/s$',
        title='Velocity dispersion profile',
        save=save,
        save_path=save_path,
        set_xlim=set_xlim,
        set_ylim=set_ylim,
        xlim=xlim,
        ylim=ylim,
        invert_data=False
    )


def plot_momentum_profile(snapshot_readers, simulation_labels, mass_fractions,
                          velocity_unit=units.km / units.s, mass_unit=units.MSun,
                          use_bound_only=False, use_mass_fraction_envelope=False,
                          particles_per_envelope=10, use_density=False, envelope_mass_fraction=0.1,
                          index_spacing=1, use_parallel=False, n_workers=1, chunk_size=10,
                          save=False, save_path='', set_xlim=False, set_ylim=False,
                          xlim=(0, 0), ylim=(0, 0), colormap=cm.viridis):
    """
    Plot momentum profiles at Lagrangian radii for multiple simulations.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    mass_fractions : array_like
        Mass fractions at which to calculate momentum.
    velocity_unit : Amuse unit, optional
        Velocity unit for output. Default is units.km/units.s.
    mass_unit : Amuse unit, optional
        Mass unit for output. Default is units.MSun.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_mass_fraction_envelope : bool, optional
        If True, use mass fraction envelope method. Default is False.
    particles_per_envelope : int, optional
        Number of particles per envelope. Default is 10.
    use_density : bool, optional
        If True, calculate specific momentum (momentum per mass). Default is False.
    envelope_mass_fraction : float, optional
        Mass percentage in the envelope. Default is 0.1.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim, set_ylim : bool, optional
        If True, set axis limits. Default is False.
    xlim, ylim : tuple, optional
        Axis limits. Default is (0, 0).
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    function_kwargs = {
        'mass_fractions': mass_fractions,
        'velocity_unit': velocity_unit,
        'mass_unit': mass_unit,
        'use_bound_only': use_bound_only,
        'use_mass_fraction_envelope': use_mass_fraction_envelope,
        'particles_per_envelope': particles_per_envelope,
        'use_density': use_density,
        'envelope_mass_fraction': envelope_mass_fraction
    }

    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    if use_density:
        y_label = r'$km/s$'
        title = 'Specific momentum profile'
    else:
        y_label = r'$M_{\odot} km/s$'
        title = 'Momentum profile'

    return _prepare_and_plot_profiles(
        snapshot_readers=snapshot_readers,
        simulation_labels=simulation_labels,
        analysis_function=momentum_at_lagrangian_radii,
        colors=colors,
        function_kwargs=function_kwargs,
        index_spacing=index_spacing,
        use_parallel=use_parallel,
        n_workers=n_workers,
        chunk_size=chunk_size,
        y_label=y_label,
        title=title,
        save=save,
        save_path=save_path,
        set_xlim=set_xlim,
        set_ylim=set_ylim,
        xlim=xlim,
        ylim=ylim,
        invert_data=True
    )


def plot_kinetic_energy_profile(snapshot_readers, simulation_labels, mass_fractions,
                                velocity_unit=units.km / units.s, mass_unit=units.MSun,
                                use_bound_only=False, use_mass_fraction_envelope=False,
                                particles_per_envelope=10, use_density=False, envelope_mass_fraction=0.1,
                                index_spacing=1, use_parallel=False, n_workers=1, chunk_size=10,
                                save=False, save_path='', set_xlim=False, set_ylim=False,
                                xlim=(0, 0), ylim=(0, 0), colormap=cm.viridis):
    """
    Plot kinetic energy profiles at Lagrangian radii for multiple simulations.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    mass_fractions : array_like
        Mass fractions at which to calculate kinetic energy.
    velocity_unit : Amuse unit, optional
        Velocity unit for output. Default is units.km/units.s.
    mass_unit : Amuse unit, optional
        Mass unit for output. Default is units.MSun.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_mass_fraction_envelope : bool, optional
        If True, use mass fraction envelope method. Default is False.
    particles_per_envelope : int, optional
        Number of particles per envelope. Default is 10.
    use_density : bool, optional
        If True, calculate specific kinetic energy (kinetic energy per mass).
        Default is False.
    envelope_mass_fraction : float, optional
        Mass percentage in the envelope. Default is 0.1.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim, set_ylim : bool, optional
        If True, set axis limits. Default is False.
    xlim, ylim : tuple, optional
        Axis limits. Default is (0, 0).
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    function_kwargs = {
        'mass_fractions': mass_fractions,
        'velocity_unit': velocity_unit,
        'mass_unit': mass_unit,
        'use_bound_only': use_bound_only,
        'use_mass_fraction_envelope': use_mass_fraction_envelope,
        'particles_per_envelope': particles_per_envelope,
        'use_density': use_density,
        'envelope_mass_fraction': envelope_mass_fraction
    }

    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    if use_density:
        y_label = r'$km^2/s^2$'
        title = 'Specific kinetic energy profile'
    else:
        y_label = r'$M_{\odot} km^2/s^2$'
        title = 'Kinetic energy profile'

    return _prepare_and_plot_profiles(
        snapshot_readers=snapshot_readers,
        simulation_labels=simulation_labels,
        analysis_function=kinetic_energy_at_lagrangian_radii,
        colors=colors,
        function_kwargs=function_kwargs,
        index_spacing=index_spacing,
        use_parallel=use_parallel,
        n_workers=n_workers,
        chunk_size=chunk_size,
        y_label=y_label,
        title=title,
        save=save,
        save_path=save_path,
        set_xlim=set_xlim,
        set_ylim=set_ylim,
        xlim=xlim,
        ylim=ylim,
        invert_data=False
    )


def plot_radial_momentum_flux(snapshot_readers, simulation_labels, mass_fractions,
                              velocity_unit=units.km / units.s, mass_unit=units.MSun,
                              use_bound_only=False, use_mass_fraction_envelope=False,
                              particles_per_envelope=10, use_density=False, envelope_mass_fraction=0.1,
                              index_spacing=1, use_parallel=False, n_workers=1, chunk_size=10,
                              save=False, save_path='', set_xlim=False, set_ylim=False,
                              xlim=(0, 0), ylim=(0, 0), colormap=cm.viridis):
    """
    Plot radial momentum flux (dot product of momentum and position) for multiple simulations.

    This function shows whether stars are moving inward or outward at different radii.

    Parameters:
    ----------
    snapshot_readers : list
        List of SnapshotReader instances for each simulation.
    simulation_labels : list
        Labels for each simulation.
    mass_fractions : array_like
        Mass fractions at which to calculate radial momentum flux.
    velocity_unit : Amuse unit, optional
        Velocity unit for output. Default is units.km/units.s.
    mass_unit : Amuse unit, optional
        Mass unit for output. Default is units.MSun.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is False.
    use_mass_fraction_envelope : bool, optional
        If True, use mass fraction envelope method. Default is False.
    particles_per_envelope : int, optional
        Number of particles per envelope. Default is 10.
    use_density : bool, optional
        If True, calculate specific flux (flux per mass). Default is False.
    envelope_mass_fraction : float, optional
        Mass percentage in the envelope. Default is 0.1.
    index_spacing : int, optional
        Spacing between snapshot indices. Default is 1.
    use_parallel : bool, optional
        If True, use parallel processing. Default is False.
    n_workers : int, optional
        Number of parallel workers. Default is 1.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 10.
    save : bool, optional
        If True, save the figure. Default is False.
    save_path : str, optional
        Directory path for saving. Default is ''.
    set_xlim, set_ylim : bool, optional
        If True, set axis limits. Default is False.
    xlim, ylim : tuple, optional
        Axis limits. Default is (0, 0).
    colormap : matplotlib colormap, optional
        Colormap for lines. Default is cm.viridis.

    Returns:
    -------
    dict
        Processed data from the simulations.
    """
    function_kwargs = {
        'mass_fractions': mass_fractions,
        'velocity_unit': velocity_unit,
        'mass_unit': mass_unit,
        'use_bound_only': use_bound_only,
        'use_mass_fraction_envelope': use_mass_fraction_envelope,
        'particles_per_envelope': particles_per_envelope,
        'use_density': use_density,
        'envelope_mass_fraction': envelope_mass_fraction
    }

    colors = colormap(np.linspace(0, 1, len(mass_fractions)))[::-1]

    if use_density:
        y_label = r'$km/s$'
        title = 'Specific radial momentum flux'
    else:
        y_label = r'$M_{\odot} km/s$'
        title = 'Radial momentum flux'

    return _prepare_and_plot_profiles(
        snapshot_readers=snapshot_readers,
        simulation_labels=simulation_labels,
        analysis_function=radial_momentum_flux_at_lagrangian_radii,
        colors=colors,
        function_kwargs=function_kwargs,
        index_spacing=index_spacing,
        use_parallel=use_parallel,
        n_workers=n_workers,
        chunk_size=chunk_size,
        y_label=y_label,
        title=title,
        save=save,
        save_path=save_path,
        set_xlim=set_xlim,
        set_ylim=set_ylim,
        xlim=xlim,
        ylim=ylim,
        invert_data=False,
        use_log_y=True
    )
