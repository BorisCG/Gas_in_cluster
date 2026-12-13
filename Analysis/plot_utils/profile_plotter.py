import numpy as np
import matplotlib.pyplot as plt


def add_profile_to_dict(profile_dict, radial_positions, profile_values, key):
    """
    Adds a radial profile to a dictionary for later plotting.

    Parameters:
    ----------
    profile_dict : dict
        Dictionary to store the profile.
    radial_positions : Quantity array
        Radial positions from the profile calculation.
    profile_values : Quantity array
        Profile values from the calculation.
    key : str
        Key identifier for this profile (e.g., 't=0', 't=10 Myr').

    Returns:
    -------
    None
        The dictionary is modified in place.
    """
    profile_dict[key] = (radial_positions, profile_values)


def plot_profiles(profile_dict, title, x_unit, y_unit, colormap='viridis',
                  save=False, save_path=''):
    """
    Plots multiple radial profiles from a dictionary.

    Creates two side-by-side plots: linear scale (left) and logarithmic scale (right).

    Parameters:
    ----------
    profile_dict : dict
        Dictionary containing profiles with format {key: (radial_positions, profile_values)}.
    title : str
        Title for the overall figure.
    x_unit : Amuse unit
        Unit for the x-axis (radial positions).
    y_unit : Amuse unit
        Unit for the y-axis (profile values).
    colormap : str, optional
        Matplotlib colormap name for line colors. Default is 'viridis'.
    save : bool, optional
        If True, saves the figure instead of displaying. Default is False.
    save_path : str, optional
        Directory path for saving the figure. Default is empty string.

    Returns:
    -------
    None
        Displays or saves the figure.
    """
    # Create figure with two subplots
    fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(12, 5),
                                            gridspec_kw={'width_ratios': [1, 1]})

    keys = list(profile_dict.keys())
    num_profiles = len(keys)

    # Generate colors from colormap
    colors = [plt.get_cmap(colormap)(i) for i in np.linspace(0, 1, num_profiles + 2)[1:-1]]

    # Linear scale plot (left)
    for key, color in zip(keys, colors):
        radial_positions, profile_values = profile_dict[key]
        ax_linear.plot(radial_positions.value_in(x_unit),
                       profile_values.value_in(y_unit),
                       color=color)

    ax_linear.set_xlabel(str(x_unit))
    ax_linear.set_ylabel(str(y_unit))
    ax_linear.grid(True)

    # Logarithmic scale plot (right)
    for key, color in zip(keys, colors):
        radial_positions, profile_values = profile_dict[key]
        ax_log.plot(radial_positions.value_in(x_unit),
                    abs(profile_values.value_in(y_unit)),
                    color=color,
                    label=key)

    ax_log.set_yscale('log')
    ax_log.legend(loc='upper right')
    ax_log.grid(True, which="both", ls="-")
    ax_log.set_xlabel(str(x_unit))

    # Set title
    plt.suptitle(title, fontsize=14)

    # Adjust layout
    plt.tight_layout()

    if save:
        # Sanitize filename by replacing spaces with underscores
        filename = title.replace(" ", "_") + '.png'
        plt.savefig(save_path + filename, dpi=300)
        plt.close()
    else:
        plt.show()
        plt.close()