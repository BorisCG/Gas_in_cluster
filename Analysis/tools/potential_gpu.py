# AMUSE libraries
from amuse.units import units, constants

# Visualization libraries
import matplotlib.pyplot as plt

# Numerical libraries
import numpy as np
import cupy as cp
import time


def _calculate_num_iterations(total_elements, block_size):
    """
    Calculates the number of iterations needed to process all elements in blocks.

    Parameters:
    ----------
    total_elements : int
        Total number of elements to process.
    block_size : int
        Number of elements per block.

    Returns:
    -------
    int
        Number of iterations/blocks needed.
    """
    if total_elements % block_size == 0:
        return int(total_elements / block_size)
    else:
        return int(total_elements / block_size) + 1


def compute_nearest_neighbor_distances_gpu(particles, block_size, length_unit):
    """
    Computes the distance to the nearest neighbor for each particle using GPU acceleration.

    Parameters:
    ----------
    particles : ParticleSet
        AMUSE particle set containing positions.
    block_size : int
        Number of particles to process per GPU block/chunk.
    length_unit : Amuse unit
        Unit for the output distances (e.g., units.AU, units.pc).

    Returns:
    -------
    Amuse quantity array
        Array of nearest neighbor distances for each particle.
    """
    # Convert to CuPy arrays
    num_particles = len(particles)
    particle_positions = cp.array([p.position.value_in(length_unit) for p in particles], dtype=cp.float32)
    nearest_distances = cp.zeros(len(particles))

    print('Calculating distances...', flush=True)
    print(f'Total number of particles: {num_particles}', flush=True)
    print(f'Particles per block: {block_size}', flush=True)
    print(f'Total blocks: {num_particles // block_size}', flush=True)
    print('', flush=True)

    total_blocks = _calculate_num_iterations(num_particles, block_size)
    block_counter = 0

    for start_idx in range(0, num_particles, block_size):
        block_counter += 1
        end_idx = min(start_idx + block_size, num_particles)
        current_block = particle_positions[start_idx:end_idx]

        # Compute distances between current block and all particles
        position_diff = current_block[:, cp.newaxis, :] - particle_positions[cp.newaxis, :, :]
        distances = cp.sqrt(cp.sum(position_diff ** 2, axis=2))

        # Set self-distance to infinity
        for j in range(start_idx, end_idx):
            distances[j - start_idx, j] = cp.inf

        # Store minimum distance for each particle in the block
        nearest_distances[start_idx:end_idx] = cp.min(distances, axis=1)

        print(f'  Processed block {block_counter}/{total_blocks}', flush=True)

    print('', flush=True)
    return nearest_distances.get() | length_unit


def compute_potential_gpu(particles, block_size, softening_length):
    """
    Computes the gravitational potential energy per particle using GPU acceleration.

    Parameters:
    ----------
    particles : ParticleSet
        AMUSE particle set containing positions and masses.
    block_size : int
        Number of particles to process per GPU block/chunk.
    softening_length : Amuse quantity
        Plummer softening length (epsilon).

    Returns:
    -------
    Amuse quantity array
        Gravitational potential for each particle (units: m^2/s^2).
    """
    gravitational_constant = cp.float32(constants.G.value_in(constants.G.unit))
    softening_squared = cp.float32(softening_length.value_in(units.m) ** 2)

    num_particles = len(particles)
    particle_positions = cp.array([p.position.value_in(units.m) for p in particles], dtype=cp.float32)
    particle_masses = cp.array(particles.mass.value_in(units.kg), dtype=cp.float32)
    gravitational_potential = cp.zeros(len(particles), dtype=cp.float32)

    total_blocks = _calculate_num_iterations(num_particles, block_size)
    block_counter = 0

    for start_idx in range(0, num_particles, block_size):
        block_counter += 1
        end_idx = min(start_idx + block_size, num_particles)
        current_block = particle_positions[start_idx:end_idx]

        # Compute distances between current block and all particles
        position_diff = current_block[:, cp.newaxis, :] - particle_positions[cp.newaxis, :, :]
        distances = cp.sqrt(cp.sum(position_diff ** 2, axis=2))
        distances[distances <= 0] = 1.0

        # Compute softened inverse distance
        inverse_distance = 1.0 / cp.sqrt(distances ** 2 + softening_squared)

        # Set self-contribution to zero
        for j in range(start_idx, end_idx):
            inverse_distance[j - start_idx, j] = 0.0

        # Compute potential for particles in this block
        gravitational_potential[start_idx:end_idx] = -cp.sum(
            gravitational_constant * inverse_distance * particle_masses, axis=1
        )

        print(f'  Processed block {block_counter}/{total_blocks}', flush=True)
        del inverse_distance, position_diff, current_block, distances

    print('', flush=True)
    return gravitational_potential.get() | (units.m ** 2 * units.s ** -2)


def compute_force_gpu(particles, block_size, softening_length):
    """
    Computes the scalar gravitational force magnitude per particle using GPU acceleration.

    Parameters:
    ----------
    particles : ParticleSet
        AMUSE particle set containing positions and masses.
    block_size : int
        Number of particles to process per GPU block/chunk.
    softening_length : Amuse quantity
        Plummer softening length (epsilon).

    Returns:
    -------
    Amuse quantity array
        Gravitational force magnitude for each particle (units: kg * m / s^2).
    """
    gravitational_constant = cp.float32(constants.G.value_in(constants.G.unit))
    softening_squared = cp.float32(softening_length.value_in(units.m) ** 2)

    num_particles = len(particles)
    particle_positions = cp.array([p.position.value_in(units.m) for p in particles], dtype=cp.float32)
    particle_masses = cp.array(particles.mass.value_in(units.kg), dtype=cp.float32)
    acceleration_magnitude = cp.zeros(len(particles), dtype=cp.float32)

    start_time = time.time()
    total_blocks = _calculate_num_iterations(num_particles, block_size)
    block_counter = 0

    for start_idx in range(0, num_particles, block_size):
        block_counter += 1
        end_idx = min(start_idx + block_size, num_particles)
        current_block = particle_positions[start_idx:end_idx]

        # Compute relative position vectors
        position_diff = current_block[:, cp.newaxis, :] - particle_positions[cp.newaxis, :, :]
        distance_squared = cp.sum(position_diff ** 2, axis=2) + softening_squared
        inverse_distance_cubed = distance_squared ** (-1.5)

        # Set self-contribution to zero
        for j in range(start_idx, end_idx):
            inverse_distance_cubed[j - start_idx, j] = 0.0

        # Compute acceleration vector for particles in this block
        acceleration_vector = -gravitational_constant * cp.sum(
            (particle_masses[cp.newaxis, :, cp.newaxis] *
             inverse_distance_cubed[:, :, cp.newaxis]) * position_diff,
            axis=1
        )

        # Compute magnitude of acceleration
        acceleration_magnitude[start_idx:end_idx] = cp.linalg.norm(acceleration_vector, axis=1)

        elapsed_time = time.time() - start_time
        print(
            f'  Block {block_counter}/{total_blocks} done | Time elapsed: {time.strftime("%H:%M:%S", time.gmtime(elapsed_time))}',
            flush=True)

        del position_diff, distance_squared, inverse_distance_cubed, current_block, acceleration_vector

    print('', flush=True)
    return (acceleration_magnitude * particle_masses).get() | (units.kg * units.m * units.s ** -2)


def plot_nearest_neighbor_histogram(distances, num_bins, softening_length, stellar_radius=0 | units.RSun,
                                    particle_type='stars', length_unit=units.AU, save=False, save_path=''):
    """
    Plots histogram of nearest neighbor distances with relevant physical scales.

    Parameters:
    ----------
    distances : Amuse quantity array
        Array of nearest neighbor distances.
    num_bins : int
        Number of bins for the histogram.
    softening_length : Amuse quantity
        Plummer softening length (epsilon) used in the simulation.
    stellar_radius : Amuse quantity, optional
        Typical stellar radius for reference. Default is 0.
    particle_type : str, optional
        Type of particles being analyzed ('stars', 'gas', etc.). Default is 'stars'.
    length_unit : Amuse unit, optional
        Unit for distance axis. Default is units.AU.
    save : bool, optional
        If True, saves the figure instead of displaying. Default is False.
    save_path : str, optional
        Directory path for saving the figure. Default is empty string.

    Returns:
    -------
    None
        Displays or saves the figure.
    """
    # Extract numerical values in the specified unit
    distances_vals = distances.value_in(length_unit)
    min_distance = distances_vals.min()
    max_distance = distances_vals.max()
    mean_distance = distances_vals.mean()
    stellar_radius_vals = stellar_radius.value_in(length_unit)
    softening_vals = softening_length.value_in(length_unit)

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Linear scale subplot
    axes[0].hist(distances_vals, bins=num_bins, density=True, alpha=0.5, label=f'Bins = {num_bins}')
    axes[0].axvline(x=min_distance, color='brown', linestyle='--',
                    label=r'$d_{min}=$' + f'{np.round(min_distance, 1)}')
    axes[0].axvline(x=max_distance, color='blue', linestyle='--',
                    label=r'$d_{max}=$' + f'{np.round(max_distance, 1)}')
    axes[0].axvline(x=mean_distance, color='goldenrod', linestyle='--',
                    label=r'$d_{mean}=$' + f'{np.round(mean_distance, 1)}')
    axes[0].axvline(x=stellar_radius_vals, color='black',
                    label=r'$r_{star}=$' + f'{np.round(stellar_radius_vals, 3)}')
    axes[0].axvline(x=softening_vals, color='green', linestyle='--',
                    label=r'$\epsilon=$' + f'{np.round(softening_vals, 1)}')

    axes[0].set_xlabel(f"Nearest Neighbor Distance [{length_unit}]")
    axes[0].set_ylabel("Probability Density")
    axes[0].set_title(f"{particle_type} NN Distance Histogram")
    axes[0].legend()
    axes[0].grid(True)

    # Logarithmic scale subplot
    axes[1].hist(distances_vals, bins=num_bins, density=True, alpha=0.5)
    axes[1].axvline(x=min_distance, color='brown', linestyle='--')
    axes[1].axvline(x=max_distance, color='blue', linestyle='--')
    axes[1].axvline(x=mean_distance, color='goldenrod', linestyle='--')
    axes[1].axvline(x=stellar_radius_vals, color='black',
                    label=r'$r_{star}=$' + f'{np.round(stellar_radius_vals, 3)}')
    axes[1].axvline(x=softening_vals, color='green', linestyle='--')
    axes[1].set_xlim(left=min(softening_vals, stellar_radius_vals) / 2)

    axes[1].set_xlabel(f"Nearest Neighbor Distance [{length_unit}]")
    axes[1].set_title("Logarithmic Scale")
    axes[1].set_xscale('log')
    axes[1].grid(True)

    plt.tight_layout()

    if save:
        plt.savefig(save_path + f'{particle_type}_hist_distances.png', dpi=300)
        plt.close()
    else:
        plt.show()
        plt.close()


def _compute_softened_gravitational_acceleration(distance, softening_length, mass):
    """
    Computes the softened gravitational acceleration between two masses.

    Parameters:
    ----------
    distance : Amuse quantity
        Distance between the two particles.
    softening_length : Amuse quantity
        Plummer softening length (epsilon).
    mass : Amuse quantity
        Mass of the particle causing the acceleration.

    Returns:
    -------
    Amuse quantity
        Gravitational acceleration with softening (units: m/s^2).
    """
    gravitational_constant = constants.G
    distance_squared = distance ** 2 + softening_length ** 2
    return (gravitational_constant * mass * distance / (distance_squared ** (3 / 2))).in_(units.m * units.s ** -2)


def plot_softened_acceleration(distances, min_distance, mean_distance, stellar_radius, softening_length,
                               particle_mass, save=False, save_path=''):
    """
    Plots the gravitational acceleration as a function of distance, comparing
    softened and unsoftened (Newtonian) profiles.

    Parameters:
    ----------
    distances : Amuse quantity array
        Array of distances at which to evaluate the acceleration.
    min_distance : float
        Minimum nearest neighbor distance (in AU) for reference line.
    mean_distance : float
        Mean nearest neighbor distance (in AU) for reference line.
    stellar_radius : Amuse quantity
        Typical stellar radius for reference.
    softening_length : Amuse quantity
        Plummer softening length (epsilon).
    particle_mass : Amuse quantity
        Mass of the particle used for acceleration calculation.
    save : bool, optional
        If True, saves the figure instead of displaying. Default is False.
    save_path : str, optional
        Directory path for saving the figure. Default is empty string.

    Returns:
    -------
    None
        Displays or saves the figure.
    """
    # Compute accelerations with and without softening
    accelerated_softened = _compute_softened_gravitational_acceleration(
        distances, softening_length, particle_mass
    ).value_in(units.m * units.s ** -2)

    accelerated_unsoftened = _compute_softened_gravitational_acceleration(
        distances, softening_length * 0, particle_mass
    ).value_in(units.m * units.s ** -2)

    # Extract values in AU for plotting
    distance_vals = distances.value_in(units.AU)
    softening_vals = softening_length.value_in(units.AU)
    stellar_radius_vals = stellar_radius.value_in(units.AU)
    softening_over_sqrt2 = softening_vals / np.sqrt(2)

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 3))

    # Linear scale subplot
    axes[0].plot(distance_vals, accelerated_softened, color='blue', label='With softening')
    axes[0].plot(distance_vals, accelerated_unsoftened, color='indigo', label='Newtonian (no softening)')
    axes[0].axvline(x=min_distance, color='brown', linestyle='--',
                    label=r'$d_{min}=$' + f'{np.round(min_distance, 1)}')
    axes[0].axvline(x=mean_distance, color='goldenrod', linestyle='--',
                    label=r'$d_{mean}=$' + f'{np.round(mean_distance, 1)}')
    axes[0].axvline(x=stellar_radius_vals, color='black',
                    label=r'$r_{star}=$' + f'{np.round(stellar_radius_vals, 3)}')
    axes[0].axvline(x=softening_vals, color='green', linestyle='--',
                    label=r'$\epsilon=$' + f'{np.round(softening_vals, 1)}')
    axes[0].axvline(x=softening_over_sqrt2, color='green',
                    label=r'$\frac{\epsilon}{\sqrt{2}}$')
    axes[0].set_ylim(0, accelerated_softened.max() * 1.5)
    axes[0].set_xlim(0, min_distance * 2)

    axes[0].set_xlabel("Distance [AU]")
    axes[0].set_ylabel("Acceleration [m/s²]")
    axes[0].set_title("Particle-Particle Acceleration")
    axes[0].legend()
    axes[0].grid(True)

    # Logarithmic scale subplot
    axes[1].plot(distance_vals, accelerated_softened, color='blue')
    axes[1].plot(distance_vals, accelerated_unsoftened, color='indigo')
    axes[1].axvline(x=min_distance, color='brown', linestyle='--')
    axes[1].axvline(x=mean_distance, color='goldenrod', linestyle='--')
    axes[1].axvline(x=stellar_radius_vals, color='black')
    axes[1].axvline(x=softening_vals, color='green', linestyle='--')
    axes[1].axvline(x=softening_over_sqrt2, color='green')
    axes[1].set_xlim(left=min(softening_vals, stellar_radius_vals) / 2)
    axes[1].set_ylim(0, accelerated_softened.max() * 1.5)
    axes[1].set_xscale('log')
    axes[1].set_xlabel("Log Distance [AU]")
    axes[1].grid(True)

    plt.tight_layout()

    if save:
        plt.savefig(save_path + 'acceleration_softening.png', dpi=300)
        plt.close()
    else:
        plt.show()
        plt.close()