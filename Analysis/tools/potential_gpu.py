"""CuPy GPU checks for nearest-neighbour distances, potential and force.

This module is a small validation/benchmark utility for CuPy rather than part
of the simulation coupling. It computes pairwise quantities directly on the
GPU in blocks and converts the results back to AMUSE quantities. NumPy and
CuPy arrays use ``float64`` so that SI distances in metres do not underflow.

Inputs
------
An AMUSE ``ParticleSet`` with ``position`` (and ``mass`` for potential and
force), a positive GPU block size, and a softening length for the potential
and force functions.

Outputs
-------
- nearest-neighbour distance per particle, with the requested length unit;
- specific gravitational potential per particle in ``m**2/s**2``;
- scalar gravitational force magnitude per particle in ``kg*m/s**2``.

Dependencies
------------
CuPy with a working GPU, AMUSE units and constants, and ``time``.

Note: these functions print progress information to stdout.
"""

# AMUSE libraries
from amuse.units import units, constants

# Numerical libraries
import cupy as cp
import time


def _calculate_num_iterations(total_elements, block_size):
    """Return the number of blocks needed to cover all elements.

    Parameters
    ----------
    total_elements : int
        Total number of elements to process.
    block_size : int
        Number of elements per block.

    Returns
    -------
    int
        Ceiling of ``total_elements / block_size``.
    """
    if total_elements % block_size == 0:
        return int(total_elements / block_size)
    else:
        return int(total_elements / block_size) + 1


def compute_nearest_neighbor_distances_gpu(particles, block_size, length_unit):
    """Compute nearest-neighbour distances on the GPU in blocks.

    Parameters
    ----------
    particles : amuse.datamodel.particles.ParticleSet
        AMUSE particle set containing ``position``.
    block_size : int
        Number of particles processed per GPU block.
    length_unit : amuse.units.unit
        Unit used to convert positions and return the distances, for example
        ``units.pc``.

    Returns
    -------
    amuse.units.quantity.Quantity
        Nearest-neighbour distance for each particle, excluding self, with
        units ``length_unit``.

    Notes
    -----
    Distances and positions are computed with CuPy ``float64`` arrays. Self
    distances are set to infinity before taking the minimum in each row.
    """
    # Convert to CuPy arrays
    num_particles = len(particles)
    particle_positions = cp.array([p.position.value_in(length_unit) for p in particles], dtype=cp.float64)
    nearest_distances = cp.zeros(len(particles), dtype=cp.float64)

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
    """Compute the specific gravitational potential per particle on the GPU.

    Parameters
    ----------
    particles : amuse.datamodel.particles.ParticleSet
        AMUSE particle set containing ``position`` and ``mass``.
    block_size : int
        Number of particles processed per GPU block.
    softening_length : amuse.units.quantity.Quantity
        Plummer softening length (``epsilon``); it is converted to metres.

    Returns
    -------
    amuse.units.quantity.Quantity
        Specific gravitational potential for each particle in
        ``m**2/s**2``. The self-contribution is excluded and the sign follows
        the usual negative potential convention.

    Notes
    -----
    Positions, masses and the gravitational constant are converted to CuPy
    ``float64`` arrays. For each block, the softened inverse distance is
    ``1 / sqrt(r**2 + epsilon**2)`` with the diagonal set to zero.
    """
    gravitational_constant = cp.float64(constants.G.value_in(constants.G.unit))
    softening_squared = cp.float64(softening_length.value_in(units.m) ** 2)

    num_particles = len(particles)
    particle_positions = cp.array([p.position.value_in(units.m) for p in particles], dtype=cp.float64)
    particle_masses = cp.array(particles.mass.value_in(units.kg), dtype=cp.float64)
    gravitational_potential = cp.zeros(len(particles), dtype=cp.float64)

    total_blocks = _calculate_num_iterations(num_particles, block_size)
    block_counter = 0

    for start_idx in range(0, num_particles, block_size):
        block_counter += 1
        end_idx = min(start_idx + block_size, num_particles)
        current_block = particle_positions[start_idx:end_idx]

        # Compute distances between current block and all particles
        position_diff = current_block[:, cp.newaxis, :] - particle_positions[cp.newaxis, :, :]
        distances = cp.sqrt(cp.sum(position_diff ** 2, axis=2))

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
    """Compute the scalar gravitational force magnitude per particle.

    Parameters
    ----------
    particles : amuse.datamodel.particles.ParticleSet
        AMUSE particle set containing ``position`` and ``mass``.
    block_size : int
        Number of particles processed per GPU block.
    softening_length : amuse.units.quantity.Quantity
        Plummer softening length (``epsilon``); it is converted to metres.

    Returns
    -------
    amuse.units.quantity.Quantity
        Magnitude of the gravitational force on each particle in
        ``kg*m/s**2`` (newtons). The self-contribution is excluded.

    Notes
    -----
    The acceleration vector of each particle is computed from the softened
    inverse-cube distance and then multiplied by that particle's mass to
    obtain a force magnitude. CuPy arrays use ``float64`` to avoid float32
    underflow for SI-scale separations in metres.
    """
    gravitational_constant = cp.float64(constants.G.value_in(constants.G.unit))
    softening_squared = cp.float64(softening_length.value_in(units.m) ** 2)

    num_particles = len(particles)
    particle_positions = cp.array([p.position.value_in(units.m) for p in particles], dtype=cp.float64)
    particle_masses = cp.array(particles.mass.value_in(units.kg), dtype=cp.float64)
    acceleration_magnitude = cp.zeros(len(particles), dtype=cp.float64)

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