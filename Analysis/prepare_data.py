"""
Script to store Lagrangian radii and mass information for simulations.

This script processes simulation data for a given model and saves:
- Lagrangian radii for different particle types (stars, gas, all)
- Mass evolution information (total mass, escaped mass, BH mass, NSC mass)

Usage:
    python store_info.py --model A
    python store_info.py --model B --skip-lagrangian
    python store_info.py --model C --skip-mass --particle-types stars gas
"""

import directories_dict as dd
import numpy as np
from amuse.units import units
import argparse

from tools.lagrangian_radius import parallel_lagrangian_radii
from Analysis.tools.mass_evolution import parallel_mass_info


def store_lagrangian_radii_info(model_name, save_path='', mass_fractions=np.array([0.1, 0.5, 0.9]),
                                n_neighbors=7, particle_type='stars', n_workers=10,
                                chunk_size=300, use_bound_only=True, max_files=None):
    """
    Compute and store Lagrangian radii for a model's simulations.

    Processes simulations with gas fractions: 0%, 5%, 10%, 20%.

    Parameters:
    ----------
    model_name : str
        Model identifier (A, B, C, etc.)
    save_path : str, optional
        Base directory for saving output files. Default is ''.
    mass_fractions : array_like, optional
        Mass fractions for Lagrangian radii calculation. Default is [0.1, 0.5, 0.9].
    n_neighbors : int, optional
        Number of neighbors for density center calculation. Default is 7.
    particle_type : str, optional
        Type of particles ('stars', 'gas', 'all'). Default is 'stars'.
    n_workers : int, optional
        Number of parallel workers. Default is 10.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 300.
    use_bound_only : bool, optional
        If True, use only bound stars. Default is True.
    max_files : int, optional
        Maximum number of files to process, if None use the total files. Default is None.

    Returns:
    -------
    None
    """
    print(f'Storing Lagrangian radii for particle type: {particle_type}', flush=True)

    stars_prefix = 'stars_'

    # Get model data and initial conditions
    model_dict, initial_conditions = dd.get_model(Model_name=model_name)
    virial_radius = initial_conditions['rscale']
    total_mass = initial_conditions['Mass']

    # Directories for different gas fractions
    directories = {
        '0': model_dict['Ph4']['sim_1'],
        '5': model_dict['Bridge']['sim_5'],
        '10': model_dict['Bridge']['sim_10'],
        '20': model_dict['Bridge']['sim_20']
    }

    # Process each gas fraction
    for gas_fraction, sim_path in directories.items():

        # Skip gas and all processing for pure stellar simulation (0% gas)
        if gas_fraction == '0' and particle_type != 'stars':
            print('Gas fraction is 0, and particle type is not stars, skipping...')
            continue
        
        else:
            # For pure stellar simulation (0% gas), use stars_prefix for both
            print(f'Doing for {particle_type} for gas fraction: {gas_fraction}')
            if gas_fraction == '0':
                gas_prefix = stars_prefix
            else:
                gas_prefix = 'gas_'

            parallel_lagrangian_radii(
                    simulation_path=sim_path,
                    stars_prefix=stars_prefix,
                    gas_prefix=gas_prefix,
                    r_scale=virial_radius,
                    total_mass=total_mass,
                    n_workers=n_workers,
                    k_neighbors=n_neighbors,
                    mass_fractions=mass_fractions,
                    length_unit=units.pc,
                    save_directory=f'{save_path}data/mf_{gas_fraction}/',
                    chunk_size=chunk_size,
                    particle_type=particle_type,
                    use_bound_only=use_bound_only,
                    max_files=max_files
                    )

    print('done...', flush=True)
    print('', flush=True)


def store_mass_info(model_name, save_path='', n_workers=10, chunk_size=300, max_files=None):
    """
    Compute and store mass evolution information for a model's simulations.

    Processes simulations with gas fractions: 0%, 5%, 10%, 20%.

    Parameters:
    ----------
    model_name : str
        Model identifier (A, B, C, etc.)
    save_path : str, optional
        Base directory for saving output files. Default is ''.
    n_workers : int, optional
        Number of parallel workers. Default is 10.
    chunk_size : int, optional
        Chunk size for parallel processing. Default is 300.
    max_files : int, optional
        Maximum number of files to process, if None use the total files. Default is None.

    Returns:
    -------
    None
    """
    print('Storing mass info', flush=True)

    stars_prefix = 'stars_'

    # Get model data and initial conditions
    model_dict, initial_conditions = dd.get_model(Model_name=model_name)
    virial_radius = initial_conditions['rscale']
    total_mass = initial_conditions['Mass']

    # Directories for different gas fractions
    directories = {
        '0': model_dict['Ph4']['sim_1'],
        '5': model_dict['Bridge']['sim_5'],
        '10': model_dict['Bridge']['sim_10'],
        '20': model_dict['Bridge']['sim_20']
    }

    # Process each gas fraction
    for gas_fraction, sim_path in directories.items():

        # For pure stellar simulation (0% gas), use stars_prefix for both
        if gas_fraction == '0':
            gas_prefix = stars_prefix
        else:
            gas_prefix = 'gas_'

        parallel_mass_info(
            simulation_path=sim_path,
            stars_prefix=stars_prefix,
            gas_prefix=gas_prefix,
            r_scale=virial_radius,
            total_mass=total_mass,
            n_workers=n_workers,
            save_directory=f'{save_path}data/mf_{gas_fraction}/',
            chunk_size=chunk_size,
            max_files=max_files
        )

    print('done...', flush=True)
    print('', flush=True)


def main():
    """Main function to parse arguments and execute data storage."""

    parser = argparse.ArgumentParser(
        description='Store Lagrangian radii and mass information for simulations'
    )

    # Required arguments
    parser.add_argument('--model', '-m', required=True, type=str,
                        help='Model name (A, B, C, D, F, H, I, J, K, L, M, N)')

    # Optional arguments
    parser.add_argument('--n-workers', type=int, default=8,
                        help='Number of workers for parallel processing (default: 8)')
    parser.add_argument('--chunk-size', type=int, default=100,
                        help='Chunk size for parallel processing (default: 100)')
    parser.add_argument('--use-ligated', type=int, choices=[0, 1], default=1,
                        help='Use bound stars (1=Yes, 0=No) (default: 1)')
    parser.add_argument('--savepath', type=str, default='',
                        help='Base directory for saving files (default: current directory)')
    parser.add_argument('--max-files', type=int, default=0,
                        help='Maximum number of files to process, if 0 use the total files (default: 0)')

    # Control flags
    parser.add_argument('--skip-lagrangian', action='store_true',
                        help='Skip Lagrangian radii computation')
    parser.add_argument('--skip-mass', action='store_true',
                        help='Skip mass info computation')
    parser.add_argument('--particle-types', type=str, nargs='+',
                        default=['stars', 'gas', 'all'],
                        choices=['stars', 'gas', 'all'],
                        help='Particle types for Lagrangian radii (default: stars gas all)')

    args = parser.parse_args()

    # Convert parameters
    n_workers = args.n_workers
    use_bound_only = bool(args.use_ligated)
    save_path = args.savepath

    # Ensure save_path ends with '/'
    if save_path and not save_path.endswith('/'):
        save_path += '/'

    # Mass fractions for Lagrangian radii
    mass_fractions = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

    # Store Lagrangian radii if not skipped
    if not args.skip_lagrangian:
        for particle_type in args.particle_types:
            store_lagrangian_radii_info(
                model_name=args.model,
                save_path=save_path,
                mass_fractions=mass_fractions,
                n_neighbors=7,
                particle_type=particle_type,
                n_workers=n_workers,
                chunk_size=args.chunk_size,
                use_bound_only=use_bound_only,
                max_files=args.max_files
            )

    # Store mass info if not skipped
    if not args.skip_mass:
        store_mass_info(
            model_name=args.model,
            save_path=save_path,
            n_workers=n_workers,
            chunk_size=args.chunk_size,
            max_files=args.max_files
        )

if __name__ == "__main__":
    main()
