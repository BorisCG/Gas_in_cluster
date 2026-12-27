import directories_dict as dd
import numpy as np
from amuse.units import units
import argparse
from snapshot.snapshot_reader import SnapshotReader

from tools.lagrangian_radius import parallel_lagrangian_radii

import os


def save_lagrangian_radii(model_name, n_workers):


    stars_prefix = 'stars_'

    # Get model data and initial conditions
    model_dict, initial_conditions = dd.get_model(Model_name=model_name)
    virial_radius = initial_conditions['rscale']
    total_mass = initial_conditions['Mass']

    # Directory for simulation
    path = model_dict['Ph4']['sim_1']

    # Snapshot class
    snapshot = SnapshotReader(path=path,
                              stars_prefix='stars_', 
                              gas_prefix='stars_', 
                              r_scale=virial_radius, 
                              total_mass=total_mass)

    max_index = int(len(snapshot.stars_filenames)/10)
    snap_ind = np.arange(max_index)


    parallel_lagrangian_radii(simulation_path=path, 
                              stars_prefix='stars_', 
                              gas_prefix='stars_', 
                              r_scale=virial_radius, 
                              total_mass=total_mass,
                              snapshot_indices=snap_ind, 
                              n_workers=n_workers, 
                              k_neighbors=7,
                              mass_fractions=np.array([0.1, 0.3, 0.5, 0.9]),
                              length_unit=units.pc, 
                              save_directory=f'/home/bcuevas/Analysis/output/Model_{model_name}/',
                              chunk_size=None, particle_type='stars', use_bound_only=False)

    name_old = f'/home/bcuevas/Analysis/output/Model_{model_name}/LagrangianRadii_stars.hdf5'
    name_new = f'/home/bcuevas/Analysis/output/Model_{model_name}/Lrad_10.hdf5'
    os.rename(name_old, name_new)
    
    return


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

    args = parser.parse_args()

    save_lagrangian_radii(model_name=args.model, n_workers=args.n_workers)
    return

if __name__ == "__main__":
    main()
