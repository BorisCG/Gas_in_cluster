import directories_dict as dd
import time
from amuse.units import units
import matplotlib.cm as cm
import sys
import numpy as np
import argparse

sys.path.append('/home/bcuevas/Analysis/')

from tools.lagrangian_radius import snap_lagrad
from tools.velocity_dispersion import plot_cumulative_sigma, plot_kinetic_energy_at_lagrad
from tools.velocity_dispersion import plot_sigma_at_lagrad, plot_momentum_at_lagrad
from tools.velocity_dispersion import plot_cumulative_ekin_stars, plot_cumulative_momentum_stars, plot_mom_flux_at_lagrangian_radii

###--------- Initialization of parameters
print('Librerias de python cargadas', flush = True)


def main_run(model, use_ligated = True, mf_envelope_flag = True, particles_per_envelope = 10, dense_flag = False, 
             do_sigma = True, do_sigmaprof = True, do_momentum_prof = True, do_ekin_prof = True, 
             do_cum_ekin = True, do_cum_mom = True, do_mom_flux = True,
             index_spacing = 10, Parallel = True, chunk_size = 200, n_workers = 14, mf_envelope = 0.1):
    # Dictionaries
    if use_ligated:
        mf_arr = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    else:
        mf_arr = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ppe = particles_per_envelope

    dict_1 = {'mf_arr' : mf_arr,
            'vel_unit' : units.km/units.s,
            'use_ligated' : use_ligated}

    dict_2 = {'mf_arr' : mf_arr,
            'vel_unit' : units.km/units.s,
            'use_ligated' : use_ligated,
            'mf_envelope_flag' : mf_envelope_flag,
            'particles_per_envelope' : ppe,
            'envelope_mass_perc' : mf_envelope}

    dict_3 = {'mf_arr' : mf_arr,
            'vel_unit' : units.km/units.s,
            'mass_unit' : units.MSun,
            'use_ligated' : use_ligated,
            'mf_envelope_flag' : mf_envelope_flag,
            'particles_per_envelope' : ppe,
            'dense_flag' : dense_flag,
            'envelope_mass_perc' : mf_envelope}

    dict_4 = {'mf_arr' : mf_arr,
            'vel_unit' : units.km/units.s,
            'mass_unit' : units.MSun,
            'use_ligated' : use_ligated,
            'mf_envelope_flag' : mf_envelope_flag,
            'particles_per_envelope' : ppe,
            'dense_flag' : dense_flag,
            'envelope_mass_perc' : mf_envelope}

    dict_5 = {'mf_arr' : mf_arr,
            'vel_unit' : units.km/units.s,
            'mass_unit' : units.MSun,
            'use_ligated' : use_ligated,
            'dense_flag' : dense_flag,}

    dict_6 = {'mf_arr' : mf_arr,
              'vel_unit' : units.km/units.s,
              'mass_unit' : units.MSun,
              'use_ligated' : use_ligated,
              'mf_envelope_flag' : mf_envelope_flag,
              'particles_per_envelope' : ppe,
              'dense_flag' : dense_flag,
              'envelope_mass_perc' : mf_envelope}



    # Plot properties
    sim_labels = np.array(['0%', '5%', '10%', '20%'])
    cmap = cm.coolwarm

    # Model properties
    model_ = model_ = dd.__dict__[f"Model_{model}"]
    r_sc, mass_, Nstars = dd.IC[model]['rscale'], dd.IC[model]['Mass'], dd.IC[model]['Nstars']
    mod_name = model
    if use_ligated:
        spath = f'/home/bcuevas/Analysis/Plots/Ligated/Model_{model}/'
    else:
        spath = f'/home/bcuevas/Analysis/Plots/No_ligated/Model_{model}/'


    sim_snapshots = [snap_lagrad(model_['Ph4']['sim_1'], stars_sample = 'stars_', gas_sample = 'stars_', r_scale = r_sc, total_mass = mass_),
                     snap_lagrad(model_['Bridge']['sim_1_5'], stars_sample = 'stars_', gas_sample = 'gas_', r_scale = r_sc, total_mass = mass_),
                     snap_lagrad(model_['Bridge']['sim_1_10'], stars_sample = 'stars_', gas_sample = 'gas_', r_scale = r_sc, total_mass = mass_),
                     snap_lagrad(model_['Bridge']['sim_1_20'], stars_sample = 'stars_', gas_sample = 'gas_', r_scale = r_sc, total_mass = mass_)]

    # Plots
    if do_sigma:
        plot_cumulative_sigma(simulation_snapshots = sim_snapshots, simulation_labels = sim_labels,
                              kwargs = dict_1, index_spacing=index_spacing,
                              parallel_flag = Parallel, n_cores=n_workers, chunk_size=chunk_size, save=True,
                              save_path=spath, set_xlim = False, set_ylim = False, xlim = (0,0), ylim = (0,0), cmap = cmap)

    if do_sigmaprof:
        plot_sigma_at_lagrad(simulation_snapshots = sim_snapshots, simulation_labels = sim_labels,
                             kwargs = dict_2, index_spacing=index_spacing,
                             parallel_flag = Parallel, n_cores=n_workers, chunk_size=chunk_size, save=True,
                             save_path=spath, set_xlim = False, set_ylim = False, xlim = (0,0), ylim = (0,0), cmap = cmap)

    if do_momentum_prof:
        plot_momentum_at_lagrad(simulation_snapshots = sim_snapshots, simulation_labels = sim_labels,
                                kwargs = dict_3, index_spacing=index_spacing,
                                parallel_flag = Parallel, n_cores=n_workers, chunk_size=chunk_size, save=True,
                                save_path=spath, set_xlim = False, set_ylim = False, xlim = (0,0), ylim = (0,0), cmap = cmap)

    if do_ekin_prof:
        plot_kinetic_energy_at_lagrad(simulation_snapshots = sim_snapshots, simulation_labels = sim_labels,
                                      kwargs = dict_4, index_spacing=index_spacing,
                                      parallel_flag = Parallel, n_cores=n_workers, chunk_size=chunk_size, save=True,
                                      save_path=spath, set_xlim = False, set_ylim = False, xlim = (0,0), ylim = (0,0), cmap = cmap)

    if do_cum_ekin:
        plot_cumulative_ekin_stars(simulation_snapshots = sim_snapshots, simulation_labels = sim_labels,
                                      kwargs = dict_5, index_spacing=index_spacing,
                                      parallel_flag = Parallel, n_cores=n_workers, chunk_size=chunk_size, save=True,
                                      save_path=spath, set_xlim = False, set_ylim = False, xlim = (0,0), ylim = (0,0), cmap = cmap)
    
    if do_cum_mom:
        plot_cumulative_momentum_stars(simulation_snapshots = sim_snapshots, simulation_labels = sim_labels,
                                       kwargs = dict_5, index_spacing=index_spacing,
                                       parallel_flag = Parallel, n_cores=n_workers, chunk_size=chunk_size, save=True,
                                       save_path=spath, set_xlim = False, set_ylim = False, xlim = (0,0), ylim = (0,0), cmap = cmap)

    if do_mom_flux:
        plot_mom_flux_at_lagrangian_radii(simulation_snapshots = sim_snapshots, simulation_labels = sim_labels,
                                          kwargs = dict_6, index_spacing=index_spacing,
                                          parallel_flag = Parallel, n_cores=n_workers, chunk_size=chunk_size, save=True,
                                          save_path=spath, set_xlim = False, set_ylim = False, xlim = (0,0), ylim = (0,0), cmap = cmap)

    return

# Function to pass arguments in command line
def parse_arguments():
    """
    Parse command line arguments for main_run function
    """
    parser = argparse.ArgumentParser(description='Run analysis with specified parameters')

    parser.add_argument('--model', type=str, required=True,
                       help='Model letter (A, B, C, D, etc.)')
    parser.add_argument('--use_ligated', type=int, default=1,
                       help='Use ligated data (0=False, 1=True)')
    parser.add_argument('--mf_envelope_flag', type=int, default=1,
                       help='MF envelope flag (0=False, 1=True)')
    parser.add_argument('--particles_per_envelope', type=int, default=10,
                       help='Particles per envelope')
    parser.add_argument('--dense_flag', type=int, default=0,
                       help='Dense flag (0=False, 1=True)')
    parser.add_argument('--do_sigma', type=int, default=1,
                       help='Calculate sigma (0=False, 1=True)')
    parser.add_argument('--do_sigmaprof', type=int, default=1,
                       help='Calculate sigma profile (0=False, 1=True)')
    parser.add_argument('--do_momentum_prof', type=int, default=1,
                       help='Calculate mean velocity profile (0=False, 1=True)')
    parser.add_argument('--do_ekin_prof', type=int, default=1,
                       help='Calculate mean kinetic energy (0=False, 1=True)')
    parser.add_argument('--do_cum_ekin', type=int, default=1,
                       help='Calculate cumulative kinetic energy (0=False, 1=True)')
    parser.add_argument('--do_cum_mom', type=int, default=1,
                       help='Calculate cumulative momentum (0=False, 1=True)')
    parser.add_argument('--do_mom_flux', type=int, default=1,
                       help='Calculate momentum flux at lagradii (0=False, 1=True)')
    parser.add_argument('--index_spacing', type=int, default=10,
                       help='Index spacing')
    parser.add_argument('--Parallel', type=int, default=1,
                       help='Parallel processing (0=False, 1=True)')
    parser.add_argument('--chunk_size', type=int, default=200,
                       help='Chunk size')
    parser.add_argument('--n_workers', type=int, default=14,
                       help='Number of workers')
    parser.add_argument('--mf_envelope', type=float, default=0.1,
                       help='Mass fraction in envelope')

    return parser.parse_args()


def main():
    # Parse command line arguments
    args = parse_arguments()

    # Convert boolean flags from integers to booleans
    use_ligated = bool(args.use_ligated)
    mf_envelope_flag = bool(args.mf_envelope_flag)
    dense_flag = bool(args.dense_flag)
    do_sigma = bool(args.do_sigma)
    do_sigmaprof = bool(args.do_sigmaprof)
    do_momentum_prof = bool(args.do_momentum_prof)
    do_ekin_prof = bool(args.do_ekin_prof)
    do_cum_ekin = bool(args.do_cum_ekin)
    do_cum_mom = bool(args.do_cum_mom)
    do_mom_flux = bool(args.do_mom_flux)
    Parallel = bool(args.Parallel)
    mf_envelope = float(args.mf_envelope)
    
    print('--- Configurations of plots ---', flush = True)
    print('', flush = True)
    print(f'using ligated particles? {use_ligated}', flush = True)
    if mf_envelope_flag:
        print(f'using centrated {mf_envelope*100}% of mass per envelope', flush = True)
    else:
        print(f'using {args.particles_per_envelope} particles per envelope (centrated)', flush = True)
    print(f'using energy density? {dense_flag}', flush = True)

    if Parallel:
        print(f'Data extraction with parallel version. N_cores: {args.n_workers} | N_chunks {args.chunk_size}', flush = True)

    else:
        print('Data extraction with lineal version', flush = True)

    # Run the main function with parsed arguments
    main_run(
        model=args.model,
        use_ligated=use_ligated,
        mf_envelope_flag=mf_envelope_flag,
        particles_per_envelope=args.particles_per_envelope,
        dense_flag=dense_flag,
        do_sigma=do_sigma,
        do_sigmaprof=do_sigmaprof,
        do_momentum_prof=do_momentum_prof,
        do_ekin_prof=do_ekin_prof,
        do_cum_ekin = do_cum_ekin,
        do_cum_mom = do_cum_mom,
        do_mom_flux = do_mom_flux,
        index_spacing=args.index_spacing,
        Parallel=Parallel,
        chunk_size=args.chunk_size,
        n_workers=args.n_workers,
        mf_envelope = mf_envelope

    )

if __name__ == "__main__":
    main()
