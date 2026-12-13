import directories_dict as dd
import time
from amuse.units import units
import matplotlib.cm as cm
import sys
import numpy as np
import argparse

sys.path.append('/home/bcuevas/Analysis/')

from tools.lagrangian_radius import plot_lagrad_comparison, snap_lagrad

###--------- Initialization
print('Librerias de python cargadas', flush = True)


###--------- Plotting function
def make_plots(Model, rscale, mass, modelname, savepath = '', mf_array = np.array([0.1, 0.5, 0.9]), nneighbours = 7,
               time_plot = None, y_lim = (-0.0025,.58), particle_type = 'stars',
               parallel = True, n_workers = 10, chunk_size = 300, use_ligated=True, use_center = 'None', index_spacing = 10):

    print(f'particle type: {particle_type}', flush = True)
    stars_sample = 'stars_'
    gas_sample = 'gas_'

    # List of labels
    if particle_type == 'stars':
        labels_list = ['0%', '5%', '10%', '20%']
    else:
        labels_list = ['5%', '10%', '20%']

    # Directories
    dir_0 = Model['Ph4']['sim_1']
    dir_5 = Model['Bridge']['sim_5']#'/home/bcuevas/Simulations/Fi/Model_B/test_1/'
    dir_10 = Model['Bridge']['sim_10']#'/home/bcuevas/Simulations/Fi/Model_B/test_2/'
    dir_20 = Model['Bridge']['sim_20']#'/home/bcuevas/Simulations/Fi/Model_B/test_3/'

    # Snaps list
    if particle_type == 'stars':
        Snp_list = [snap_lagrad(dir_0, stars_sample, stars_sample, rscale, mass),
                    snap_lagrad(dir_5, stars_sample, gas_sample, rscale, mass),
                    snap_lagrad(dir_10, stars_sample, gas_sample, rscale, mass),
                    snap_lagrad(dir_20, stars_sample, gas_sample, rscale, mass)]
    else:
        Snp_list = [snap_lagrad(dir_5, stars_sample, gas_sample, rscale, mass),
                    snap_lagrad(dir_10, stars_sample, gas_sample, rscale, mass),
                    snap_lagrad(dir_20, stars_sample, gas_sample, rscale, mass)]

    print('-------------------------------------------', flush = True)
    print(f'Making plots of model {modelname}...', flush = True)
    print('', flush = True)
    print('Directories:', flush = True)
    print(dir_0, flush = True)
    print(dir_5, flush = True)
    print(dir_10, flush = True)
    print(dir_20, flush = True)
    print('', flush = True)

    t_check = time.time()
    plot_lagrad_comparison(simulation_snapshots = Snp_list,
                           simulation_labels = labels_list,
                           particle_type =particle_type,
                           mf_arr = mf_array,
                           save=True,
                           save_path=savepath,
                           parallel=parallel,
                           n_workers=n_workers,
                           chunk_size=chunk_size,
                           nneighbours = nneighbours,
                           use_ligated=use_ligated,
                           unit_ = units.pc,
                           use_center = use_center,
                           time_plot = time_plot,
                           ylim=y_lim,
                           cmap = cm.coolwarm,
                           index_spacing = index_spacing)
    if particle_type == 'all':
        particle_type = 'stars + gas'
    print(f'{particle_type} particles done at {time.time() - t_check} seconds...', flush = True)
    print('-------------------------------------------', flush = True)
    return

#----------------------------------------------------------------
def main_plots(mod_name, ylim, parallel = True, n_workers = 8, chunk_size = 100, use_ligated = True,
               use_center = True, index_spacing = 1, particle_type = 'stars', time_plot = None):

    mf_array = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    model_, ICs = dd.get_model(Model_name = mod_name)
    r_sc = ICs['rscale']
    mass_ = ICs['Mass']
    Nstars = ICs['Nstars']

    if use_ligated:
        spath = f'/home/bcuevas/Analysis/Plots/Ligated/Model_{mod_name}/'
    else:
        spath = f'/home/bcuevas/Analysis/Plots/No_ligated/Model_{mod_name}/'
    print('')

    make_plots(Model = model_, rscale = r_sc, mass = mass_, modelname = mod_name, savepath = spath,
               mf_array = mf_array, nneighbours = 7, time_plot = time_plot, y_lim = ylim, particle_type = particle_type,
               parallel = parallel, n_workers = n_workers, chunk_size = chunk_size, use_ligated=use_ligated, 
               use_center = use_center, index_spacing = index_spacing)
    print('', flush = True)

def main():
    # Configuración simple de argumentos
    parser = argparse.ArgumentParser(description='Generar gráficos para un modelo')

    # Solo los argumentos esenciales
    parser.add_argument('--model', '-m', required=True, type=str,
                       help='Nombre del modelo (A, B, C, etc.)')

    parser.add_argument('--time-plot', type=float,
                       help='Tiempo maximo para eje x')

    parser.add_argument('--y-inf', type=float,
                       help='Límite inferior del eje Y')

    parser.add_argument('--y-sup', type=float,
                       help='Límite superior del eje Y')

    parser.add_argument('--n-workers', type=int, default=8,
                       help='Número de workers para paralelismo')

    parser.add_argument('--chunk-size', type=int, default=100,
                       help='Tamaño de chunk para procesamiento')

    parser.add_argument('--use-ligated', type=int, choices=[0, 1], default=1,
                       help='Usar estrellas ligadas (1=Sí, 0=No)')

    parser.add_argument('--use-center', type=int, choices=[0, 1, 2, 3], default=1,
                       help='Usar centro de estrellas (0=stars, 1=gas, 2=all, 3=None)')

    parser.add_argument('--dostars', type=int, choices=[0, 1], default=1,
                       help='Plot de estrellas (1=Sí, 0=No)')

    parser.add_argument('--dogas', type=int, choices=[0, 1], default=1,
                       help='Plot de gas (1=Sí, 0=No)')

    parser.add_argument('--doall', type=int, choices=[0, 1], default=1,
                       help='Plot de estrellas mas gas (1=Sí, 0=No)')

    parser.add_argument('--index-spacing', type=int, default=1,
                       help='Espaciado de snapshots')



    # Parsear argumentos
    args = parser.parse_args()

    # Convertir parametros a bool
    
    n_wkrs = args.n_workers
    if n_wkrs > 1:
        parallel = True
    else:
        parallel = False

    use_ligated = bool(args.use_ligated)

    if args.use_center == 0:
        use_center = 'stars'
    elif args.use_center == 1:
        use_center = 'gas'
    elif args.use_center == 2:
        use_center = 'all'
    elif args.use_center == 3:
        use_center = 'None'

    if args.time_plot < 0:
        time_plot = None
    else:
        time_plot = args.time_plot | units.yr

    if args.y_inf > args.y_sup:
        ylim = None
    else:
        ylim = (args.y_inf,args.y_sup)

    # Llamar a tu función main_plots
    if bool(args.dostars):
        main_plots(mod_name=args.model, 
                   time_plot = time_plot, 
                   ylim = ylim, 
                   parallel = parallel, 
                   n_workers = n_wkrs, 
                   chunk_size = args.chunk_size, 
                   use_ligated = use_ligated,
                   use_center = use_center, 
                   index_spacing = args.index_spacing, 
                   particle_type = 'stars')

    if bool(args.dogas):
        main_plots(mod_name=args.model,
                   time_plot = time_plot,
                   ylim = ylim,
                   parallel = parallel,
                   n_workers = n_wkrs,
                   chunk_size = args.chunk_size,
                   use_ligated = use_ligated,
                   use_center = use_center,
                   index_spacing = args.index_spacing,
                   particle_type = 'gas')

    if bool(args.doall):
        main_plots(mod_name=args.model,
                   time_plot = time_plot,
                   ylim = ylim,
                   parallel = parallel,
                   n_workers = n_wkrs,
                   chunk_size = args.chunk_size,
                   use_ligated = use_ligated,
                   use_center = use_center,
                   index_spacing = args.index_spacing,
                   particle_type = 'all')

if __name__ == "__main__":
    main()

## Model properties
#mod_name = 'B'
#model_, ICs = dd.get_model(Model_name = mod_name)
#r_sc = ICs['rscale']
#mass_ = ICs['Mass']
#print('')
#
## Plot properties
#index_spacing = 1
#chunk_size = 200
#n_workers = 14
#mf_array = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
#use_center = 'None'
#parallel = True
#use_ligated = True
#if use_ligated:
#    spath = f'/home/bcuevas/Analysis/Plots/Ligated/Model_{mod_name}/'
#else:
#    spath = f'/home/bcuevas/Analysis/Plots/No_ligated/Model_{mod_name}/'


#make_plots(Model = model_, rscale = r_sc, mass = mass_, modelname = mod_name, savepath = spath,
#           mf_array = mf_array, nneighbours = 7, x_lim = (-0.025, 5.025), set_xlim = True, y_lim = (1e-5, 8e1), particle_type = 'stars',
#           set_ylim = True, parallel = parallel, n_workers = n_workers, chunk_size = chunk_size, use_ligated=use_ligated, use_center = use_center, index_spacing = index_spacing)

#make_plots(Model = model_, rscale = r_sc, mass = mass_, modelname = mod_name, savepath = spath,
#           mf_array = mf_array, nneighbours = 7, y_lim = (1e-5, 8e1), particle_type = 'gas',
#           parallel = parallel, n_workers = n_workers, chunk_size = chunk_size, use_ligated=use_ligated, use_center = use_center, index_spacing = index_spacing)

#make_plots(Model = model_, rscale = r_sc, mass = mass_, modelname = mod_name, savepath = spath,
#           mf_array = mf_array, nneighbours = 7, x_lim = (-0.025, 5.025), set_xlim = True, y_lim = (1e-5, 8e1), particle_type = 'all',
#           set_ylim = True, parallel = parallel, n_workers = n_workers, chunk_size = chunk_size, use_ligated=use_ligated, use_center = use_center, index_spacing = index_spacing)

