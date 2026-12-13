import directories_dict as dd
import time
from amuse.units import units
import sys
sys.path.append('/home/bcuevas/Analysis/')

from tools.statistic_sim import snap
from tools import plot as pl
import argparse


print('Libraries loaded...', flush = True)

###--------- Plotting function
def make_plots(Model, rscale, mass, modelname, savepath = '', time_plot = None,
               parallel = True, n_workers = 10, chunk_size = 300, y_lims = None):
    
    stars_sample = 'stars_'
    gas_sample = 'gas_'

    # List of labels
    labels_list = ['0%', '5%', '10%', '20%']

    # Directories
    dir_0 = Model['Ph4']['sim_1']
    dir_5 = Model['Bridge']['sim_5']
    dir_10 = Model['Bridge']['sim_10']
    dir_20 = Model['Bridge']['sim_20']
    dir1 = dir_0
    dir2 = dir_5
    dir3 = dir_10
    dir4 = dir_20
    
    #dir1 = Model['Bridge']['sim_1_5']
    #dir2 = Model['Bridge']['sim_2_5']
    #dir3 = Model['Bridge']['sim_3_5']
    #dir4 = Model['Bridge']['sim_4_5']
    #labels_list = ['5% v1', '5% v2', '5% v3', '5% v4']

    # Snaps list
    Snp_list = [snap(dir1, stars_sample, gas_sample, rscale, mass),
                snap(dir2, stars_sample, gas_sample, rscale, mass),
                snap(dir3, stars_sample, gas_sample, rscale, mass),
                snap(dir4, stars_sample, gas_sample, rscale, mass)]

    print('-------------------------------------------', flush = True)
    print(f'Making plots of model {modelname}...', flush = True)
    print('', flush = True)
    print('Directories:', flush = True)
    print(dir1, flush = True)
    print(dir2, flush = True)
    print(dir3, flush = True)
    print(dir4, flush = True)
    print('', flush = True)

    t_check = time.time()
    pl.plot_simulation_dynamics_comparison(simulation_snapshots = Snp_list, simulation_labels = labels_list, save=True,
                                           save_path=savepath, parallel=parallel, n_workers=n_workers, chunk_size=chunk_size,
                                           time_plot=time_plot, ylims=y_lims)
    print('first plot done...', flush = True)
    print('second plot done...', flush = True)
    pl.plot_cluster_evolution_comparison(simulation_snapshots = Snp_list, simulation_labels = labels_list, save=True,
                                         save_path=savepath, time_plot=time_plot, parallel=parallel, n_workers=n_workers,
                                         chunk_size=chunk_size)
    t_check = time.time() - t_check
    print(f'done after {t_check} seconds', flush = True)
    print('-------------------------------------------', flush = True)
    return


ylims_dict = {}
ylims_dict['A'] = [(-0.0025,.6), (-0.0025,.4), (-0.0025,.7), (-0.0025,16000)]
ylims_dict['B'] = [(-0.0025,.6), (-0.0025,.35), (-0.0025,.6), (-0.0025,8000)]
ylims_dict['C'] = [(-0.0025,.6), (-0.0025,.25), (-0.0025,.5), (-0.0025,2500)]
ylims_dict['D'] = [(-0.0025,.6), (-0.0025,.2), (-0.0025,.4), (-0.0025,1000)]
ylims_dict['F'] = [(-0.0025,.6), (-0.0025,.15), (-0.0025,.2), (-0.0025,200)]

ylims_dict['H'] = [(-0.0025,.6), (-0.0025,.4), (-0.0025,.7), (-0.0025,16000)]
ylims_dict['I'] = [(-0.0025,.6), (-0.0025,.4), (-0.0025,.7), (-0.0025,16000)]
ylims_dict['J'] = [(-0.0025,.6), (-0.0025,.4), (-0.0025,.7), (-0.0025,16000)]
ylims_dict['K'] = [(-0.0025,.5), (-0.0025,.1), (-0.0025,.2), (-0.0025,100)]

ylims_dict['L'] = [(-0.0025,.5), (-0.0025,.1), (-0.0025,.2), (-0.0025,100)]
ylims_dict['M'] = [(-0.0025,.5), (-0.0025,.1), (-0.0025,.2), (-0.0025,100)]
ylims_dict['N'] = [(-0.0025,.5), (-0.0025,.1), (-0.0025,.2), (-0.0025,100)]


def main_plots(mod_name, time_plot=None, set_ylims = True, parallel = True, n_workers = 8, chunk_size = 100):

    model_, ICs = dd.get_model(Model_name = mod_name)
    r_sc = ICs['rscale']
    mass_ = ICs['Mass']
    Nstars = ICs['Nstars']
    if set_ylims:
        ylims = ylims_dict[mod_name]
    else:
        ylims = None

    spath = f'/home/bcuevas/Analysis/Plots/Model_{mod_name}/'       # path for saving plots
    print('')

    make_plots(Model = model_, rscale = r_sc, mass = mass_, modelname = mod_name, savepath = spath,
               time_plot = time_plot, parallel = parallel, n_workers = n_workers, chunk_size = chunk_size,
               y_lims = ylims)
    print('', flush = True)


def main():
    # Configuración simple de argumentos
    parser = argparse.ArgumentParser(description='Generar gráficos para un modelo')
    
    # Solo los argumentos esenciales
    parser.add_argument('--model', '-m', required=True, type=str,
                       help='Nombre del modelo (A, B, C, etc.)')
    
    parser.add_argument('--time-plot', type=float,
                       help='Tiempo maximo para eje x')
    
    parser.add_argument('--use-ylims', type=int, choices=[0, 1], default=1,
                       help='Usar límites Y predefinidos (1=Sí, 0=No)')
    
    parser.add_argument('--n-workers', type=int, default=8,
                       help='Número de workers para paralelismo')
    
    parser.add_argument('--chunk-size', type=int, default=100,
                       help='Tamaño de chunk para procesamiento')
    
    # Parsear argumentos
    args = parser.parse_args()
    
    # Convertir use_ylims de int a bool
    set_ylims = bool(args.use_ylims)
    n_wkrs = args.n_workers
    if n_wkrs > 1:
        parallel = True
    else:
        parallel = False

    if args.time_plot < 0:
        time_plot = None
    else:
        time_plot = args.time_plot | units.yr
    
    # Llamar a tu función main_plots
    main_plots(
        mod_name=args.model,
        time_plot=time_plot,
        set_ylims=set_ylims,
        parallel = parallel,
        n_workers=args.n_workers,
        chunk_size=args.chunk_size
    )


if __name__ == "__main__":
    main()


# Model properties
#mod_name = 'B'
#model_, ICs = dd.get_model(Model_name = mod_name)
#r_sc = ICs['rscale']
#mass_ = ICs['Mass']
#Nstars = ICs['Nstars']

#spath = f'/home/bcuevas/Analysis/Plots/Model_{mod_name}/'       # path for saving plots
#print('')

#make_plots(Model = dd.Model_A, rscale = rscale_A, mass = mass_A, modelname = 'A', savepath = '/home/bcuevas/Analysis/Plots/Model_A/',
#           x_lim = (-0.05, 5.2), set_xlim = True, parallel = True, n_workers = 15, chunk_size = 300, set_ylims = True,
#           y_lims = [(-0.0025,.6), (-0.0025,.4), (-0.0025,.7), (-0.0025,16000)])
#print('', flush = True)
#
#make_plots(Model = dd.model_, rscale = r_sc, mass = mass_, modelname = mod_name, savepath = spath,
#           x_lim = (-0.05, 1.01), parallel = True, n_workers = 14, chunk_size = 300,
#           y_lims = [(-0.0025,.6), (-0.0025,.35), (-0.0025,.6), (-0.0025,8000)])
#print('', flush = True)
#
#make_plots(Model = dd.Model_C, rscale = rscale_C, mass = mass_C, modelname = 'C', savepath = '/home/bcuevas/Analysis/Plots/Model_C/',
#           x_lim = (-0.05, 5.2), set_xlim = True, parallel = True, n_workers = 14, chunk_size = 200, set_ylims = True,
#           y_lims = [(-0.0025,.6), (-0.0025,.25), (-0.0025,.5), (-0.0025,2500)])
#print('', flush = True)
#
#make_plots(Model = dd.Model_D, rscale = rscale_D, mass = mass_D, modelname = 'D', savepath = '/home/bcuevas/Analysis/Plots/Model_D/',
#           x_lim = (-0.05, 5.2), set_xlim = True, parallel = True, n_workers = 12, chunk_size = 300, set_ylims = True,
#           y_lims = [(-0.0025,.6), (-0.0025,.2), (-0.0025,.4), (-0.0025,1000)])
#print('', flush = True)
#
#make_plots(Model = dd.Model_F, rscale = rscale_F, mass = mass_F, modelname = 'F', savepath = '/home/bcuevas/Analysis/Plots/Model_F/',
#           x_lim = (-0.05, 5.2), set_xlim = True, parallel = True, n_workers = 12, chunk_size = 300, set_ylims = True,
#           y_lims = [(-0.0025,.6), (-0.0025,.15), (-0.0025,.2), (-0.0025,200)])
#print('', flush = True)
#
#make_plots(Model = dd.Model_H, rscale = rscale_H, mass = mass_H, modelname = 'H', savepath = '/home/bcuevas/Analysis/Plots/Model_H/',
#           x_lim = (-0.05, 5.2), set_xlim = True, parallel = True, n_workers = 14, chunk_size = 200, set_ylims = False,
#           y_lims = [(-0.0025,.6), (-0.0025,.2), (-0.0025,.4), (-0.0025,2000)])
#print('', flush = True)
#make_plots(Model = dd.Model_I, rscale = dd.rscale_I, mass = dd.mass_I, modelname = 'I', savepath = '/home/bcuevas/Analysis/Plots/Model_I/',
#           x_lim = (-0.05, 5.2), set_xlim = True, parallel = True, n_workers = 10, chunk_size = 200, set_ylims = False,
#           y_lims = [(-0.0025,.6), (-0.0025,.2), (-0.0025,.4), (-0.0025,2000)])
#print('', flush = True)
#make_plots(Model = dd.Model_K, rscale = dd.rscale_K, mass = dd.mass_K, modelname = 'K', savepath = '/home/bcuevas/Analysis/Plots/Model_K/',
#    º       x_lim = (-0.05, 5.2), set_xlim = True, parallel = True, n_workers = 10, chunk_size = 200, set_ylims = False,
#           y_lims = [(-0.0025,.6), (-0.0025,.2), (-0.0025,.4), (-0.0025,2000)])
#print('', flush = True)
