import directories_dict as dd
import time
from amuse.units import units
import matplotlib.cm as cm
import sys
import numpy as np

sys.path.append('/home/bcuevas/Analysis/')

from tools.lagrangian_radius import  snap_lagrad
from tools.plot import plot_tstep

###--------- Initialization
print('Librerias de python cargadas', flush = True)

# Model properties
mod_name = 'A'
model_, ICs = dd.get_model(Model_name = mod_name)
r_sc = ICs['rscale']
mass_ = ICs['Mass']
print('')

spath = f'/home/bcuevas/Analysis/Plots/Model_{mod_name}/'       # path for saving plots
path = f'/home/bcuevas/Simulations/Bridge/Model_{mod_name}/'    # base path for model simulations

snap_5 = snap_lagrad(f'{path}sim_2_5/', 'stars_', 'gas_', r_sc, mass_)
snap_10 = snap_lagrad(f'{path}sim_2_10/', 'stars_', 'gas_', r_sc, mass_)
snap_20 = snap_lagrad(f'{path}sim_2_20/', 'stars_', 'gas_', r_sc, mass_)
#snap_10_v1 = snap_lagrad(f'{path}test_10/', 'stars_', 'gas_', r_sc, mass_)
#snap_10_v2 = snap_lagrad(f'{path}test_50/', 'stars_', 'gas_', r_sc, mass_)
#snap_10_f = snap_lagrad(f'{path}test_f_01/', 'stars_', 'gas_', r_sc, mass_)


#ylim = (1e-1, 1e3)
#xlim = (1e-7, 1.)
xlim = (1e-6, 5.)

plot_tstep(snap_5, first_index=0, save=True, save_path=spath, gas_frac = '5', xlim = xlim, xlogscale = True)
plot_tstep(snap_10, first_index=0, save=True, save_path=spath, gas_frac = '10', xlim = xlim, xlogscale = True)
plot_tstep(snap_20, first_index=0, save=True, save_path=spath, gas_frac = '20', xlim = xlim, xlogscale = True)
#plot_tstep(snap_10_v1, first_index=0, save=True, save_path=spath, gas_frac = '10_1', ylim = ylim, xlim = xlim, xlogscale = True)
#plot_tstep(snap_10_v2, first_index=0, save=True, save_path=spath, gas_frac = '10_2', ylim = ylim, xlim = xlim, xlogscale = True)
#plot_tstep(snap_10_f, first_index=0, save=True, save_path=spath, gas_frac = '10_f01', ylim = None, xlim = xlim, xlogscale = True)
