import directories_dict as dd
import time
from amuse.units import units
import matplotlib.cm as cm
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append('/home/bcuevas/Analysis/')

from tools.lagrangian_radius import plot_lagrad_comparison, snap_lagrad


###--------- Initialization of parameters
print('Librerias de python cargadas', flush = True)
### Models
rscale_A, mass_A, Nstars_A = (0.005 | units.pc, 50000 | units.MSun, 1000)
rscale_B, mass_B, Nstars_B = (0.005 | units.pc, 25000 | units.MSun, 500)
rscale_C, mass_C, Nstars_C = (0.005 | units.pc, 10000 | units.MSun, 1000)
rscale_D, mass_D, Nstars_D = (0.005 | units.pc, 5000 | units.MSun, 500)
rscale_F, mass_F, Nstars_F = (0.005 | units.pc, 1000 | units.MSun, 1000)

# Simulaciones
dir_5_1 = dd.Model_B['Bridge']['sim_1_5']
dir_5_2 = dd.Model_B['Bridge']['sim_2_5']
dir_10_1 = dd.Model_B['Bridge']['sim_1_10']
dir_10_2 = dd.Model_B['Bridge']['sim_2_10']

sim_5_1 = snap_lagrad(dir_5_1, 'stars_', 'gas_', rscale_B, mass_B)
sim_5_2 = snap_lagrad(dir_5_2, 'stars_', 'gas_', rscale_B, mass_B)
sim_10_1 = snap_lagrad(dir_10_1, 'stars_', 'gas_', rscale_B, mass_B)
sim_10_2 = snap_lagrad(dir_10_2, 'stars_', 'gas_', rscale_B, mass_B)

########## Rescatamos radios lagrangianos
#---------
mf_arr = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
use_center = 'stars'
nneighbours = 7
particle_type = 'all'
unit_ = units.pc
use_ligated = True
n_workers = 14
chunk_size = 200

ind_list_10 = np.arange(0, len(sim_10_normal.stars_names), 2) 
ind_list_10_10 = np.arange(0, len(sim_10_10.stars_names), 2)
ind_list_10_50 = np.arange(0, len(sim_10_50.stars_names), 2)
ind_list_10_f = np.arange(0, len(sim_10_f.stars_names), 2)

print('Extracting lagrangian radius...', flush = True)
mf_arr_10, lag_rad_10, time_10 = sim_5_1.parallel_lagrangian_radii_list(snap_ind_list=ind_list_10, mf_arr=mf_arr,
                                                                              use_center=use_center, nneighbours=nneighbours,
                                                                              particle_type=particle_type, unit_=unit_,
                                                                              use_ligated=use_ligated, n_cores=n_workers, chunk_size=chunk_size)

mf_arr_10_10, lag_rad_10_10, time_10_10 = sim_5_2.parallel_lagrangian_radii_list(snap_ind_list=ind_list_10_10, mf_arr=mf_arr,
                                                                                   use_center=use_center, nneighbours=nneighbours,
                                                                                   particle_type=particle_type, unit_=unit_,
                                                                                   use_ligated=use_ligated, n_cores=n_workers, chunk_size=chunk_size)

mf_arr_10_50, lag_rad_10_50, time_10_50 = sim_10_1.parallel_lagrangian_radii_list(snap_ind_list=ind_list_10_50, mf_arr=mf_arr,
                                                                                   use_center=use_center, nneighbours=nneighbours,
                                                                                   particle_type=particle_type, unit_=unit_,
                                                                                   use_ligated=use_ligated, n_cores=n_workers, chunk_size=chunk_size)

mf_arr_10_f, lag_rad_10_f, time_10_f = sim_10_2.parallel_lagrangian_radii_list(snap_ind_list=ind_list_10_f, mf_arr=mf_arr,
                                                                               use_center=use_center, nneighbours=nneighbours,
                                                                               particle_type=particle_type, unit_=unit_,
                                                                               use_ligated=use_ligated, n_cores=n_workers, chunk_size=chunk_size)

print('done', flush = True)
print('', flush = True)

########## Graficamos radios lagrangianos
#---------
print('doing plot...', flush = True)
cmap = cm.coolwarm
fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
plt.subplots_adjust(hspace=0.0)
colors = cmap(np.linspace(0, 1, 5))[::-1]
xlim = (-0.001, 1.001)
ylim = (1e-4, 10.)

for ax_idx, ax in enumerate(axes):
    ax.plot(time_10.value_in(units.yr)/1e6, lag_rad_10[ax_idx].value_in(units.pc), color=colors[0], linestyle='-', linewidth=1.5, label='dt')
    ax.plot(time_10_10.value_in(units.yr)/1e6, lag_rad_10_10[ax_idx].value_in(units.pc), color=colors[1], linestyle='-', linewidth=1.5, label='dt/10')
    ax.plot(time_10_50.value_in(units.yr)/1e6, lag_rad_10_50[ax_idx].value_in(units.pc), color=colors[-1], linestyle='-', linewidth=1.5, label='dt/50')
    ax.plot(time_10_f.value_in(units.yr)/1e6, lag_rad_10_f[ax_idx].value_in(units.pc), color=colors[-2], linestyle='-', linewidth=1.5, label='f=0.1')
    ax.set_yscale('log')
    ax.set_xscale('log')
    
    ax.set_ylabel(f'{int(mf_arr[ax_idx]*100)}', fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(axis='y', which='both', left=True, right=True, labelleft=True)
    
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.legend(loc='best', fontsize=9, framealpha=0.9)

# Set labels and limits
axes[-1].set_xlabel('Time (Myr)', fontsize=12)

# Final formatting
plt.tight_layout()
plt.subplots_adjust(hspace=0.0)

filename = f'/home/bcuevas/Analysis/Plots/Ligated/Model_B/test_comparison_{particle_type}.png'
plt.savefig(filename, bbox_inches='tight', dpi=300, facecolor='white')
plt.show()
print(f"Plot saved as: {filename}", flush = True)
