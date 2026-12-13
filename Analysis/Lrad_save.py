from amuse.units import units
import numpy as np
import sys
sys.path.append('/home/bcuevas/Analysis/')

from tools.lagrangian_radius import parallel_lagrangian_radii_chunks


path = '/home/bcuevas/Simulations/Bridge/Model_B/sim_4_10/'
stars_sample = 'stars_'; gas_sample = 'gas_'
r_scale = 0.005 | units.pc
total_mass = 25000 | units.MSun
index_list = None
n_workers = 8
k = 7
mass_fraction = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
save_path = '/home/bcuevas/Analysis/Plots/Model_B/'
particle_type = 'stars'
use_ligated = True

parallel_lagrangian_radii_chunks(path, stars_sample, gas_sample, r_scale, total_mass,
                                     index_list, n_workers=n_workers, k=k,
                                     mass_fraction=mass_fraction,
                                     unit_=units.pc, save_path=save_path,
                                     chunk_size=None, particle_type = particle_type, use_ligated = use_ligated)
