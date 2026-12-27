import numpy as np
from amuse.units import units
from amuse.io import write_set_to_file

import sys
sys.path.append('/home/bcuevas/Analysis/')

from Analysis.tools.mass_evolution import store_mass_info_from_simulation
from Analysis.tools.mass_scales import compute_critical_mass, compute_relaxation_mass, compute_velocity_dispersion
from snapshot.snapshot_reader import SnapshotReader

import directories_dict as dd

Models = ['A', 'B', 'C', 'D', 'F', 'H', 'I', 'J', 'K', 'L', 'M', 'N']

First = True
for model in Models:
    Models, IC = dd.get_model(Model_name=model)

    print(f'Starting with model {model}...', flush=True)

    stars_0 = SnapshotReader(Models['Ph4']['sim_1'], 'stars_', 'stars_', IC['rscale'], IC['Mass']).get_stars_snapshot(0)
    sigma = velocity_disp = compute_velocity_dispersion(stars_0)
    star_mass = stars_0.mass.min()
    star_radius = stars_0.radius.min()

    M_crit_0 = compute_critical_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                     star_radius=star_radius, velocity_dispersion=sigma, target_time=5 | units.Myr, gas_fraction=0.)
    M_crit_5 = compute_critical_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                     star_radius=star_radius, velocity_dispersion=sigma, target_time=5 | units.Myr, gas_fraction=0.05)
    M_crit_10 = compute_critical_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                      star_radius=star_radius, velocity_dispersion=sigma, target_time=5 | units.Myr, gas_fraction=0.1)
    M_crit_20 = compute_critical_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                      star_radius=star_radius, velocity_dispersion=sigma, target_time=5 | units.Myr, gas_fraction=0.2)

    M_relax_0 = compute_relaxation_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                        target_time=5 | units.Myr, gas_fraction=0.)
    M_relax_5 = compute_relaxation_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                        target_time=5 | units.Myr, gas_fraction=0.05)
    M_relax_10 = compute_relaxation_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                         target_time=5 | units.Myr, gas_fraction=0.1)
    M_relax_20 = compute_relaxation_mass(virial_radius=IC['rscale'], star_mass=star_mass,
                                         target_time=5 | units.Myr, gas_fraction=0.2)

    sim_0 = store_mass_info_from_simulation(simulation_path=Models['Ph4']['sim_1'],
                                            stars_prefix='stars_',
                                            gas_prefix='stars_',
                                            r_scale = IC['rscale'],
                                            total_mass = IC['Mass'],
                                            output_particles=None,
                                            snapshot_indices=np.array([-1]))

    sim_5 = store_mass_info_from_simulation(simulation_path=Models['Bridge']['sim_5'],
                                            stars_prefix='stars_',
                                            gas_prefix='gas_',
                                            r_scale=IC['rscale'],
                                            total_mass=IC['Mass'],
                                            output_particles=None,
                                            snapshot_indices=np.array([-1]))

    sim_10 = store_mass_info_from_simulation(simulation_path=Models['Bridge']['sim_10'],
                                             stars_prefix='stars_',
                                             gas_prefix='gas_',
                                             r_scale=IC['rscale'],
                                             total_mass=IC['Mass'],
                                             output_particles=None,
                                             snapshot_indices=np.array([-1]))

    sim_20 = store_mass_info_from_simulation(simulation_path=Models['Bridge']['sim_20'],
                                             stars_prefix='stars_',
                                             gas_prefix='gas_',
                                             r_scale=IC['rscale'],
                                             total_mass=IC['Mass'],
                                             output_particles=None,
                                             snapshot_indices=np.array([-1]))

    sim_0.Model_ID = f'{model}_0'; sim_0.M_crit = M_crit_0; sim_0.M_relax = M_relax_0
    sim_5.Model_ID = f'{model}_5'; sim_5.M_crit = M_crit_5; sim_5.M_relax = M_relax_5
    sim_10.Model_ID = f'{model}_10'; sim_10.M_crit = M_crit_10; sim_10.M_relax = M_relax_10
    sim_20.Model_ID = f'{model}_20'; sim_20.M_crit = M_crit_20; sim_20.M_relax = M_relax_20

    if First:
        particle_set=sim_0
        First = False
    else:
        particle_set.add_particles(sim_0)

    particle_set.add_particles(sim_5)
    particle_set.add_particles(sim_10)
    particle_set.add_particles(sim_20)

    print('done!', flush=True)
    print('', flush=True)

write_set_to_file(particle_set, '/home/bcuevas/Analysis/output/final_state_models_info.hdf5', format='hdf5', close_file=True,
                  overwrite_file=True, compression=True, compression_opts=7)