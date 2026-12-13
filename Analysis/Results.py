from amuse.units import units
from amuse.datamodel import Particles, Particle
from amuse.io import write_set_to_file

import numpy as np

from tools.bh_formation_mass_criteria import compute_model_statistics

import directories_dict as dd

def initial_star_radius_mass(Nstars, total_mass):
    m_stars = total_mass / Nstars
    if m_stars <= 1.01 | units.MSun:
        m_stars = 1 | units.MSun
        r_stars = 1 | units.RSun

    if m_stars > 49.99 | units.MSun:
        m_stars = 50 | units.MSun
        r_stars = 11.7 | units.RSun

    else:
        m_stars = 10 | units.MSun
        r_stars = 4.7 | units.RSun

    return m_stars, r_stars

#-+-+-+-+-+-+-+-+-+-+-+ Initializing data

print('------------------ Storaging final results of models', flush=True)
print('', flush=True)
print('Calculating data...', end=' ', flush=True)
print('done', flush=True)
print('', flush=True)

# Models name
model_names = np.array(['A', 'B', 'C', 'D', 'F', 'H', 'I', 'J', 'K', 'L', 'M', 'N'])

# Gas label
gas_labels = ['0%', '5%', '10%', '20%']
gas_fractions = [0, 0.05, 0.1, 0.2]

models_list = []
virial_radii = []
total_masses = []
target_time = 5 | units.Myr

for model_name in model_names:
    model_dict, ic = dd.get_model(model_name)
    virial_radii.append(ic['rscale'])
    total_masses.append(ic['Mass'])
    models_list.append(model_dict)

# Extract data
critical_masses, relaxation_masses, efficiencies, bh_masses, escaped_masses, timestamp = compute_model_statistics(
    models_list, model_names, virial_radii, total_masses, target_time
)

#-+-+-+-+-+-+-+-+-+-+-+ Storing data in particles set

DataParticles = Particles(0)
key=0

for model_name in model_names:
    for gas_label, gas_fraction in zip(gas_labels, gas_fractions):
        print(f'Doing model {model_name} with {gas_label} of gas...', end=' ', flush=True)

        # Initial conditions
        model_dict, ic = dd.get_model(model_name)
        m_stars, r_stars = initial_star_radius_mass(ic['Nstars'], ic['Mass'])

        Model_i = Particle(key=key)
        Model_i.Model_ID = f'{model_name}_{gas_label}'
        Model_i.gas_fraction = gas_fraction
        Model_i.virial_radius_ini = ic['rscale']
        Model_i.m_stars_ini = m_stars
        Model_i.r_stars_ini = r_stars

        # Mass info
        Model_i.Stars_mass_ini = critical_masses[model_name]['Initial_mass']
        Model_i.Gas_mass_ini = critical_masses[model_name]['Initial_mass']*gas_fraction
        Model_i.Critical_mass = critical_masses[model_name][gas_label]
        Model_i.Relaxation_mass = relaxation_masses[model_name][gas_label]
        Model_i.BH_mass = bh_masses[model_name][gas_label]
        Model_i.Escaped_mass = escaped_masses[model_name][gas_label]
        Model_i.CMO_mass = Model_i.Stars_mass_ini - Model_i.Escaped_mass
        Model_i.NSC_mass = Model_i.CMO_mass - Model_i.BH_mass

        # Efficiency, timestamp
        Model_i.Efficiency = efficiencies[model_name][gas_label]
        Model_i.timestamp = timestamp[model_name][gas_label]

        # Add particle
        DataParticles.add_particle(Model_i)

        print('done', flush=True)

        # Update key
        key = key + 1

# Saving data
filename = '/home/bcuevas/Analysis/output/Models_data_at_time.hdf5'
write_set_to_file(DataParticles, filename, format='hdf5', close_file=True,
                  overwrite_file=True, compression=True, compression_opts=7)
