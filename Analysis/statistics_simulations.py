import numpy as np
from scipy.optimize import curve_fit
from amuse.units import units

import sys
sys.path.append('/home/bcuevas/Analysis/')
from tools.bh_formation_mass_criteria import compute_model_statistics

import directories_dict as dd


def model(x, x_0):
    A = (x / np.abs(x_0)) ** (2 / 3)
    return A / (1 + A)

model_names = np.array(['A', 'B', 'C', 'D', 'F', 'H', 'I', 'J', 'K', 'L', 'M', 'N'])

# Separated models
models_geq = ['A', 'B', 'C', 'D', 'H', 'I']
models_leq = ['F', 'J', 'K', 'L', 'M', 'N']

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


#---------------------- Fitting model to critical mass rate vs efficiency
m_crit_rate = []
eff = []

for model_name in model_names:
    for gas_label, gas_fraction in zip(gas_labels, gas_fractions):
        if timestamp[model_name][gas_label] >= target_time*0.95:
            # Critical mass rate
            m_ini_i = critical_masses[model_name]['Initial_mass']
            m_crit_i = critical_masses[model_name][gas_label]
            q = 1 + gas_fraction
            m_crit_rate.append(m_ini_i*q/m_crit_i)

            # efficiency
            eff.append(efficiencies[model_name][gas_label])

        else:
            print(f'Model {model_name} ({gas_label}) is evolved to time {timestamp[model_name][gas_label].value_in(units.Myr)}')

m_crit_rate = np.array(m_crit_rate)
eff = np.array(eff)

# Predict model
popt, pcov = curve_fit(model, m_crit_rate, eff, p0=[20])
y_pred = model(m_crit_rate, *popt)
RMSE = np.sqrt(np.mean((y_pred - eff)**2))
RMSE_rel = np.sqrt(np.mean(((y_pred - eff)/eff)**2))

print('----------------  Ajuste de modelo a m_ini/m_crit vs e_BH ----------------', flush=True)
print('', flush=True)
print('Modelo: f(x) = poly(x)/(1 + poly(x)), poly(x) = (x/x_0)^(2/3)', flush=True)
print(f'Parametro ajustado: x_0 = {popt[0]}', flush=True)
print(f'Covarianza: x_0 = {pcov}', flush=True)
print(f'RMSE: {RMSE}', flush=True)
print(f'RMSE relativo: {RMSE_rel}', flush=True)
print('', flush=True)


#---------------------- Storaging separated data
eff_rate_dict = {}
eff_rate_dict['all'] = {'5%':[], '10%':[], '20%':[]}
eff_rate_dict['geq'] = {'5%':[], '10%':[], '20%':[]}
eff_rate_dict['leq'] = {'5%':[], '10%':[], '20%':[]}

BH_mass_rate = {}
BH_mass_rate['all'] = {'5%':[], '10%':[], '20%':[]}
BH_mass_rate['geq'] = {'5%':[], '10%':[], '20%':[]}
BH_mass_rate['leq'] = {'5%':[], '10%':[], '20%':[]}

for model_name in model_names:
    for gas_label, gas_fraction in zip(gas_labels[1:], gas_fractions[1:]):
        if timestamp[model_name][gas_label] >= target_time*0.95:
            # Efficiency rate
            eff_rate_i = efficiencies[model_name][gas_label]/efficiencies[model_name]['0%']
            if eff_rate_i >= 0.05:
                eff_rate_dict['all'][gas_label].append(eff_rate_i)

            # BH fraction rate
            m_ini_i = critical_masses[model_name]['Initial_mass']
            BH_0_i = bh_masses[model_name]['0%']
            BH_i = bh_masses[model_name][gas_label]
            BH_rate_i = (BH_i/m_ini_i)/(BH_0_i/m_ini_i)
            if eff_rate_i >= 0.05:
                BH_mass_rate['all'][gas_label].append(BH_rate_i)

            # Separated models
            if model_name in models_geq:
                if eff_rate_i >= 0.05:
                    eff_rate_dict['geq'][gas_label].append(eff_rate_i)
                    BH_mass_rate['geq'][gas_label].append(BH_rate_i)
            if model_name in models_leq:
                if eff_rate_i >= 0.05:
                    eff_rate_dict['leq'][gas_label].append(eff_rate_i)
                    BH_mass_rate['leq'][gas_label].append(BH_rate_i)

print('----------------  Aumento/disminucion eficiencia BH ----------------', flush=True)
print('', flush=True)
print(f'Gas 5%: All {np.mean(np.array(eff_rate_dict["all"]["5%"]))}', flush=True)
print(f'        M/M_crit>1 {np.mean(np.array(eff_rate_dict["geq"]["5%"]))}', flush=True)
print(f'        M/M_crit<1 {np.mean(np.array(eff_rate_dict["leq"]["5%"]))}', flush=True)

print(f'Gas 10%: All {np.mean(np.array(eff_rate_dict["all"]["10%"]))}', flush=True)
print(f'        M/M_crit>1 {np.mean(np.array(eff_rate_dict["geq"]["10%"]))}', flush=True)
print(f'        M/M_crit<1 {np.mean(np.array(eff_rate_dict["leq"]["10%"]))}', flush=True)

print(f'Gas 20%: All {np.mean(np.array(eff_rate_dict["all"]["20%"]))}', flush=True)
print(f'        M/M_crit>1 {np.mean(np.array(eff_rate_dict["geq"]["20%"]))}', flush=True)
print(f'        M/M_crit<1 {np.mean(np.array(eff_rate_dict["leq"]["20%"]))}', flush=True)

print('----------------  Aumento/disminucion M/M_s ----------------', flush=True)
print('', flush=True)
print(f'Gas 5%: All {np.mean(np.array(BH_mass_rate["all"]["5%"]))}', flush=True)
print(f'        M/M_crit>1 {np.mean(np.array(BH_mass_rate["geq"]["5%"]))}', flush=True)
print(f'        M/M_crit<1 {np.mean(np.array(BH_mass_rate["leq"]["5%"]))}', flush=True)

print(f'Gas 10%: All {np.mean(np.array(BH_mass_rate["all"]["10%"]))}', flush=True)
print(f'        M/M_crit>1 {np.mean(np.array(BH_mass_rate["geq"]["10%"]))}', flush=True)
print(f'        M/M_crit<1 {np.mean(np.array(BH_mass_rate["leq"]["10%"]))}', flush=True)

print(f'Gas 20%: All {np.mean(np.array(BH_mass_rate["all"]["20%"]))}', flush=True)
print(f'        M/M_crit>1 {np.mean(np.array(BH_mass_rate["geq"]["20%"]))}', flush=True)
print(f'        M/M_crit<1 {np.mean(np.array(BH_mass_rate["leq"]["20%"]))}', flush=True)