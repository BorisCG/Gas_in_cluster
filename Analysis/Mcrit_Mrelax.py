from plot_utils.bh_formation_mass_criteria_plotter import (plot_quantity_vs_mass_ratio_unified,
                                                           plot_two_quantities_vs_mass_ratio, get_data)
from amuse.units import units
import numpy as np
import pandas as pd


#---------------------------- Models, symbols, quantities
Mod_names = ['A', 'B', 'C', 'D', 'F', 'H', 'I', 'J', 'K', 'L', 'M', 'N']
simbols_list = ['v', 'D', 'o', 'p', 'h', 'H', 'd', '<','>','*', 'P', 'X']
quantities = ['efficiency', 'bh_fraction', 'escaped_fraction', 'normalized_efficiency', 'normalized_bh_mass']
x_quantities = ['Mcrit_rate', 'Mrelax_rate', 'gas_fraction', 'Mcrit_rate_norm']
t_end = 5 | units.Myr

#---------------------------- Extract data
print('------------------------------------------------', flush=True)
print('Calculating data for all models...', flush=True)
critical_masses, relaxation_masses, efficiencies, bh_masses, escaped_masses, timestamp = get_data(model_names = Mod_names,
                                                                                                  target_time = t_end)
computed_data_dict = {'critical_masses': critical_masses,
                      'relaxation_masses': relaxation_masses,
                      'efficiencies': efficiencies,
                      'bh_mass': bh_masses,
                      'escaped_masses': escaped_masses,
                      'timestamp': timestamp}

# Save efficiencies vs M_ini/M_crit
m_ini = np.array([critical_masses[name]['Initial_mass'].value_in(units.MSun)
                  for name in Mod_names])

m_crit_0 = np.array([critical_masses[name]['0%'].value_in(units.MSun)
                     for name in Mod_names])
m_crit_5 = np.array([critical_masses[name]['5%'].value_in(units.MSun)
                     for name in Mod_names])
m_crit_10 = np.array([critical_masses[name]['10%'].value_in(units.MSun)
                      for name in Mod_names])
m_crit_20 = np.array([critical_masses[name]['20%'].value_in(units.MSun)
                      for name in Mod_names])

x_crit_0 = m_ini / m_crit_0
x_crit_5 = m_ini * 1.05 / m_crit_5
x_crit_10 = m_ini * 1.1 / m_crit_10
x_crit_20 = m_ini * 1.2 / m_crit_20

y_0 = np.array([efficiencies[name]['0%'] for name in Mod_names])
y_5 = np.array([efficiencies[name]['5%'] for name in Mod_names])
y_10 = np.array([efficiencies[name]['10%'] for name in Mod_names])
y_20 = np.array([efficiencies[name]['20%'] for name in Mod_names])

mask_0 = ~np.isnan(y_0)
mask_5 = ~np.isnan(y_5)
mask_10 = ~np.isnan(y_10)
mask_20 = ~np.isnan(y_20)

x_data = np.array(list(x_crit_0[mask_0]) + list(x_crit_5[mask_5]) + list(x_crit_10[mask_10]) + list(x_crit_20[mask_20]))
y_data = np.array(list(y_0[mask_0]) + list(y_5[mask_5]) + list(y_10[mask_10]) + list(y_20[mask_20]))

df = pd.DataFrame({'x': x_data, 'y': y_data})
df.to_csv('/home/bcuevas/Analysis/output/datos_efficiency_vs_Mcrit_rate.csv', index=False, float_format='%.15g')  # 15 dígitos de precisión


#---------------------------- Plot configuration
quantity_1 = 'normalized_efficiency'
quantity_2 = 'normalized_bh_mass'

spath = '/home/bcuevas/Analysis/output/'


X_mode = 'gas_fraction'

plot_1 = True
plot_2 = True

print('Done!', flush=True)
print('', flush=True)
print('Making plots...')

#---------------------------- Making plots
if plot_1:
    for quantity in quantities:
        print(f'Doing plot of {quantity} vs M/M_crit and {quantity} vs M/M_relax...', flush=True)
        plot_quantity_vs_mass_ratio_unified(model_names = Mod_names,
                                            model_symbols = simbols_list,
                                            target_time = t_end,
                                            computed_data=computed_data_dict,
                                            quantity=quantity,
                                            save_path=spath,
                                            show_plot=False)

if plot_2:
    print(f'Doing plot of normalized_efficiency vs Mcrit_rate_norm and normalized_bh_mas vs Mcrit_rate_norm...', flush=True)
    plot_two_quantities_vs_mass_ratio(model_names = Mod_names,
                                      model_symbols = simbols_list,
                                      target_time = t_end,
                                      computed_data=computed_data_dict,
                                      left_quantity=quantity_1,
                                      right_quantity=quantity_2,
                                      x_quantity='Mcrit_rate_norm',
                                      save_path=spath,
                                      show_plot=True)

    print(f'Doing plot of normalized_efficiency vs gas_fraction and normalized_bh_mas vs gas_fraction...', flush=True)
    plot_two_quantities_vs_mass_ratio(model_names=Mod_names,
                                      model_symbols=simbols_list,
                                      target_time=t_end,
                                      computed_data=computed_data_dict,
                                      left_quantity=quantity_1,
                                      right_quantity=quantity_2,
                                      x_quantity='gas_fraction',
                                      save_path=spath,
                                      show_plot=True)

    print(f'Doing plot of efficiency vs Mcrit_rate and bh_fraction vs Mcrit_rate...', flush=True)
    plot_two_quantities_vs_mass_ratio(model_names=Mod_names,
                                      model_symbols=simbols_list,
                                      target_time=t_end,
                                      computed_data=computed_data_dict,
                                      left_quantity='efficiency',
                                      right_quantity='bh_fraction',
                                      x_quantity='Mcrit_rate',
                                      save_path=spath,
                                      show_plot=True)
else:
    print('No plots done...', flush=True)

print('Done!', flush=True)