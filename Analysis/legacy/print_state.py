import directories_dict as dd
import time
from amuse.units import units, constants
import sys
import numpy as np
import pandas as pd
sys.path.append('/home/bcuevas/Analysis/')

from snapshot.snapshot_reader import SnapshotReader as snap
import argparse


print('Libraries loaded...', flush = True)

def get_data_from_stars_particles(simulation, target_time = None):

    # Particles
    if target_time is None:
        idx = -1
    else:
        idx = simulation.get_snapshot_index_at_time(target_time)
    stars = simulation.get_stars_snapshot(idx)
    stars_0 = simulation.get_stars_snapshot(0)

    # Data
    time = stars.get_timestamp()
    r_scale = stars[stars.escaped == False].virial_radius()
    N_stars = len(stars)
    N_ligated = len(stars[stars.escaped == False])
    N_escaped = len(stars[stars.escaped == True])
    M_bh = stars[stars.escaped == False].mass.max()
    M_cluster = stars[stars.escaped == False].total_mass() - M_bh
    M_escaped = stars[stars.escaped == True].total_mass()
    M_CMO = stars[stars.escaped == False].total_mass()
    M_tot = stars.total_mass()
    Efficiency = 1/(1+M_cluster/M_bh)

    # Initial relaxation and collision timescale
    t_cross = (r_scale ** 3 / (constants.G * M_tot)).sqrt()
    t_relax_ligated = 0.1 * N_ligated * t_cross / np.log(N_ligated)
    t_relax_all = 0.1 * N_stars * t_cross / np.log(N_stars)
    t_coll = simulation.collisional_timescale()

    # Initial relaxation timescale
    r_scale_ini = stars_0.virial_radius()
    t_cross_ini = (r_scale_ini ** 3 / (constants.G * M_tot)).sqrt()
    N_stars_ini = len(stars_0)
    t_relax_ini = 0.1 * N_stars_ini * t_cross_ini / np.log(N_stars_ini)

    # DIspersion velocity
    initial_sigma = (stars_0.vx.std()**2 + stars_0.vy.std()**2 + stars_0.vz.std()**2).sqrt()


    return (time.value_in(units.yr), t_coll.value_in(units.yr), t_cross.value_in(units.yr), t_relax_ini.value_in(units.yr), t_relax_all.value_in(units.yr),
            t_relax_ligated.value_in(units.yr), r_scale.value_in(units.pc), N_stars, N_ligated, N_escaped,
            M_bh.value_in(units.MSun), M_cluster.value_in(units.MSun), M_escaped.value_in(units.MSun), M_tot.value_in(units.MSun),
            M_CMO.value_in(units.MSun), Efficiency, initial_sigma.value_in(units.km*units.s**(-1)))

def print_data_from_model(Model_name, target_time = None):
    time_ = time.time()

    Model_, IC = dd.get_model(Model_name)
    stars_sample = 'stars_'
    gas_sample = 'gas_'
    rscale = IC['rscale']
    mass = IC['Mass']

    Simulations = {}
    key_list = []

    for i in Model_['Ph4'].keys():
        sim_i = snap(Model_['Ph4'][i], stars_sample, gas_sample, rscale, mass)
        Simulations[i] = get_data_from_stars_particles(sim_i, target_time)
        key_list.append(i)

    for j in Model_['Bridge'].keys():
        sim_j = snap(Model_['Bridge'][j], stars_sample, gas_sample, rscale, mass)
        Simulations[j] = get_data_from_stars_particles(sim_j, target_time)
        key_list.append(j)

    # Print
    print("\n" + "=" * 120)
    print(f"DATA RESUME FOR MODEL {Model_name}")
    print("=" * 120)

    # Encabezados
    headers = ["Simulation"] + ["t_sim [yr]", "t_coll [yr]", "t_cross [yr]", "t_relax_ini [yr]", "t_relax_all [yr]", "t_relax_ligated [yr]",
                                "r_virial [pc]", "N_stars", "N_ligated", "N_escaped","M_bh [MSun]", "M_cluster [MSun]", "M_escaped [MSun]",
                                "M_total [MSun]", "M_CMO [MSun]", "efficiency_bh", "velocity_disp_ini [km/s]"]

    # Imprimir encabezados
    header_format = "{:<15}" + "{:<15}" * (len(headers) - 1)
    print(header_format.format(*headers))
    print("-" * 120, flush = True)

    # Imprimir datos por simulación
    for key in key_list:
        data = Simulations[key]
        row_data = [key] + [f"{value:.3e}" if isinstance(value, (float, float)) else str(value) for value in data]
        print(header_format.format(*row_data), flush = True)

    print("=" * 120)
    print(f"Total simulations: {len(key_list)}")
    print(f'Done after {time.time() - time_} seconds', flush = True)
    return


def save_simulation_data_to_csv(Model_name, target_time=None):
    """
    Guarda los datos de las simulaciones en un archivo CSV.
    Mantiene la misma estructura que print_data_from_model.

    Args:
        Model_name (str): Nombre del modelo (A, B, C, etc.)
    """
    time_ = time.time()

    Model_, IC = dd.get_model(Model_name)
    stars_sample = 'stars_'
    gas_sample = 'gas_'
    rscale = IC['rscale']
    mass = IC['Mass']

    Simulations = {}
    key_list = []

    # Recopilar datos (misma lógica que print_data_from_model)
    for i in Model_['Ph4'].keys():
        sim_i = snap(Model_['Ph4'][i], stars_sample, gas_sample, rscale, mass)
        Simulations[i] = get_data_from_stars_particles(sim_i, target_time)
        key_list.append(i)

    for j in Model_['Bridge'].keys():
        sim_j = snap(Model_['Bridge'][j], stars_sample, gas_sample, rscale, mass)
        Simulations[j] = get_data_from_stars_particles(sim_j, target_time)
        key_list.append(j)

    # Crear lista de diccionarios para pandas
    data_rows = []

    for key in key_list:
        data = Simulations[key]
        # Formatear los datos igual que en print_data_from_model
        formatted_data = [f"{value:.3e}" if isinstance(value, float) else str(value) for value in data]

        row_dict = {
            "Simulation": key,
            "t_sim [yr]": formatted_data[0],
            "t_coll [yr]": formatted_data[1],
            "t_cross [yr]": formatted_data[2],
            "t_relax_ini [yr]": formatted_data[3],
            "t_relax_all [yr]": formatted_data[4],
            "t_relax_ligated [yr]": formatted_data[5],
            "r_virial [pc]": formatted_data[6],
            "N_stars": formatted_data[7],
            "N_ligated": formatted_data[8],
            "N_escaped": formatted_data[9],
            "M_bh [MSun]": formatted_data[10],
            "M_cluster [MSun]": formatted_data[11],
            "M_escaped [MSun]": formatted_data[12],
            "M_total [MSun]": formatted_data[13],
            "M_CMO [MSun]": formatted_data[14],
            "Efficiency": formatted_data[15],
            "velocity_disp_ini [km/s]": formatted_data[16]
        }
        data_rows.append(row_dict)

    # Crear DataFrame
    df = pd.DataFrame(data_rows)

    # Guardar a CSV
    if target_time is None:
        filename = f"/home/bcuevas/Analysis/output/Model_{Model_name}/model_{Model_name}_data.csv"
    else:
        ttime_in_Myr = target_time.value_in(units.Myr)
        filename = f"/home/bcuevas/Analysis/output/Model_{Model_name}/model_{Model_name}_{ttime_in_Myr:.2f}Myr_data.csv"
    df.to_csv(filename, index=False)

    print(f"\nCSV guardado: {filename}")
    print(f"Tiempo: {time.time() - time_:.2f} segundos")

    return


#print_data_from_model(Model_name='A')
ttime = 5 | units.Myr
save_simulation_data_to_csv(Model_name = 'K')#, target_time = ttime)
save_simulation_data_to_csv(Model_name = 'L')
save_simulation_data_to_csv(Model_name = 'M')
save_simulation_data_to_csv(Model_name = 'N')
