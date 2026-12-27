import directories_dict as dd
import time
from amuse.units import units, constants
import sys
import numpy as np
import pandas as pd
sys.path.append('/home/bcuevas/Analysis/')

from tools.statistic_sim import snap

def get_MMO_at_time(simulation, time_sim):
    sim_path = simulation.path
    time_in_yr = time_sim.value_in(units.yr)
    adaptive_tstep = pd.read_csv(sim_path + 'sim_data/adaptive_tstep.csv')
    mask = adaptive_tstep['time_sim_yr'] < time_in_yr
    data = adaptive_tstep[mask]
    ind = data['N_Snap'].argmax()
    n_snap = data['N_Snap'].to_numpy()[ind]
    time_sim = data['time_sim_yr'].to_numpy()[ind]

    stars = simulation.stars_i(int(n_snap))
    MMO_at_time = stars[stars.escaped == False].mass.max()
    return MMO_at_time.value_in(units.MSun), time_sim

def get_MMO_at_time_ph4(simulation, time_sim):
    sim_path = simulation.path
    time_in_yr = time_sim.value_in(units.yr)
    snap_info = pd.read_csv(sim_path + 'sim_data/snapshot_info.csv')
    mask = snap_info['Time_nbody_yr'] < time_in_yr
    data = snap_info[mask]
    ind = data['N_Snap'].argmax()
    n_snap = data['N_Snap'].to_numpy()[ind]
    time_sim = data['Time_nbody_yr'].to_numpy()[ind]

    stars = simulation.stars_i(int(n_snap))
    MMO_at_time = stars[stars.escaped == False].mass.max()
    return MMO_at_time.value_in(units.MSun), time_sim

def print_MMO_from_model(Model_name, time_sim):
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
        Simulations[i] = get_MMO_at_time_ph4(sim_i, time_sim)
        key_list.append(i)


    for j in Model_['Bridge'].keys():
        sim_j = snap(Model_['Bridge'][j], stars_sample, gas_sample, rscale, mass)
        Simulations[j] = get_MMO_at_time(sim_j, time_sim)
        key_list.append(j)

    # Print
    print("\n" + "=" * 120)
    print(f"DATA RESUME FOR MODEL {Model_name}")
    print("=" * 120)

    # Encabezados
    headers = ["Simulation"] + ["MMO [MSun]", "t_sim [yr]"]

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

def save_MMO_data_to_csv(Model_name, time_sim):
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
        Simulations[i] = get_MMO_at_time_ph4(sim_i, time_sim)
        key_list.append(i)

    for j in Model_['Bridge'].keys():
        sim_j = snap(Model_['Bridge'][j], stars_sample, gas_sample, rscale, mass)
        Simulations[j] = get_MMO_at_time(sim_j, time_sim)
        key_list.append(j)

    # Crear lista de diccionarios para pandas
    data_rows = []

    for key in key_list:
        data = Simulations[key]
        # Formatear los datos igual que en print_data_from_model
        formatted_data = [f"{value:.3e}" if isinstance(value, float) else str(value) for value in data]

        row_dict = {
            "Simulation": key,
            "MMO [MSun]": formatted_data[0],
            "t_sim [yr]": formatted_data[1]
        }
        data_rows.append(row_dict)

    # Crear DataFrame
    df = pd.DataFrame(data_rows)

    # Guardar a CSV
    filename = f"/home/bcuevas/Analysis/Plots/Model_{Model_name}/MMO_data.csv"
    df.to_csv(filename, index=False)

    print(f"\nCSV guardado: {filename}")
    print(f"Tiempo: {time.time() - time_:.2f} segundos")

    return


#print_data_from_model(Model_name='A')
save_MMO_data_to_csv(Model_name = 'A', time_sim = 1000000 | units.yr)
