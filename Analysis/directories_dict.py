import numpy as np
from amuse.units import units


#------------------------ Directories for Ph4 simulations
Model_A_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_A/sim_1/'}
Model_B_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_B/sim_1/',
               'test_1c': '/home/bcuevas/Simulations/Ph4/Model_B/test_1_core/',
               'test_2c': '/home/bcuevas/Simulations/Ph4/Model_B/test_2_core/',
               'test_4c': '/home/bcuevas/Simulations/Ph4/Model_B/test_4_core/',
               'test_8c': '/home/bcuevas/Simulations/Ph4/Model_B/test_8_core/'}
Model_C_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_C/sim_1/'}
Model_D_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_D/sim_1/'}
Model_F_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_F/sim_1/'}

Model_H_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_H/sim_2/',
               'sim_2': '/home/bcuevas/Simulations/Ph4/Model_H/sim_2/'}
Model_I_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_I/sim_1/'}
Model_J_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_J/sim_1/'}
Model_K_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_K/sim_1/'}

Model_L_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_L/sim_2/',
               'sim_2': '/home/bcuevas/Simulations/Ph4/Model_L/sim_2/'}
Model_M_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_M/sim_2/',
               'sim_2': '/home/bcuevas/Simulations/Ph4/Model_M/sim_2/'}
Model_N_ph4 = {'sim_1': '/home/bcuevas/Simulations/Ph4/Model_N/sim_2/',
               'sim_2': '/home/bcuevas/Simulations/Ph4/Model_N/sim_2/'}
#------------------------------------------------


#------------------------ Directories for Bridge simulations
Model_A_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_A/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_A/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_A/sim_1_20/',
                  'sim_2_5': '/home/bcuevas/Simulations/Bridge/Model_A/sim_2_5/',
                  'sim_2_10': '/home/bcuevas/Simulations/Bridge/Model_A/sim_2_10/',
                  'sim_2_20': '/home/bcuevas/Simulations/Bridge/Model_A/sim_2_20/',
                  'sim_3_5': '/home/bcuevas/Simulations/Bridge/Model_A/sim_3_5/',
                  'sim_3_10': '/home/bcuevas/Simulations/Bridge/Model_A/sim_3_10/',
                  'sim_3_20': '/home/bcuevas/Simulations/Bridge/Model_A/sim_3_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_A/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_A/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_A/sim_4_20/'}
Model_A_bridge['sim_5'] = Model_A_bridge['sim_4_5']
Model_A_bridge['sim_10'] = Model_A_bridge['sim_4_10']
Model_A_bridge['sim_20'] = Model_A_bridge['sim_4_20']

Model_B_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_B/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_B/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_B/sim_1_20/',
                  'test_10': '/home/bcuevas/Simulations/Bridge/Model_B/test_10/',
                  'test_50': '/home/bcuevas/Simulations/Bridge/Model_B/test_50/',
                  'sim_2_5': '/home/bcuevas/Simulations/Bridge/Model_B/sim_2_5/',
                  'sim_2_10': '/home/bcuevas/Simulations/Bridge/Model_B/sim_2_10/',
                  'sim_2_20': '/home/bcuevas/Simulations/Bridge/Model_B/sim_2_20/',
                  'sim_3_5': '/home/bcuevas/Simulations/Bridge/Model_B/sim_3_5/',
                  'sim_3_10': '/home/bcuevas/Simulations/Bridge/Model_B/sim_3_10/',
                  'sim_3_20': '/home/bcuevas/Simulations/Bridge/Model_B/sim_3_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_B/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_B/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_B/sim_4_20/'}
Model_B_bridge['sim_5'] = Model_B_bridge['sim_4_5']
Model_B_bridge['sim_10'] = Model_B_bridge['sim_4_10']
Model_B_bridge['sim_20'] = Model_B_bridge['sim_4_20']

Model_C_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_C/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_C/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_C/sim_1_20/',
                  'sim_2_5': '/home/bcuevas/Simulations/Bridge/Model_C/sim_2_5/',
                  'sim_2_10': '/home/bcuevas/Simulations/Bridge/Model_C/sim_2_10/',
                  'sim_2_20': '/home/bcuevas/Simulations/Bridge/Model_C/sim_2_20/',
                  'sim_3_5': '/home/bcuevas/Simulations/Bridge/Model_C/sim_3_5/',
                  'sim_3_10': '/home/bcuevas/Simulations/Bridge/Model_C/sim_3_10/',
                  'sim_3_20': '/home/bcuevas/Simulations/Bridge/Model_C/sim_3_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_C/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_C/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_C/sim_4_20/'}
Model_C_bridge['sim_5'] = Model_C_bridge['sim_4_5']
Model_C_bridge['sim_10'] = Model_C_bridge['sim_4_10']
Model_C_bridge['sim_20'] = Model_C_bridge['sim_4_20']


Model_D_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_D/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_D/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_D/sim_1_20/',
                  'sim_2_5': '/home/bcuevas/Simulations/Bridge/Model_D/sim_2_5/',
                  'sim_2_10': '/home/bcuevas/Simulations/Bridge/Model_D/sim_2_10/',
                  'sim_2_20': '/home/bcuevas/Simulations/Bridge/Model_D/sim_2_20/',
                  'sim_3_5': '/home/bcuevas/Simulations/Bridge/Model_D/sim_3_5/',
                  'sim_3_10': '/home/bcuevas/Simulations/Bridge/Model_D/sim_3_10/',
                  'sim_3_20': '/home/bcuevas/Simulations/Bridge/Model_D/sim_3_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_D/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_D/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_D/sim_4_20/'}
Model_D_bridge['sim_5'] = Model_D_bridge['sim_4_5']
Model_D_bridge['sim_10'] = Model_D_bridge['sim_4_10']
Model_D_bridge['sim_20'] = Model_D_bridge['sim_4_20']

Model_F_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_F/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_F/sim_1_10/', 
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_F/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_F/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_F/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_F/sim_4_20/'}

Model_F_bridge['sim_5'] = Model_F_bridge['sim_4_5']
Model_F_bridge['sim_10'] = Model_F_bridge['sim_4_10']
Model_F_bridge['sim_20'] = Model_F_bridge['sim_4_20']

Model_H_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_H/sim_1_5/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_H/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_H/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_H/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_H/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_H/sim_4_20/'}
Model_H_bridge['sim_5'] = Model_H_bridge['sim_4_5']
Model_H_bridge['sim_10'] = Model_H_bridge['sim_4_10']
Model_H_bridge['sim_20'] = Model_H_bridge['sim_4_20']

Model_I_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_I/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_I/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_I/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_I/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_I/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_I/sim_4_20/'}
Model_I_bridge['sim_5'] = Model_I_bridge['sim_4_5']
Model_I_bridge['sim_10'] = Model_I_bridge['sim_4_10']
Model_I_bridge['sim_20'] = Model_I_bridge['sim_4_20']

Model_J_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_J/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_J/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_J/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_J/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_J/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_J/sim_4_20/'}
Model_J_bridge['sim_5'] = Model_J_bridge['sim_4_5']
Model_J_bridge['sim_10'] = Model_J_bridge['sim_4_10']
Model_J_bridge['sim_20'] = Model_J_bridge['sim_4_20']

Model_K_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_K/sim_1_5_v2/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_K/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_K/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_K/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_K/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_K/sim_4_20/'}
Model_K_bridge['sim_5'] = Model_K_bridge['sim_4_5']
Model_K_bridge['sim_10'] = Model_K_bridge['sim_4_10']
Model_K_bridge['sim_20'] = Model_K_bridge['sim_4_20']

Model_L_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_L/sim_1_5/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_L/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_L/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_L/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_L/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_L/sim_4_20/'}
Model_L_bridge['sim_5'] = Model_L_bridge['sim_4_5']
Model_L_bridge['sim_10'] = Model_L_bridge['sim_4_10']
Model_L_bridge['sim_20'] = Model_L_bridge['sim_4_20']

Model_M_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_M/sim_1_5/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_M/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_M/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_M/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_M/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_M/sim_4_20/'}
Model_M_bridge['sim_5'] = Model_M_bridge['sim_4_5']
Model_M_bridge['sim_10'] = Model_M_bridge['sim_4_10']
Model_M_bridge['sim_20'] = Model_M_bridge['sim_4_20']

Model_N_bridge = {'sim_1_5': '/home/bcuevas/Simulations/Bridge/Model_N/sim_1_5/',
                  'sim_1_10': '/home/bcuevas/Simulations/Bridge/Model_N/sim_1_10/',
                  'sim_1_20': '/home/bcuevas/Simulations/Bridge/Model_N/sim_1_20/',
                  'sim_4_5': '/home/bcuevas/Simulations/Bridge/Model_N/sim_4_5/',
                  'sim_4_10': '/home/bcuevas/Simulations/Bridge/Model_N/sim_4_10/',
                  'sim_4_20': '/home/bcuevas/Simulations/Bridge/Model_N/sim_4_20/'}
Model_N_bridge['sim_5'] = Model_N_bridge['sim_4_5']
Model_N_bridge['sim_10'] = Model_N_bridge['sim_4_10']
Model_N_bridge['sim_20'] = Model_N_bridge['sim_4_20']
#------------------------------------------------

#------------------------ General directories
Model_A = {'Ph4': Model_A_ph4, 'Bridge': Model_A_bridge}
Model_B = {'Ph4': Model_B_ph4, 'Bridge': Model_B_bridge}
Model_C = {'Ph4': Model_C_ph4, 'Bridge': Model_C_bridge}
Model_D = {'Ph4': Model_D_ph4, 'Bridge': Model_D_bridge}
Model_F = {'Ph4': Model_F_ph4, 'Bridge': Model_F_bridge}

Model_H = {'Ph4': Model_H_ph4, 'Bridge': Model_H_bridge}
Model_I = {'Ph4': Model_I_ph4, 'Bridge': Model_I_bridge}
Model_J = {'Ph4': Model_J_ph4, 'Bridge': Model_J_bridge}
Model_K = {'Ph4': Model_K_ph4, 'Bridge': Model_K_bridge}

Model_L = {'Ph4': Model_L_ph4, 'Bridge': Model_L_bridge}
Model_M = {'Ph4': Model_M_ph4, 'Bridge': Model_M_bridge}
Model_N = {'Ph4': Model_N_ph4, 'Bridge': Model_N_bridge}

Bridge = {'Model_A': Model_A_bridge, 'Model_B': Model_B_bridge,
          'Model_C': Model_C_bridge, 'Model_D': Model_D_bridge, 
          'Model_F': Model_F_bridge, 'Model_H': Model_H_bridge,
          'Model_I': Model_I_bridge, 'Model_J': Model_J_bridge,
          'Model_K': Model_K_bridge, 'Model_L': Model_L_bridge,
          'Model_M': Model_M_bridge, 'Model_N': Model_N_bridge}

Ph4 = {'Model_A': Model_A_ph4, 'Model_B': Model_B_ph4, 'Model_C': Model_C_ph4, 
        'Model_D': Model_D_ph4, 'Model_F': Model_F_ph4, 'Model_H': Model_H_ph4,
        'Model_I': Model_I_ph4, 'Model_J': Model_J_ph4, 'Model_K': Model_K_ph4,
        'Model_L': Model_L_ph4, 'Model_M': Model_M_ph4, 'Model_N': Model_N_ph4}
#------------------------------------------------


#------------------------ Initial Conditions
IC = {}
IC['A'] = {'rscale': 0.005 | units.pc, 'Mass': 50000 | units.MSun, 'Nstars': 1000}
IC['B'] = {'rscale': 0.005 | units.pc, 'Mass': 25000 | units.MSun, 'Nstars': 500}
IC['C'] = {'rscale': 0.005 | units.pc, 'Mass': 10000 | units.MSun, 'Nstars': 1000}
IC['D'] = {'rscale': 0.005 | units.pc, 'Mass': 5000 | units.MSun, 'Nstars': 500}
IC['F'] = {'rscale': 0.005 | units.pc, 'Mass': 1000 | units.MSun, 'Nstars': 1000}

IC['H'] = {'rscale': 0.01 | units.pc, 'Mass': 50000 | units.MSun, 'Nstars': 5000}
IC['I'] = {'rscale': 0.01 | units.pc, 'Mass': 10000 | units.MSun, 'Nstars': 1000}
IC['J'] = {'rscale': 0.01 | units.pc, 'Mass': 5000 | units.MSun, 'Nstars': 5000}
IC['K'] = {'rscale': 0.01 | units.pc, 'Mass': 1000 | units.MSun, 'Nstars': 1000}

IC['L'] = {'rscale': 0.1 | units.pc, 'Mass': 500000 | units.MSun, 'Nstars': 10000}
IC['M'] = {'rscale': 0.1 | units.pc, 'Mass': 100000 | units.MSun, 'Nstars': 10000}
IC['N'] = {'rscale': 0.1 | units.pc, 'Mass': 10000 | units.MSun, 'Nstars': 10000}

#------------------------------------------------



def show_directories(diccionario):
    """
    Muestra información acerca de los directorios almacenados en diccionarios.

    Args:
        diccionario: Diccionario con la estructura de directorios
    """
    print("=" * 80)

    # Verificar si es un diccionario de modelo general (Model_A, Model_B, etc.)
    if 'Ph4' in diccionario and 'Bridge' in diccionario:
        nombre_modelo = [k for k, v in globals().items() if v is diccionario and k.startswith('Model_')][0]
        print(f"DIRECTORIOS PARA {nombre_modelo.upper()}")
        print("=" * 80)

        # Mostrar directorios Ph4
        print("PH4 SIMULATIONS:")
        print("-" * 40)
        for sim_name, path in diccionario['Ph4'].items():
            print(f"{nombre_modelo}['Ph4']['{sim_name}']: {path}")

        print()

        # Mostrar directorios Bridge
        print("BRIDGE SIMULATIONS:")
        print("-" * 40)
        for sim_name, path in diccionario['Bridge'].items():
            print(f"{nombre_modelo}['Bridge']['{sim_name}']: {path}")

    # Verificar si es un diccionario de tipo de simulación (Bridge o Ph4)
    elif all(key.startswith('Model_') for key in diccionario.keys()):
        tipo_simulacion = [k for k, v in globals().items() if v is diccionario][0]
        print(f"DIRECTORIOS PARA {tipo_simulacion.upper()}")
        print("=" * 80)

### Models

Models = {'A': Model_A,
          'B': Model_B,
          'C': Model_C,
          'D': Model_D,
          'F': Model_F,
          'H': Model_H,
          'I': Model_I,
          'J': Model_J,
          'K': Model_K,
          'L': Model_L,
          'M': Model_M,
          'N': Model_N,}

def get_model(Model_name = 'A', verbose=False):

    if verbose:
        show_directories(Models[Model_name])

    return Models[Model_name], IC[Model_name]

