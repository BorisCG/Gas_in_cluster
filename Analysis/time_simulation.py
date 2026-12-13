import os
import directories_dict as dd
import argparse

def get_time_from_file(filename):
    sim_file = open(filename, 'r').readlines()
    times = []

    for i in sim_file:
        if i[:12] == 'Time passed:':
            times.append(i[13:21])

    return times


def calcular_tiempo_total_simple_string(tiempos, do_print=False):
    """
    Versión SIMPLE usando comparación de strings
    """
    if not tiempos:
        return 0, 0, 0, 0  # d, h, m, s

    # 1. Contar cambios de día (string actual < string anterior)
    dias = 0
    for i in range(1, len(tiempos)):
        if tiempos[i] < tiempos[i - 1]:
            dias += 1

    # 2. Obtener último tiempo
    h, m, s = map(int, tiempos[-1].split(':'))

    # 3. Calcular total
    total_seg = dias * 86400 + h * 3600 + m * 60 + s

    # 4. Convertir a componentes
    d_total = total_seg // 86400
    h_total = (total_seg % 86400) // 3600
    m_total = (total_seg % 3600) // 60
    s_total = total_seg % 60

    if do_print:
        print(f"{d_total} días, {h_total:02d}:{m_total:02d}:{s_total:02d}")

    return d_total, h_total, m_total, s_total


def sumar_tiempos(time_list, do_print=False):
    d = 0
    h = 0
    m = 0
    s = 0

    for time in time_list:
        d += time[0]
        h += time[1]
        m += time[2]
        s += time[3]

    # Agregamos segundos a minutos
    m += s // 60
    s -= (s // 60) * 60

    # Agregamos minutos a horas
    h += m // 60
    m -= (m // 60) * 60

    # Agregamos horas a dias
    d += h // 24
    h -= (h // 24) * 24

    if do_print:
        print(f"{d} días, {h:02d}:{m:02d}:{s:02d}")

    return d, h, m, s


def total_sim_time(path=".", write_in_file_flag=False, do_print=True):
    # Obtenemos archivos de registro
    files = []

    for names in os.listdir(path):
        if names.startswith("0_output_") and names.endswith(".txt"):
            files.append(names)

    files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))

    # Calculamos tiempos de simulacion
    times = []
    for i in files:
        time_reg = get_time_from_file(path + i)
        times.append(calcular_tiempo_total_simple_string(time_reg))

    # Sumamos
    d, h, m, s = sumar_tiempos(times, do_print=do_print)
    if write_in_file_flag:
        return d, h, m, s, len(files), path
    
    print(f'Directorio: {path}', flush=True)
    print(f'Numero de archivos: {len(files)}', flush=True)
    print('', flush=True)
    
    return d, h, m, s

def Model_sim_time(Model_name = 'A'):
    model, ic = dd.get_model(Model_name)

    print(f'##### Tiempo de simulaciones  para Model {Model_name}')
    print('')
    print('')

    for key in model['Ph4'].keys():
        total_sim_time(path=model['Ph4'][key])
        print('')
        print('--------------------------------------')
        print('')

    for key in model['Bridge'].keys():
        total_sim_time(path=model['Bridge'][key])
        print('')
        print('--------------------------------------')
        print('')

    print('#################################################################')
    print('')
    print('')

def write_sim_time(filename, Model_list = ['A']):

    # Verificar si el archivo existe para escribir encabezados
    write_header = not os.path.exists(filename)
    
    with open(filename, 'a', newline='') as f:
        # Escribir encabezados si es necesario
        if write_header:
            f.write("Model,Type,model_id,Nfiles,days,hours,minutes,seconds\n")
        
        # Model, Type, model_id, Nfiles, days, hours, minutes, seconds
        for mod in Model_list:

            model, ic = dd.get_model(mod, verbose=False)

            # Nbody
            for key in model['Ph4'].keys():
                d, h, m, s, N, path_i = total_sim_time(path=model['Ph4'][key], write_in_file_flag=True, do_print=False)
                f.write(f"{mod},PH4,{key},{N},{d},{h},{m},{s}\n")

            # Nbody + SPH
            for key in model['Bridge'].keys():
                d, h, m, s, N, path_i = total_sim_time(path=model['Bridge'][key], write_in_file_flag=True, do_print=False)
                f.write(f"{mod},Bridge,{key},{N},{d},{h},{m},{s}\n")

            print(f'model {mod} done...', flush = True)

def main():
    
    # Configuración simple de argumentos
    parser = argparse.ArgumentParser(description='Tiempos de simulacion')

    # Argumentos existentes y nuevos
    parser.add_argument('--model', '-m', type=str,
                       help='Nombre del modelo (A, B, C, etc.)')
    parser.add_argument('--model_list', '-ml', nargs='+', type=str,
                       help='Lista de modelos (ej: --model_list A B C)')
    parser.add_argument('--output', '-o', type=str,
                       help='Archivo de salida para escribir resultados')
    parser.add_argument('--print', '-p', action='store_true',
                       help='Imprimir resultados en pantalla')

    args = parser.parse_args()

    # Validar que se proporcionó al menos un modelo
    if not args.model and not args.model_list:
        parser.error("Debe proporcionar --model o --model_list")

    # Determinar la lista de modelos a procesar
    if args.model_list:
        modelos = args.model_list
    else:
        modelos = [args.model]

    # Determinar la acción a realizar
    if args.output:
        # Escribir en archivo
        write_sim_time(args.output, Model_list=modelos)
    elif args.print:
        # Imprimir en pantalla (función actual)
        for mod in modelos:
            Model_sim_time(Model_name=mod)
    else:
        # Comportamiento por defecto (print)
        for mod in modelos:
            Model_sim_time(Model_name=mod)

if __name__ == "__main__":
    main()
