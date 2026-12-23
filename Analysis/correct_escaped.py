from amuse.units import units, constants, nbody_system, quantities
from amuse.datamodel import Particles,particles
from amuse.io import read_set_from_file, write_set_to_file
import numpy as np

from snapshot.snapshot_reader import SnapshotReader as snap
from Analysis.tools.density_center import compute_density_center_with_velocity
import time
from multiprocessing import Pool, cpu_count
import os

import directories_dict as dd


# Configuración crítica para multiprocessing
os.environ['OMP_NUM_THREADS'] = '1'  # Desactiva paralelismo interno
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

def core_center_corevel(particles, k = 6):
    center, velocity = compute_density_center_with_velocity(particles.x.value_in(units.m),
                                                            particles.y.value_in(units.m),
                                                            particles.z.value_in(units.m),
                                                            particles.vx.value_in(units.m*units.s**-1),
                                                            particles.vy.value_in(units.m*units.s**-1),
                                                            particles.vz.value_in(units.m*units.s**-1),
                                                            particles.mass.value_in(units.kg),
                                                            k)

    center_in_units = particles.position[0]
    center_in_units[0] = center[0] | units.m
    center_in_units[1] = center[1] | units.m
    center_in_units[2] = center[2] | units.m

    velocity_in_units = particles.velocity[0]
    velocity_in_units[0] = velocity[0] | units.m*units.s**-1
    velocity_in_units[1] = velocity[1] | units.m*units.s**-1
    velocity_in_units[2] = velocity[2] | units.m*units.s**-1
    return center_in_units, velocity_in_units


def check_conserved(particles, r_esc, converter, gas):

    mask_ligated = particles.escaped == False
    bounded = particles[mask_ligated]

    if len(bounded) <= 3:
        return r_esc, False

    ### Out of box distance
    out_of_box_distance = max(bounded.virial_radius()*10, r_esc)

    # First, we check particles out of box
    core_cent, cm_velocity = core_center_corevel(bounded, k = 7)
    out_of_box = bounded[(bounded.position-core_cent).lengths()>=out_of_box_distance]

    if out_of_box.is_empty():
        return r_esc, False

    # Second, We look at the unbound particles
    pot_stars = (out_of_box.velocity.lengths()**2)*0
    for i, pout in enumerate(out_of_box):
        pot_stars[i] = particles.potential(1 | units.RSun**2)[particles.key == pout.key]
        if gas:
            pot_stars[i]+=pout.potent

    mask_unbound = 0.5*(out_of_box.velocity-cm_velocity).lengths()**2 > abs(pot_stars) # We have to check the potential
    unbound=out_of_box[mask_unbound]

    if unbound.is_empty():
        return r_esc, False

    # Third, select the unbound particles going outside
    escaping=unbound.select(lambda pos, vel: (pos-core_cent).dot(vel-cm_velocity) > quantities.zero, ["position", "velocity"])

    if escaping.is_empty():
        return r_esc, False

    else:
        nneighbours = particles.nearest_neighbour()
        count_escaped = 0
        for i in escaping:

            # Calculate potential and kinetic energy respect to nearest neighbour
            nn_i = nneighbours[particles.index == i.index]
            two_particles = Particles(particles=[i, nn_i])
            Epot_nneighbour = two_particles.potential_energy(1 | units.RSun**2)
            V2 = ((two_particles.velocity - two_particles.center_of_mass_velocity()).lengths()**2)
            Ekin = (((V2/2)*two_particles.mass)).sum()

            # Mark as escaped if has not near perturbers
            # Factor of 1%
            factor = abs(Epot_nneighbour / Ekin)
            if factor <= 0.01:
                count_escaped += 1
                i.escaped = True

        if count_escaped == 0:
            return r_esc, False
        
        else:
            return out_of_box_distance.in_(units.pc), True

def process_chunk(Snaps, init_index, end_index, gas):
    if init_index == 1:
        r_i = Snaps.get_stars_snapshot(0).virial_radius()*10
    else:
        stars_init = Snaps.get_stars_snapshot(init_index)
        try:
            r_i = max(stars_init[stars_init.escaped == False].virial_radius()*10, Snaps.get_stars_snapshot(0).virial_radius()*10)
        except:
            r_i = stars_init.virial_radius()*10

    for i in range(init_index, end_index):
        print(f'Doing stars {i}', flush = True)
        stars = Snaps.get_stars_snapshot(i)
        r_i, escaped = check_conserved(stars, r_i, Snaps.converter, gas)
        write_set_to_file(stars, Snaps.path + Snaps.stars_filenames[i], format='hdf5', timestamp=stars.get_timestamp(),
        compression=True, compression_opts=7, close_file=True, overwrite_file = True)
    
# Mueve la función wrapper fuera de la función principal
def process_wrapper(args):
    """Wrapper externo para evitar problemas de pickling"""
    Snaps, start, end, gas = args
    if True:
        # Calcula r_i inicial para este chunk
        if start == 1:
            r_i = Snaps.get_stars_snapshot(0).virial_radius()*10
        else:
            stars_init = Snaps.get_stars_snapshot(start)
            try:
                r_i = max(stars_init[stars_init.escaped == False].virial_radius()*10, Snaps.get_stars_snapshot(0).virial_radius()*10)
            except:
                r_i = stars_init.virial_radius()*10

        
        # Procesa el chunk
        for i in range(start, end):
            stars = Snaps.get_stars_snapshot(i)
            r_i, escaped = check_conserved(stars, r_i, Snaps.converter, gas)
            write_set_to_file(stars, Snaps.path + Snaps.stars_filenames[i],
                            format='hdf5', timestamp=stars.get_timestamp(),
                            compression=True, compression_opts=7, 
                            close_file=True, overwrite_file=True)
        print(f'Done particles {end}', flush = True)
        return (start, end, True)
    return

def correct_snapshots(Snaps, n_cores=None, chunk_size=10, gas = False, ind_ini = 1):
    """
    Versión corregida que soluciona el problema de pickling
    """
    # Configuración de paralelismo
    n_cores = n_cores or (cpu_count() - 1)
    n_cores = min(n_cores, cpu_count() - 1)
    
    print('=== Configuración de Paralelización ===')
    print(f'Ruta a archivos {Snaps.path}')
    print(f'Núcleos utilizados: {n_cores}')
    print(f'Tamaño de chunk: {chunk_size} snapshots')
    print(f'Total de snapshots: {len(Snaps.stars_filenames)}')
    print('--------------------------------------')
    
    # Preparar los argumentos para cada chunk
    total_snapshots = len(Snaps.stars_filenames)
    #chunks_args = []
    #
    #for start in range(ind_ini, total_snapshots, chunk_size):
    #    end = min(start + chunk_size, total_snapshots)
    #    chunks_args.append((Snaps, start, end, gas))
    
    #print(f'\nProcesando {len(chunks_args)} chunks...')
    
    # Configuración especial para serialización
    import copyreg
    import types
    def _pickle_method(m):
        if m.__self__ is None:
            return getattr, (m.__func__.__qualname__,)
        else:
            return getattr, (m.__self__.__class__, m.__func__.__name__)
    
    copyreg.pickle(types.MethodType, _pickle_method)
    
    # Procesamiento paralelo
    start_time = time.time()
    #with Pool(processes=n_cores) as pool:
    #    results = []
    #    for result in pool.imap_unordered(process_wrapper, chunks_args):
    #        results.append(result)
    process_chunk(Snaps, ind_ini, total_snapshots, gas)
    # Reporte de finalización
    return

def correct_snapshots_linear(Snaps, gas = False, ind_ini = 1, time_sim = None):

    if time_sim is None:
        time_sim = Snaps.get_stars_snapshot(-1).get_timestamp()
    
    N_end = Snaps.get_snapshot_index_at_time(target_time=time_sim)

    process_chunk(Snaps=Snaps, init_index=ind_ini, 
                  end_index=N_end, gas=gas)

mod_name = 'F'
Model, ICs = dd.get_model(Model_name = mod_name)
rscale = ICs['rscale']
mass = ICs['Mass']
stars_sample = 'stars_'
gas_sample = 'gas_'
#dir1 = Model['Bridge']['sim_20']
dir1 = Model['Ph4']['sim_1']

Snaps_ = snap(dir1, stars_sample, gas_sample, rscale, mass)
gas = False
ind_ini = 1
time_sim = 200000 | units.yr

print('-----------------------------------')
print('-----------------------------------')
print('')
print('Doing correction...')
print(f'Model {mod_name}')
print(f'r_scale {rscale}')
print(f'Mass {mass}')
print(f'Path {dir1}')

correct_snapshots_linear(Snaps = Snaps_, gas = gas, ind_ini = ind_ini, time_sim = time_sim)
