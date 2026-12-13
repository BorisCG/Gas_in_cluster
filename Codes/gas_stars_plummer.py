from amuse.ic import gasplummer, plummer
import numpy as np
from amuse.units import units
from amuse.io import write_set_to_file

def initialize_gas_stars_plummer(path, n_gas, n_stars, converter, gas_fraction, total_mass, r_stars):
    print('#', flush=True)
    print('#  Generation of gas and stars IC...', flush=True)

    ###--- Configuring gas particles
    gas_system = gasplummer.new_plummer_gas_model(n_gas, convert_nbody=converter, do_scale=True,
                                                  mass_cutoff=0.95535)
    gas_system.mass = (total_mass / n_gas) * gas_fraction
    gas_system.index = np.arange(len(gas_system))
    gas_system.move_to_center()
    gas_system.type = 'gas'

    write_set_to_file(gas_system, path + 'gas_0', format='hdf5', timestamp=0.0 | units.yr,
                      compression=True, compression_opts=7, close_file=True, overwrite_file=True)
    print('#  Gas done!', flush=True)

    ###--- Configuring stars particles
    stars_system = plummer.new_plummer_model(n_stars, convert_nbody=converter, do_scale=True,
                                             radius_cutoff=3.35, mass_cutoff=0.95535)
    stars_system.mass = (total_mass / n_stars) * (1 - gas_fraction)
    stars_system.radius = r_stars
    stars_system.index = np.arange(len(stars_system)) + len(gas_system) + 1
    stars_system.move_to_center()
    stars_system.type = 'star'

    write_set_to_file(stars_system, path + 'stars_0', format='hdf5', timestamp=0.0 | units.yr,
                      compression=True, compression_opts=7, close_file=True, overwrite_file=True)

    print('#  Stars done!', flush=True)
    print('#  ', flush=True)

    return gas_system, stars_system