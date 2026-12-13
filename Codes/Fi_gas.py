from amuse.datamodel import Particles,particles
from amuse.units import units, constants, nbody_system, quantities, generic_unit_system

from amuse.community.fi.interface import Fi
from amuse.io import write_set_to_file, read_set_from_file

import os,time
import numpy as np


class NewGasCode:
    def __init__(self,
                 total_mass,
                 r_scale,
                 n_gas,
                 path_write,
                 restart=False,
                 gamma=6. / 5,
                 self_gravity=True,
                 isothermal=False):

        # System properties
        self.total_mass = total_mass  # Total mass of gas + stars
        self.r_scale = r_scale  # Scale parameter for system
        self.converter = nbody_system.nbody_to_si(self.total_mass, self.r_scale)
        self.restart = restart  # True for restart system
        self.path = path_write  # Path for writing (and reading) simulation files
        self.time_simulation = 0 | units.yr  # Time of simulation (epoche)
        self.mean_mwt = 2.23 | units.amu  # Mean molecular weight (assumes 75% mass in H and 25% mass in He_4)
        self.status = 'None'  # Status of the code: None, Restarted, Initialized

        # Gas
        self.n_gas = n_gas  # Gas number of particles
        self.gamma = gamma  # Ratio of specific heats (cp/cv)
        self.gas_self_gravity = self_gravity  # self gravity in gas code
        self.isothermal_flag = isothermal  # Isothermal gas flag

        # Register files
        os.makedirs(self.path + str('sim_data'), exist_ok=True)

        self.parameters_code = open(self.path + "sim_data/parameters_code.txt", "a")
        self.snapshot_info = open(self.path + "sim_data/snapshot_info.csv", "a")

        # Writing columns names in some files
        if self.snapshot_info.tell() == 0:
            self.snapshot_info.write('N_Snap,time_sph_yr,maximum_density_gas [g*cm^-3]' + '\n')
            self.snapshot_info.flush()

    def setup(self, mode_nbody='cpu', n_workers_nbody=8, gas_tstep=0):

        # initialize particles distribution (gas and stars)
        if self.restart:

            # Code for restarting from last snap
            print('#-----------------------------', flush=True)
            print('#  Restarting particles ...', flush=True)

            content = os.listdir(self.path)

            # gas files
            gas_files = list(filter(lambda x: x[:4] == 'gas_', content))
            self.last_snap = len(gas_files) - 1

            gas_f = sorted(sorted(gas_files), key=len)
            gas_last = gas_f[self.last_snap]

            self.gas_particles = read_set_from_file(self.path + gas_last, format='hdf5', close_file=True)
            self.n_gas = len(self.gas_particles)

            # Verify stars particles has radius, index
            if not hasattr(self.gas_particles, 'index'):
                self.gas_particles.index = np.arange(len(gas_files)) + 1

            try:
                self.time_simulation = self.gas_particles.get_timestamp()
                print(f'#  Timestamp from particles {self.time_simulation.in_(units.yr)}', flush=True)
            except Exception as e:
                print(f'#  Unexpected error: {type(e).__name__} - {e}. No timestamp in particles', flush=True)
                pass

            print('#  Particles restarted.', flush=True)


        else:
            print('#-----------------------------', flush=True)
            print('#  Initializing particles ...', flush=True)

            from amuse.ic import gasplummer
            self.gas_particles = gasplummer.new_plummer_gas_model(self.n_gas, self.converter)
            self.gas_particles.index = np.arange(len(self.gas_particles)) + 1
            self.last_snap = 0
            self.status = 'Initialized'
            print('#  Particles initialized.', flush=True)

        # initialize codes
        self.initialize_code()
        print('#  Codes initialized.', flush=True)

        # add particles
        self.gas_code.gas_particles.add_particles(self.gas_particles)

        # Print of properties
        self.set_parameters_sph()
        self.print_stats()

        # Create channels
        self.channel_from_sph_to_gas = self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph = self.gas_particles.new_channel_to(self.gas_code.gas_particles)
        self.channel_from_sph_to_gas.copy_attributes(['h_smooth','density'])

        print('#  Channels done!', flush=True)
        print('#', flush=True)
        print('#-----------------------------', flush=True)

    def initialize_code(self):
        self.gas_code = self.new_code_sph()
        self.gas_code.initialize_code()

    def new_code_sph(self):
        code_sph = Fi(self.converter, mode='openmp', redirection='none')
        return code_sph

    def set_parameters_sph(self):
        # --- Gravitational parameters
        # self.gas_code.parameters.set_eps2(self.eps_nb**2)       # smoothing parameter for gravity calculations
        # self.gas_code.parameters.set_sqrttstp(True)             # Square-root-timestep flag. True means: use sqrt(eps/acc) timestep criterion
        # self.gas_code.parameters.set_selfgrav(True)             # Self-gravity flag. False means: self-gravity is not used, only external potentials
        # self.gas_code.parameters.set_adaptive_eps(True)        # Adaptive-smoothing flag. True means: use of adaptive gravity smoothing for all particles
        self.gas_code.parameters.eps_is_h_flag = True  # Eps-is-h flag. True means: set gas particles gravitational epsilon to h (SPH smoothing length)
        # self.gas_code.parameters.set_tstepcrit(0.025)           # Square-root-timestep criterion constant (unitless,standard=1.)
        # self.gas_code.parameters.set_max_tbin(1048576)          # The maximum time bin (dtime*2**-max_tbin=minimum time step)
        # self.gas_code.parameters.set_targetnn(32)               # The target number of neighbour particles for variable gravitational eps
        # self.gas_code.parameters.set_epsgas(0.01 | nbody_system.length) # The gas gravitational smoothing epsilon

        # --- SPH parameters
        self.gas_code.parameters.timestep = 1.0 | nbody_system.time  # timestep for system
        self.gas_code.parameters.radiation_flag = False  # Radiation flag
        self.gas_code.parameters.use_hydro_flag = True  # Hydrodynamics flag. True means: SPH hydro included
        # self.gas_code.parameters.set_usequad(False)             # Quadrupole-moments flag. True means: calculate and use quadrupole cell moments
        # self.gas_code.parameters.set_gdgop(True)                # Gadget-cell-opening flag. True means: use of Gadget cell opening criterion
        # self.gas_code.parameters.set_consph(True)               # Conservative-SPH flag. True means: use Springel & Hernquist conservative SPH form (currently the only option)
        self.gas_code.parameters.integrate_entropy_flag = False  # Integrate-entropy flag. True means: integrate entropy, else: internal energy
        self.gas_code.parameters.isothermal_flag = False  # Isothermal flag. True means: isothermal gas (requires integrate_entropy_flag == False)
        # self.gas_code.parameters.set_nsmooth(50)                # The target number of SPH neighbours
        # self.gas_code.parameters.set_bh_tol(0.5)                # Opening angle, theta, for building the tree: between 0 and 1 (unitless, 0.5)
        # self.gas_code.parameters.set_gdgtol(0.005)              # Gadget-cell-openings criterion parameter  (unitless, .01)
        # self.gas_code.parameters.set_nn_tol(0.1)                # The fractional tolerance in nn_target (0.1)
        # self.gas_code.parameters.set_gamma(self.gamma)          # gas polytropic index (1.6666667)
        # self.gas_code.parameters.set_alpha(0.5)                 # SPH artificial viscosity alpha parameter (0.5)
        # self.gas_code.parameters.set_beta(1.0)                  # SPH artificial viscosity beta parameter (2*alpha=1.0)
        # self.gas_code.parameters.set_epssph(0.01)               # SPH artificial viscosity safety against divergence (0.01)
        # self.gas_code.parameters.set_courant(0.3)               # SPH courant condition parameter (0.3)
        # self.gas_code.parameters.set_nsmtol(0.1)                # fractional tolerance in number of SPH neighbours
        ####self.gas_code.set_directsum(True)

        # --- Other parameters
        self.gas_code.parameters.star_formation_flag = False  # Star-formation flag
        # self.gas_code.parameters.set_smoothinput(False)         # Smooth-input flag. True means: smooth input SPH properties
        self.gas_code.set_fi_data_directory(self.path)  # Name of the Fi data directory

        return

    # Function for writing parameters of sph code
    def print_parameters_sph(self):

        self.parameters_code.write('' + "\n");
        self.parameters_code.flush()
        self.parameters_code.write('----------  Parameters Fi  ----------' + "\n");
        self.parameters_code.flush()
        self.parameters_code.write('' + "\n");
        self.parameters_code.flush()
        for i in self.gas_code.parameters.__dir__():
            try:
                self.parameters_code.write(i + ': ' + str(self.gas_code.parameters.get_parameter(i).value) + "\n");
                self.parameters_code.flush()
            except:
                self.parameters_code.write(i + "\n");
                self.parameters_code.flush()
        self.parameters_code.write('----------  +++++++++++++  ----------' + "\n");
        self.parameters_code.flush()
        print('#  Parameters of sph code written', flush=True)
        return

    def print_stats(self):

        print('#####################################', flush=True)
        print('# --- System initialized ---', flush=True)
        print('#', flush=True)
        print('# Model status:', self.status, flush=True)

        # Gas system
        print('#', flush=True)
        print('# ###------   Gas system   ------###', flush=True)
        print('# Total mass: ', self.gas_code.gas_particles.total_mass().in_(units.MSun), flush=True)
        print('# Particles masses: ', np.unique(self.gas_code.gas_particles.mass.value_in(units.MSun)), ' [MSun]',
              flush=True)
        print('# Number of gas particles: ', len(self.gas_code.gas_particles), flush=True)
        print('# Virial radius: ', self.gas_code.gas_particles.virial_radius().in_(units.pc), flush=True)
        print('#', flush=True)
        print('# Code name: ', self.gas_code.model_name, flush=True)
        print('# Code mode: ', self.gas_code.mode, flush=True)
        print('# Gamma: ', self.gas_code.parameters.gamma, flush=True)
        print('# Self gravity flag: ', self.gas_code.parameters.self_gravity_flag, flush=True)
        print('# Isothermal flag: ', self.gas_code.parameters.isothermal_flag, flush=True)
        print('# Initial timestep: ', self.gas_code.parameters.timestep.value_in(units.yr), ' [yr]', flush=True)

        Ep, Ek, Et = (self.gas_code.gas_particles.potential_energy(0 | units.RSun ** 2),
                      self.gas_code.gas_particles.kinetic_energy(),
                      self.gas_code.gas_particles.thermal_energy())
        ET = Ep + Ek + Et

        print(f'# Potential energy: {Ep} | {round(abs(Ep / ET), 2)}')
        print(f'# Kinetic energy:    {Ek} | {round(abs(Ek / ET), 2)}')
        print(f'# Thermal energy:    {Et} | {round(abs(Et / ET), 2)}')
        print(f'# K+T energy:    {Ek + Et} | {round(abs((Ek + Et) / ET), 2)}')

        print('# Sim time=', self.time_simulation.value_in(units.yr), ' [yr]', flush=True)
        print('#', flush=True)
        print('#####################################', flush=True)

        return

    def restart_codes(self, t_now):

        write_set_to_file(self.gas_particles, self.path + 'restart_gas', format='hdf5', timestamp=t_now,
                          compression=True, compression_opts=7, close_file=True, overwrite_file=True)

        ### Stopping the codes
        print('(Rs) Stopping codes...', flush=True)

        self.gas_code.stop()

        ### Initializing code
        print('(Rs) Initializing codes and adding particles, channels...', flush=True)
        self.initialize_code()
        self.set_parameters_sph()

        # add particles and create channels
        self.gas_code.gas_particles.add_particles(self.gas_particles)
        self.channel_from_sph_to_gas = self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph = self.gas_particles.new_channel_to(self.gas_code.gas_particles)

        print('(Rs) System reinitialized. Time simulation: ', t_now.in_(units.yr), flush=True)
        print('', flush=True)
        return

    def evolve_model(self, t_end=1e4 | units.yr, dt_snapshot=1 | nbody_system.time,
                     compression_level=7, max_iter=500):

        # #-# Print some important info before began the simulation

        # --- Relaxation timescale
        R_cluster = self.r_scale * 2
        t_cross = (R_cluster ** 3 / (constants.G * self.total_mass)).sqrt()
        t_relax = 0.1 * self.n_gas * t_cross / np.log(self.n_gas)
        self.set_parameters_sph()

        self.print_parameters_sph()
        dt_snapshot = self.converter.to_si(dt_snapshot).in_(units.yr)
        
        print('', flush=True)
        print('', flush=True)
        print('|-|----------- Simulation started -----------|-|', flush=True)
        print('|-|', flush=True)
        print('|-| Initial time: ', self.time_simulation.in_(units.yr), flush=True)
        print('|-| End time: ', self.converter.to_si(t_end).in_(units.yr), flush=True)
        print('|-| dt snapshot: ', self.converter.to_si(dt_snapshot).in_(units.yr), flush=True)
        print('|-| Relaxation timescale: ', t_relax.in_(units.yr), flush=True)
        print('|-| Max. iterations before restart:', max_iter, flush=True)
        print('|-|', flush=True)
        print('|-|------------------------------------------|-|', flush=True)

        # #-# Declaration of some important parameters during the simulation

        # --- Time parameters
        #dt_snapshot = 1000 | units.yr #self.converter.to_si(dt_snapshot).in_(units.yr)
        initial_time = time.time()  # used for checking time after each loop
        t_now = 0 | units.yr  # time during simulation
        t_start = self.time_simulation  # actual simulation time (usefully if system is restarted)
        t_evolve = 0 | units.yr  # Time for the next snapshot

        # --- Some other parameters
        #iterations = 0  # Variable for checking restart, by comparing with max_iter.

        # #-# Main loop and start of simulation
        while t_start + t_now < t_end:

            # Next writing time
            t_evolve += dt_snapshot

            actions = 'Actions during loop:'

            # ---- Check if iterations reach max iterations.
            #if iterations >= max_iter:
            #    actions += ' codes rest |'
            #    t_evolve -= self.gas_code.model_time
            #    self.time_simulation = t_start + t_now
            #    self.restart_codes(t_now=self.time_simulation)
            #    t_now = 0 | units.yr  # time during simulation
            #    t_start = self.time_simulation  # actual simulation time
            #    iterations = 0

            if os.path.exists('STOP'):
                print('Manual stop of the simulation...', flush=True);
                break

            # ---- evolve the model
            self.gas_code.evolve_model(t_evolve)
            self.channel_from_sph_to_gas.copy()
            self.time_simulation = self.gas_code.model_time + t_start

            # Print some statistics
            self.last_snap += 1
            self.channel_from_sph_to_gas.copy()
            self.snapshot_info.write(','.join(map(str, [self.last_snap,
                                                        (self.gas_code.model_time + t_start).value_in(units.yr),
                                                        self.gas_particles.density.max().value_in(units.g / units.cm ** 3)])) + '\n');
            self.snapshot_info.flush()

            # Write files
            if self.gas_code.model_time > t_now:
                write_set_to_file(self.gas_particles, self.path + 'gas_' + str(self.last_snap), format='hdf5',
                                  timestamp=self.gas_code.model_time + t_start,
                                  compression=True, compression_opts=compression_level, close_file=True, overwrite_file=True)
                actions += ' writing snap |'

            t_now = self.gas_code.model_time

            # ---- Finally we print important info
            print(actions, flush=True)
            print(f'Times Code SPH: {(self.gas_code.model_time + t_start).in_(units.yr)}', flush=True)
            print(f'Snapshot number: {str(self.last_snap)}', flush=True)
            print('Time passed: ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - initial_time)), flush=True)
            print('--------------------- Step  finished ---------------------', flush=True)
            print('', flush=True)
            #iterations += 1

        self.gas_code.stop()
        return


###############################################################################################################################
######################################################## Main function ########################################################
# _____________________________________________________________________________________________________________________________#
def main(total_mass, r_scale, n_gas, path_write, restart=True, gamma=6. / 5, t_end=5e5 | units.yr,
         max_iter=200, seed=2025, dt_snapshot=1 | nbody_system.time):
    print('Random seed: ', seed, flush=True)
    np.random.seed(seed)

    code = NewGasCode(total_mass, r_scale, n_gas, path_write, restart=restart, gamma=gamma, self_gravity=True,
                      isothermal=False)

    code.setup()

    code.evolve_model(t_end=t_end, compression_level=7, max_iter=max_iter, dt_snapshot=dt_snapshot)


###The function which defines the options....---------------------------------------------------------------------------------------
def new_option_parser():
    from amuse.units.optparse import OptionParser
    result = OptionParser()

    # Configurations
    result.add_option("--path",
                      dest="path_write", type="str", default='',
                      help="Path for writing snapshots and info [%default]")
    result.add_option("--Restart",
                      dest="restart", type="int", default=0,
                      help="Restart simulation from last snapshot [%default = False]")
    result.add_option("--iter_restart",
                      dest="max_iter", type="int", default=200,
                      help="Maximum number of k-d-k iterations before restart [%default]")
    result.add_option("--random_seed",
                      dest="seed", type="int", default=2025,
                      help="Seed for initializing random state [%default]")

    # System properties
    result.add_option("--Mtot", unit=units.MSun,
                      dest="total_mass", type="float", default=1.e5 | units.MSun,
                      help="Total mass (gas + stars) [%default]")
    result.add_option("--rscale", unit=units.pc,
                      dest="r_scale", type="float", default=1. | units.pc,
                      help="radius scale of the system (~r_vir) [%default]")
    result.add_option("--tend", unit=units.Myr,
                      dest="t_end", type="float", default=1. | units.Myr,
                      help="End time [%default]")
    result.add_option("--dt_snap", unit=nbody_system.time,
                      dest="dt_snapshot", type="float", default=1. | nbody_system.time,
                      help="Timestep snapshot writing [%default]")

    # Sph properties
    result.add_option("--Ngas",
                      dest="n_gas", type="int", default=10000,
                      help="Number of sph particles [%default]")
    result.add_option("--gamma",
                      dest="gamma", type="float", default=5. / 3,
                      help="Gas polytropic index [%default]")
    return result


if __name__ == "__main__":
    print('#########  STARTING AMUSE SIMULATION  ##############')
    o, arguments = new_option_parser().parse_args()
    main(**o.__dict__)
