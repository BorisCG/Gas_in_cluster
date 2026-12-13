import os, sys
######################################################
#### Inicialization ####
from amuse.community.fi.interface import Fi   ### Hydrodynamics solver (gas)
from amuse.datamodel import particles
from amuse.units import nbody_system          ### nbody units
from amuse.ic import gasplummer, plummer

#### some tools ####
from amuse.units import units, generic_unit_system ### units
#from amuse.lab import write_set_to_file       ### writing snapshots
#from amuse.lab import read_set_from_file      ### reading snapshots
from amuse.io import write_set_to_file
from amuse.io import read_set_from_file

from amuse.lab import constants as cte        ### constants
import time                                   ### time
import numpy as np                            ### array management
import random



### setup_grid: int, int -> array, array, array, array, array, array
# 
def sort_files(path):
    contenido = os.listdir(path)
    
    # gas files
    gas_files = list(filter(lambda x: x[:4] == 'gas_', contenido))

    # stars files
    stars_files = list(filter(lambda x: x[:6] == 'stars_', contenido))
    
    return sorted(sorted(gas_files), key = len), sorted(sorted(stars_files), key = len)

def setup_grid(N, dim = 10):
    x,y = numpy.indices((N+1,N+1))
    x = dim*(x.flatten()-N/2.)/N
    y = dim*(y.flatten()-N/2.)/N
    z = 0.*x
    vx = 0.*x
    vy = 0.*x
    vz = 0.*x
    x = units.parsec(x)
    y = units.parsec(y)
    z = units.parsec(z)
    vx = units.kms(vx)
    vy = units.kms(vy)
    vz = units.kms(vz)
    return x, y, z, vx, vy, vz


G_val = cte.G.as_quantity_in(units.km**3*units.MSun**-1*units.s**-2)
g = G_val.value_in(units.m**3*units.MSun**-1*units.s**-2)

### Rad_sys: float -> float
# Given the total mass of the system, the funcion returns the
# plummer parameter (a)
def Rad_sys(M):
    alpha = pow(pow(10, 6.9)*(1|units.MSun)/M, 2./2.73)
    return (3*np.pi/16)*alpha*pow(128|units.km/units.s, -2)*G_val*M


class BridgeStarAndGasPlummerCode(object):
    """
    Calculates a cluster with stars and gas, using gadget2 code
    """

    def __init__(self,
            Total_mass,
            r_scale,
            Ngas=1000,
            gas_epsilon = 1.,
            seed=15, # seed for inicialization
            save_address = 'sim/'):

        if seed is not None:
            np.random.seed(seed)
        
        
        # gas properties
        self.gas_epsilon = gas_epsilon | units.RSun
        self.Ngas = Ngas
        
        # System properties
        self.last_snap = 0
        self.r_scale = r_scale | units.pc
        self.total_mass = Total_mass
        self.a_plummer = Rad_sys(self.total_mass).as_quantity_in(units.pc)
        print('###################################', flush=True)
        print('plummer_a: ' + str(self.a_plummer), flush=True)
        print('###################################', flush=True)
        print('', flush=True)
        self.converter = nbody_system.nbody_to_si(self.total_mass, self.r_scale) # cambio de rscale a a_plummer
        
        # Code properties
        self.save_path = save_address
        
        self.time = 0.0 | units.yr
        
        contenido = os.listdir(self.save_path)
        if not 'analysis' in contenido:
            os.mkdir(self.save_path + 'analysis')


    def setup(self, restart = False, mode = 'openmp', n_workers = 1):
        self.create_codes(mode, n_workers)

        if restart:
            self.restart()
        else:
            self.initialize_data()

        self.set_parameters()
        self.print_log()

    def create_codes(self, mode = 'openmp', n_workers = 1):
        self.gas_code = self.new_gas_code_sph(mode, n_workers)
        self.gas_code.initialize_code()
    
    def set_parameters(self):
        #--- Gravitational parameters
        #self.gas_code.parameters.set_eps2(self.eps_nb**2)       # smoothing parameter for gravity calculations
        #self.gas_code.parameters.set_sqrttstp(True)             # Square-root-timestep flag. True means: use sqrt(eps/acc) timestep criterion
        #self.gas_code.parameters.set_selfgrav(True)             # Self-gravity flag. False means: self-gravity is not used, only external potentials
        #self.gas_code.parameters.set_adaptive_eps(True)        # Adaptive-smoothing flag. True means: use of adaptive gravity smoothing for all particles
        self.gas_code.parameters.eps_is_h_flag = True           # Eps-is-h flag. True means: set gas particles gravitational epsilon to h (SPH smoothing length)
        #self.gas_code.parameters.set_tstepcrit(0.025)           # Square-root-timestep criterion constant (unitless,standard=1.)
        #self.gas_code.parameters.set_max_tbin(1048576)          # The maximum time bin (dtime*2**-max_tbin=minimum time step)
        #self.gas_code.parameters.set_targetnn(32)               # The target number of neighbour particles for variable gravitational eps
        #self.gas_code.parameters.set_epsgas(0.01 | nbody_system.length) # The gas gravitational smoothing epsilon

        #--- SPH parameters
        self.gas_code.parameters.timestep = 1.0 | nbody_system.time # timestep for system
        self.gas_code.parameters.radiation_flag = False         # Radiation flag
        self.gas_code.parameters.use_hydro_flag = True          # Hydrodynamics flag. True means: SPH hydro included
        #self.gas_code.parameters.set_usequad(False)             # Quadrupole-moments flag. True means: calculate and use quadrupole cell moments
        #self.gas_code.parameters.set_gdgop(True)                # Gadget-cell-opening flag. True means: use of Gadget cell opening criterion
        #self.gas_code.parameters.set_consph(True)               # Conservative-SPH flag. True means: use Springel & Hernquist conservative SPH form (currently the only option)
        self.gas_code.parameters.integrate_entropy_flag = False # Integrate-entropy flag. True means: integrate entropy, else: internal energy
        self.gas_code.parameters.isothermal_flag = False        # Isothermal flag. True means: isothermal gas (requires integrate_entropy_flag == False)
        #self.gas_code.parameters.set_nsmooth(50)                # The target number of SPH neighbours
        #self.gas_code.parameters.set_bh_tol(0.5)                # Opening angle, theta, for building the tree: between 0 and 1 (unitless, 0.5)
        #self.gas_code.parameters.set_gdgtol(0.005)              # Gadget-cell-openings criterion parameter  (unitless, .01)
        #self.gas_code.parameters.set_nn_tol(0.1)                # The fractional tolerance in nn_target (0.1)
        #self.gas_code.parameters.set_gamma(self.gamma)          # gas polytropic index (1.6666667)
        #self.gas_code.parameters.set_alpha(0.5)                 # SPH artificial viscosity alpha parameter (0.5)
        #self.gas_code.parameters.set_beta(1.0)                  # SPH artificial viscosity beta parameter (2*alpha=1.0)
        #self.gas_code.parameters.set_epssph(0.01)               # SPH artificial viscosity safety against divergence (0.01)
        #self.gas_code.parameters.set_courant(0.3)               # SPH courant condition parameter (0.3)
        #self.gas_code.parameters.set_nsmtol(0.1)                # fractional tolerance in number of SPH neighbours
        ####self.gas_code.set_directsum(True)

        #--- Other parameters
        self.gas_code.parameters.star_formation_flag = False    # Star-formation flag
        #self.gas_code.parameters.set_smoothinput(False)         # Smooth-input flag. True means: smooth input SPH properties
        self.gas_code.set_fi_data_directory(self.save_path) # Name of the Fi data directory
        return
    
    def new_gas_code_sph(self, mode = 'openmp', n_workers = 1):
        self.n_workers = n_workers
        result = Fi(self.converter, mode = mode, number_of_workers = n_workers)
        return result
        
    def restart(self):
        print('#----------------------------- #',flush=True)
        print('#  doing restart ...           #')
        print('#----------------------------- #',flush=True)
        
        gas_f, stars_f = sort_files(self.save_path)
        self.last_snap = len(gas_f) - 1
        gas_last = gas_f[self.last_snap]
        
        self.gas_particles = read_set_from_file(self.save_path + gas_last, format='hdf5', close_file=True)
        self.time = self.gas_particles.get_timestamp()
        #self.time = self.gas_particles.get_timestamp()
        ###--- Configuring particles and channels
        #self.all_part = particles.ParticlesSuperset([self.gas_particles,self.particles])
        
        #print(self.gas_particles.all_attributes())
        #print(self.particles.all_attributes())
        
        self.gas_code.gas_particles.add_particles(self.gas_particles)
        self.channel_from_sph_to_gas=self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph=self.gas_particles.new_channel_to(self.gas_code.gas_particles)
        self.channel_from_sph_to_gas.copy_attributes(['h_smooth','density'])
        
        #self.all_part = particles.ParticlesSuperset([self.gas_particles, self.particles])
        
        print('Channels done!', flush=True)
        
        

    def initialize_data(self):
        
        ###--- Configuring gas particles
        Gas_system = gasplummer.new_plummer_gas_model(self.Ngas, convert_nbody=self.converter)
        Gas_system.mass = self.total_mass/self.Ngas
        Gas_system.index = np.arange(len(Gas_system))
        Gas_system.move_to_center()
        Gas_system.type = 'gas'
        self.gas_particles = Gas_system
        
        write_set_to_file(Gas_system,self.save_path + 'gas_0', format='hdf5', timestamp= 0.0|units.yr, compression=True, 
                        compression_opts=7, close_file=True, overwrite_file = True)
        print('Gas done!', flush = True)
        
        
        ###--- Configuring particles and channels
        self.gas_code.gas_particles.add_particles(self.gas_particles)
        self.channel_from_sph_to_gas=self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph=self.gas_particles.new_channel_to(self.gas_code.gas_particles)
        self.channel_from_sph_to_gas.copy_attributes(['h_smooth','density'])
        print('Channels done!', flush=True)

    def stop(self):
        self.gas_code.stop()
        
    def get_parameters_sph(self):
        self.parameters_sph = {}
        for i in self.gas_code.parameters.__dir__():
            try:
                self.parameters_sph[i] = self.gas_code.parameters.get_parameter(i).value
            except:
                pass
        return
    
    def print_parameters(self):
        self.get_parameters_sph()
        print('', flush = True)
        print('----------  Parameters Fi  ----------', flush = True)
        print('', flush = True)
        for i in self.parameters_sph.keys():
            print(i + ': ', self.parameters_sph[i], flush = True)
        print('', flush = True)
        print('----------  +++++++++++++  ----------', flush = True)
        return


    def evolve_model(self, time_end, dt_output = 500 | units.yr, compression_level = 7):
        
        self.set_parameters()
        #self.gas_code.set_time_max(1e7 | units.yr)
        #self.gas_code.set_time_limit_cpu(10 | units.day)
        
        inicio = time.time() # tiempo de computo
        
        time_end_in_si = self.converter.to_si(time_end)
        time_end_in_generic = self.converter.to_generic(time_end).value_in(nbody_system.time)
        t_start = 0 | units.yr
        
        print('-------------------------', flush = True)
        print('final time nbody units: ', time_end_in_generic, flush = True)
        print('final time si units: ', time_end_in_si.in_(units.yr), flush = True)
        print('sph timestep: ', self.gas_code.parameters.timestep.in_(units.yr), flush = True)
        print('-------------------------', flush = True)
        print('', flush = True)
        
        while t_start + self.time < time_end_in_si:

            t_start += dt_output
            self.gas_code.evolve_model(t_start)
            
            self.last_snap +=1
                    
            write_set_to_file(self.gas_code.gas_particles, self.save_path + 'gas_' + str(self.last_snap), 
                             timestamp=t_start + self.time, format = 'hdf5', close_file=True, overwrite_file=True)
                    
            print("evolved to time (N-body units): ", self.converter.to_nbody(t_start + self.time),flush=True)
            print("evolved to time (yr): ", self.converter.to_si(t_start + self.time).value_in(units.yr),flush=True)
            print("Time passed: " + time.strftime('%H:%M:%S', time.gmtime(time.time() - inicio)) + " sec",flush=True)
            print('Timestep: ', self.gas_code.parameters.timestep.in_(units.yr), flush = True)
            print('')
            print('+----------------------------------------+')
            print('')
            

    def print_log(self):
        print('#####################################',flush=True)
        print('# --- System initialized ---',flush=True)
        print('#',flush=True)
        
        # System properties
        print('# Total mass system: ', self.gas_particles.total_mass().in_(units.MSun),flush=True)
        print('# Radius system: ', self.gas_particles.virial_radius().in_(units.pc), flush=True)
        print('# Path writting: ', self.save_path, flush=True)
        
        # Gas system
        print('#',flush=True)
        print('# ###------   Gas system   ------###',flush=True)
        print('# Total mass: ', self.gas_particles.total_mass().in_(units.MSun), flush=True)
        print('# Particles masses: ', np.unique(self.gas_particles.mass.value_in(units.MSun)), ' [MSun]', flush=True)
        print('# Ngas: ', len(self.gas_particles), flush=True)
        print('# Virial radius: ', self.gas_particles.virial_radius().in_(units.pc), flush=True)
        print('#', flush=True)

        # Code properties
        print('#',flush=True)
        print('# ###------   Code Properties   ------###',flush=True)
        print('# Code name: ', self.gas_code.model_name, flush=True)
        print('# Code mode: ', self.gas_code.mode, flush=True)
        print('# Number of workers', self.n_workers, flush = True)
        print('# Gamma: ', self.gas_code.parameters.gamma, flush=True)
        print('# Self gravity; ', self.gas_code.parameters.self_gravity_flag, flush=True)
        print('# Isothermal; ', self.gas_code.parameters.isothermal_flag, flush=True)
        #print('# Max. time; ', self.gas_code.parameters.time_max.value_in(units.yr), ' [yr]', flush=True)
        print('#', flush=True)
        print('#####################################',flush=True)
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
        

cluster = BridgeStarAndGasPlummerCode(Total_mass = 1e3 | units.MSun,
                                      r_scale=0.01,
                                      Ngas=10000,
                                      gas_epsilon = 10.,
                                      seed=15,
                                      save_address = '/home/bcuevas/Simulations/Fi/Model_K/test_3/')


cluster.setup(restart=True, mode = 'openmp', n_workers = 1)
cluster.print_parameters()

cluster.evolve_model(time_end = 1e6 | units.yr, dt_output = 1000 | units.yr, compression_level = 7)
