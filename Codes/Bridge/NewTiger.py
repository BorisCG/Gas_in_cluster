# Script to model protostars embedded in gas cloud with a plummer density profile (for both gas and protostars).
# Collisions are treated using the sticky sphere approximation, with mass and linear momentum conservation.
# Ejections are included by comparing potential and kinetic energy once a star is beyond 20 times the initial virial radius of the cloud.

###--- Libraries to be used ---###
import sys
sys.path.append('/home/bcuevas/')

from Codes.Gravity import Gravity
from Codes.gas_stars_plummer import initialize_gas_stars_plummer
import Bridge

from amuse.datamodel import Particles,particles
from amuse.units import units, constants, nbody_system, quantities, generic_unit_system

from amuse.community.ph4.interface import ph4
from amuse.community.fi.interface import Fi
from amuse.io import write_set_to_file, read_set_from_file

import os,time
import numpy as np
from pandas import read_csv
from scipy.spatial import cKDTree

# Truncate function
def truncate(num, decimals=4):
    factor = 10 ** decimals
    return int(num * factor) / factor

def adjust_timestep(dt_ini,dt_wanted):
    exps=-np.arange(30)
    x=exps[np.where( 0.5*dt_wanted/dt_ini -2.**exps >= 0 )][0]
    dt_new=dt_ini*(2.**x)
    return dt_new

def n_nearest_distance_fast(x, y, z, k=7):
    """
    Versión optimizada con cKDTree - mucho más rápida
    """
    # Crear array de posiciones [N, 3]
    positions = np.column_stack([x, y, z])

    # Construir KDTree
    tree = cKDTree(positions)

    # Consultar k+1 vecinos más cercanos (incluyéndose a sí mismo)
    distances, _ = tree.query(positions, k=k + 1)

    # La distancia a sí misma es siempre 0 (primera columna)
    # Tomar la k-ésima distancia real (columna k)
    n_distances = distances[:, k]

    return n_distances

def core_center_vel(x, y, z, vx, vy, vz, mass, k=6):
    
    n_nneighbour_distance = n_nearest_distance_fast(x, y, z, k=k)
    core_center = np.array([0., 0., 0.])
    core_vel = np.array([0., 0., 0.])
    r3_inv = 1 / (n_nneighbour_distance ** 3)

    core_center[0] = (x*r3_inv).sum() / r3_inv.sum()
    core_center[1] = (y*r3_inv).sum() / r3_inv.sum()
    core_center[2] = (z*r3_inv).sum() / r3_inv.sum()
    
    core_vel[0] = (vx*mass*r3_inv).sum() / (mass*r3_inv).sum()
    core_vel[1] = (vy*mass*r3_inv).sum() / (mass*r3_inv).sum()
    core_vel[2] = (vz*mass*r3_inv).sum() / (mass*r3_inv).sum()
    return core_center, core_vel

def core_center_corevel(particles, k = 6):
    center, velocity = core_center_vel(particles.x.value_in(units.m), 
                                       particles.y.value_in(units.m), 
                                       particles.z.value_in(units.m), 
                                       particles.vx.value_in(units.m*units.s**-1),
                                       particles.vy.value_in(units.m*units.s**-1),
                                       particles.vz.value_in(units.m*units.s**-1),
                                       particles.mass.value_in(units.kg),
                                       k=k)

    center_in_units = particles.position[0]
    center_in_units[0] = center[0] | units.m
    center_in_units[1] = center[1] | units.m
    center_in_units[2] = center[2] | units.m

    velocity_in_units = particles.velocity[0]
    velocity_in_units[0] = velocity[0] | units.m*units.s**-1
    velocity_in_units[1] = velocity[1] | units.m*units.s**-1
    velocity_in_units[2] = velocity[2] | units.m*units.s**-1
    return center_in_units, velocity_in_units

###############################################################################################################################
######################################################### Super Class #########################################################
#_____________________________________________________________________________________________________________________________#

class NewBridgeGasStars:
    def __init__(self,
                 total_mass,
                 r_scale,
                 gas_fraction,
                 n_gas,
                 n_stars,
                 path_write,
                 restart = False,
                 gamma = 6./5,
                 eps_nb = 5 | units.AU,
                 self_gravity = True,
                 isothermal = False,
                 r_stars =1. | units.RSun,
                 mode = 'gpu',
                 f_coup = 1.0):
        
        # System properties
        self.total_mass = total_mass           # Total mass of gas + stars
        self.r_scale = r_scale                 # Scale parameter for system
        self.converter = nbody_system.nbody_to_si(self.total_mass, self.r_scale)
        self.restart = restart                 # True for restart system
        self.f_coup = f_coup                   # Factor for calculating minimum coupling timestep
        self.path = path_write                 # Path for writing (and reading) simulation files
        self.time_simulation = 0 | units.yr    # Time of simulation (epoche)
        self.mode = mode                       # Mode for Bridge ('cpu' or 'gpu')
        self.mean_mwt = 2.23 | units.amu       # Mean molecular weight (assumes 75% mass in H and 25% mass in He_4)
        self.eps_nb = eps_nb                   # Smoothing length for the Nbody-SPH coupling
        self.status = 'None'                   # Status of the code: None, Restarted, Initialized
        
        # Gas
        self.n_gas = n_gas                     # Gas number of particles
        self.gas_fraction = gas_fraction       # Fraction of mass in gas
        self.gamma = gamma                     # Ratio of specific heats (cp/cv)
        self.gas_self_gravity = self_gravity   # self gravity in gas code
        self.isothermal_flag = isothermal      # Isothermal gas flag
        
        # Stars
        self.n_stars = n_stars                      # Stars number of particles
        self.stars_fraction = 1 - self.gas_fraction # Fraction of mass in stars
        self.r_stars = r_stars                      # Initial stars radius
        
        # Register files
        os.makedirs(self.path + str('sim_data'), exist_ok=True)
        
        self.adaptive_timestep = open(self.path + "sim_data/adaptive_tstep.csv", "a")
        self.synchronization = open(self.path + "sim_data/synchronization.csv", "a")
        self.escaping_info = open(self.path + "sim_data/escaping_info.csv", "a")
        self.snapshot_info = open(self.path + "sim_data/snapshot_info.csv", "a")
        self.kdk_info = open(self.path + "sim_data/kdk_info.csv", "a")
        self.parameters_codes = open(self.path + "sim_data/parameters_codes.txt", "a")

        # Writing columns names in some files
        if self.snapshot_info.tell() == 0:
            self.snapshot_info.write('N_Snap,time_sph_yr,time_nbody_yr,maximum_density_gas [g*cm^-3]' + '\n')
            self.snapshot_info.flush()

        if self.adaptive_timestep.tell() == 0:
            self.adaptive_timestep.write(
                'N_Snap,Gas_tstep_yr,min_stars_tstep_yr,max_stars_tstep_yr,tff_gas_yr,dt_coup_yr,time_sim_yr' + '\n')
            self.adaptive_timestep.flush()

        if self.kdk_info.tell() == 0:
            self.kdk_info.write('N_Snap,t_kick_s,t_drift_s,t_copy_s,t_loop_s,In_sync,time_sim_yr' + '\n')
            self.kdk_info.flush()

        if self.synchronization.tell() == 0:
            self.synchronization.write(
                'N_snap,time_sim_yr,t_nbody_ini_yr,t_sph_ini_yr,t_nbody_fin_yr,t_sph_fin_yr,Sync_bool' + '\n')
            self.synchronization.flush()

        if self.escaping_info.tell() == 0:
            self.escaping_info.write(
                'N_snap,time_sim_yr,desc_pc,Index,mass_MSun,x_pc,y_pc,z_pc,vx [m/s],vy [m/s],vz [m/s],radius_RSun,Epot [m**2*s**-2],Ek [m**2*s**-2]' + '\n')
            self.escaping_info.flush()
    
    def setup(self, mode_nbody = 'cpu', n_workers_nbody = 8, gas_tstep = 0):
        
        # initialize particles distribution (gas and stars)
        if self.restart:
            
            # Code for restarting from last snap
            print('#-----------------------------',flush=True)
            print('#  Restarting particles ...', flush=True)
        
            content = os.listdir(self.path)
            
            # gas and stars files
            gas_files = list(filter(lambda x: x[:4] == 'gas_', content))
            stars_files = list(filter(lambda x: x[:6] == 'stars_', content))
            self.last_snap = min(len(gas_files) - 1, len(stars_files) - 1)
            
            gas_f, stars_f = sorted(sorted(gas_files), key = len), sorted(sorted(stars_files), key = len)
            gas_last = gas_f[self.last_snap]
            stars_last = stars_f[self.last_snap]
            self.last_snap = int(gas_last[4:])
        
            self.gas_particles = read_set_from_file(self.path + gas_last, format='hdf5', close_file=True)
            self.particles = read_set_from_file(self.path + stars_last, format='hdf5', close_file=True)
            self.gas_fraction = self.gas_particles.total_mass()/self.particles.total_mass()
            
            # Verify stars particles has radius, index
            assert hasattr(self.particles, 'radius'), '#  Particle radius is not defined'
            assert hasattr(self.particles, 'index'), '#  Particle index is not defined'
            assert hasattr(self.gas_particles, 'index'), '#  Sph particle index is not defined'
            self.all_parts = particles.ParticlesSuperset([self.gas_particles, self.particles])

            try:
                self.time_simulation = self.particles.get_timestamp()
                print(f'#  Timestep from particles {self.time_simulation.in_(units.yr)}', flush=True)
            except Exception as e:
                print(f'#  Unexpected error: {type(e).__name__} - {e}. No timestep in particles', flush=True)
                pass

            print('#  Particles restarted.', flush=True)
                
        
        else:
            print('#-----------------------------', flush=True)
            print('#  Initializing particles ...', flush=True)
            gas_system, stars_system = initialize_gas_stars_plummer(path = self.path, n_gas = self.n_gas, n_stars = self.n_stars,
                                                                    converter = self.converter, gas_fraction = self.gas_fraction,
                                                                    total_mass = self.total_mass, r_stars = self.r_stars)
            self.particles = stars_system
            self.gas_particles = gas_system
            self.last_snap = 0
            self.status = 'Initialized'
            self.all_parts = particles.ParticlesSuperset([self.gas_particles, self.particles])
            print('#  Particles initialized.', flush=True)
        
        # initialize codes
        self.initialize_codes(mode_nbody = mode_nbody, n_workers_nbody = n_workers_nbody,
                              gas_tstep = gas_tstep)
        print('#  Codes initialized.', flush=True)
        
        # add particles and create channels
        self.gas_code.gas_particles.add_particles(self.gas_particles) 
        self.channel_from_sph_to_gas=self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph=self.gas_particles.new_channel_to(self.gas_code.gas_particles)
        self.channel_from_sph_to_gas.copy_attributes(['x', 'y', 'z', 'vx', 'vy', 'vz', 'mass', 'h_smooth','density','pressure','du_dt', 'rho'])

        self.channel_from_proto_stars_to_gravity=self.particles.new_channel_to(self.stars_code.particles)
        self.channel_from_proto_stars_to_local = self.particles.new_channel_to(self.stars_code.local_bodies)
        self.channel_from_gravity_to_proto_stars=self.stars_code.particles.new_channel_to(self.particles)
        self.channel_from_gravity_to_proto_stars.copy_all_attributes()
        print('#  Channels done!', flush=True)
        print('#', flush=True)
        print('#-----------------------------', flush=True)
        
        # Print of properties
        self.set_parameters_sph()
        self.print_stats()
    
    def initialize_codes(self, mode_nbody = 'cpu', n_workers_nbody = 1, gas_tstep = 0):
        
        self.new_code_gravity(mode = mode_nbody, n_workers = n_workers_nbody)
        self.gas_code = self.new_code_sph(gas_tstep = gas_tstep)
        return
    
    def new_code_gravity(self, mode = 'cpu', n_workers = 1):

        # --- Creating code
        if mode == 'gpu':
            nbody_code = ph4(self.converter, mode=mode, redirection='none', verbose=False)
            n_workers = 1
        else:
            nbody_code = ph4(self.converter, mode=mode, number_of_workers=n_workers, redirection='none',
                             verbose=False)

        # --- Code setup
        nbody_code.initialize_code()
        nbody_code.parameters.epsilon_squared = (0.05 | units.RSun) ** 2
        nbody_code.parameters.force_sync = True
        nbody_code.parameters.timestep_parameter = 0.01

        self.stars_code = Gravity(gravity_code=nbody_code, bodies=self.particles, t_start=self.time_simulation,
                                  path=self.path)
        self.n_workers_nbody = n_workers
        
    def new_code_sph(self, gas_tstep = 0):
        code_sph = Fi(self.converter,mode='openmp',redirection='none')
        code_sph.initialize_code()
        if gas_tstep > 0:
            code_sph.parameters.timestep=code_sph.parameters.timestep/(2.**gas_tstep)
        self.dt_ini_gas = code_sph.parameters.timestep
        self.n_workers_sph = 1
        return code_sph
        
    
    def set_parameters_sph(self):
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
        self.gas_code.set_fi_data_directory(self.path) # Name of the Fi data directory
        
        return
    
    # Function for writing parameters of sph code
    def print_parameters_sph(self):
    
        self.parameters_codes.write(''+"\n");self.parameters_codes.flush()
        self.parameters_codes.write('----------  Parameters Fi  ----------'+"\n");self.parameters_codes.flush()
        self.parameters_codes.write(''+"\n");self.parameters_codes.flush()
        for i in self.gas_code.parameters.__dir__():
            try:
                self.parameters_codes.write(i + ': '+ str(self.gas_code.parameters.get_parameter(i).value) + "\n");self.parameters_codes.flush()
            except:
                self.parameters_codes.write(i + "\n");self.parameters_codes.flush()
        self.parameters_codes.write('----------  +++++++++++++  ----------'+"\n");self.parameters_codes.flush()
        print('#  Parameters of sph code written', flush = True)
        return
    
    # Function for writing parameters of nbody code
    def print_parameters_nbody(self):
    
        self.parameters_codes.write(''+"\n");self.parameters_codes.flush()
        self.parameters_codes.write('----------  Parameters Ph4  ----------'+"\n");self.parameters_codes.flush()
        self.parameters_codes.write(''+"\n");self.parameters_codes.flush()
        for i in self.stars_code.parameters.__dir__():
            try:
                self.parameters_codes.write(i + ': '+ str(self.stars_code.parameters.get_parameter(i).value) + "\n");self.parameters_codes.flush()
            except:
                self.parameters_codes.write(i + "\n");self.parameters_codes.flush()
        self.parameters_codes.write('----------  +++++++++++++  ----------'+"\n");self.parameters_codes.flush()
        print('#  Parameters of nbody code written', flush = True)
        return
        
    def print_stats(self):
    
        print('#####################################',flush=True)
        
        #######################',flush=True)
        print('# --- System initialized ---',flush=True)
        print('#',flush=True)
        print('# Model status:', self.status,flush=True)
    
        # System properties
        print('# Total mass system: ', (self.stars_code.particles.total_mass() + self.gas_code.gas_particles.total_mass()).in_(units.MSun), flush=True)
        print('# Radius system: ', self.all_parts.virial_radius().in_(units.pc), flush=True)
        print('# Path writing: ', self.path, flush=True)
        print('# Bridge kick mode: ', self.mode, flush=True)
    
        # Stars system
        print('#',flush=True)
        print('# ###------   Stars system   ------###',flush=True)
        print('# Total mass: ', self.stars_code.particles.total_mass().in_(units.MSun), flush=True)
        print('# Particles masses: ', np.unique(self.stars_code.particles.mass.value_in(units.MSun)), ' [MSun]', flush=True)
        print('# Particles radius:', np.unique(self.stars_code.particles.radius.value_in(units.RSun)), ' [RSun]', flush=True)
        print('# Number of stars particles: ', len(self.stars_code.particles), flush=True)
        print('# Virial radius: ', self.stars_code.particles.virial_radius().in_(units.pc), flush=True)
        print('#', flush=True)
        print('# Code name: ', self.stars_code.code.model_name, flush=True)
        print('# Code mode: ', self.stars_code.code._options['mode'], flush=True)
        print('# Number of workers', self.n_workers_nbody, flush = True)
        print('# Initial timesteps: ', np.unique(self.stars_code.particles.timestep.value_in(units.yr)), '[yr]', flush=True)
        print('# Epsilon squared: ', self.stars_code.code.parameters.epsilon_squared.in_(units.RSun**2), flush=True)
        
        if self.restart:
            try:
                print('# Sim time=',self.stars_code.particles.get_timestamp().in_(units.yr), flush=True)
            except:
                print('# Sim time=',self.time_simulation.in_(units.yr), flush=True)
    
        # Gas system
        print('#',flush=True)
        print('# ###------   Gas system   ------###',flush=True)
        print('# Total mass: ', self.gas_code.gas_particles.total_mass().in_(units.MSun),flush=True)
        print('# Initial gas fraction: ', self.gas_fraction, flush=True)
        print('# Particles masses: ', np.unique(self.gas_code.gas_particles.mass.value_in(units.MSun)), ' [MSun]', flush=True)
        print('# Number of gas particles: ', len(self.gas_code.gas_particles), flush=True)
        print('# Virial radius: ', self.gas_code.gas_particles.virial_radius().in_(units.pc), flush=True)
        print('#', flush=True)
        print('# Code name: ', self.gas_code.model_name, flush=True)
        print('# Code mode: ', self.gas_code.mode, flush=True)
        print('# Number of workers', self.n_workers_sph, flush = True)
        print('# Gamma: ', self.gas_code.parameters.gamma, flush=True)
        print('# Self gravity flag: ', self.gas_code.parameters.self_gravity_flag, flush=True)
        print('# Isothermal flag: ', self.gas_code.parameters.isothermal_flag, flush=True)
        print('# Initial timestep: ', self.gas_code.parameters.timestep.value_in(units.yr), ' [yr]', flush=True)
        
        if self.restart:
            try:
                print('# Sim time=',self.gas_code.gas_particles.get_timestamp().value_in(units.yr), ' [yr]', flush=True)
            except:
                print('# Sim time=',self.time_simulation.value_in(units.yr), ' [yr]', flush=True)
        print('#', flush=True)
        print('#####################################',flush=True)
        
        return
    
    def sync_codes(self, t_start):

        print('',flush=True)
        print('(Syn) Resynchronizing codes',flush=True)
        reinitialize = False
        
        #---------- First step: Drift the code that is behind
        t_ini_nbody = self.stars_code.model_time
        t_ini_sph = self.gas_code.model_time
        time_dif = abs(self.stars_code.model_time - self.gas_code.model_time) # The time difference between the codes....
        final_kick = True
        dt_sph=self.gas_code.parameters.timestep

        # Case 1: SPH code behind Nbody code
        if self.stars_code.model_time > self.gas_code.model_time:

            print('(Syn) The SPH code is behind the Nbody code!  T_SPH : ', (t_start + self.gas_code.model_time).in_(units.yr), ' | T_Nbody',
                  (t_start + self.stars_code.model_time.in_(units.yr)), flush=True)
            
            count=0
            while dt_sph*(2.**(-count)) > 0.5*time_dif and count<10:count+=1
            self.gas_code.parameters.timestep=dt_sph*(2.**(-count))   # modification of the sph timestep      
            self.gas_code.evolve_model(self.gas_code.model_time+max(time_dif, dt_sph*(2.**(-count))))  # Drift for one step        
            self.gas_code.parameters.timestep=dt_sph
            self.channel_from_sph_to_gas.copy()
            
            #  Do the final kick for a half-step
            self.gas_particles,self.particles = Bridge.kick_particles(self.gas_particles,self.particles,self.eps_nb,
                                                                      0.5*dt_sph,self.converter,'both',mode=self.mode);final_kick = False

            self.channel_from_proto_stars_to_gravity.copy_attributes(['vx','vy','vz'])
            self.channel_from_proto_stars_to_local.copy_attributes(['vx','vy','vz'])
            self.channel_from_gas_to_sph.copy_attributes(['vx','vy','vz'])

            if abs(self.stars_code.model_time-self.gas_code.model_time) > (0.|units.yr): 
                print('(Syn) CODES were not Synchronized!',flush=True)
                self.synchronization.write(','.join(map(str, [self.last_snap,
                                                              self.time_simulation.value_in(units.yr),
                                                              t_ini_nbody.value_in(units.yr),
                                                              t_ini_sph.value_in(units.yr),
                                                              self.stars_code.model_time.value_in(units.yr),
                                                              self.gas_code.model_time.value_in(units.yr),
                                                              False])) + '\n');self.synchronization.flush()
                t_ini_nbody = self.stars_code.model_time
                t_ini_sph = self.gas_code.model_time

        # Case 2: Nbody code behind sph code
        if self.stars_code.model_time < self.gas_code.model_time:
            print('(Syn) The Nbody code is behind the SPH code!  T_sph : ', (t_start + self.gas_code.model_time).in_(units.yr), ' | T_nbody',
                  (t_start + self.stars_code.model_time).in_(units.yr), flush=True)

            self.stars_code.evolve_model(self.stars_code.model_time + time_dif)
            self.channel_from_gravity_to_proto_stars.copy()
            
            #Check if a collision occurred
            if len(self.particles)>len(self.stars_code.nbody_particles):
                self.stars_code.nbody_particles.synchronize_to(self.particles)
                self.channel_from_gravity_to_proto_stars.copy()
            
            # Do the final kick for a half-step
            if final_kick:
                self.gas_particles,self.particles = Bridge.kick_particles(self.gas_particles,self.particles,self.eps_nb,
                                                                          0.5*dt_sph,self.converter,'both',mode=self.mode)
                self.channel_from_proto_stars_to_gravity.copy_attributes(['vx','vy','vz'])
                self.channel_from_proto_stars_to_local.copy_attributes(['vx','vy','vz'])
                self.channel_from_gas_to_sph.copy_attributes(['vx','vy','vz'])

            if abs(self.stars_code.model_time-self.gas_code.model_time) > (0.|units.yr):
                print('(Syn) CODES were not Synchronized. Need to reinitialize!',flush=True)
                print('', flush = True)
                self.synchronization.write(','.join(map(str, [self.last_snap,
                                                              self.time_simulation.value_in(units.yr),
                                                              t_ini_nbody.value_in(units.yr),
                                                              t_ini_sph.value_in(units.yr),
                                                              self.stars_code.model_time.value_in(units.yr),
                                                              self.gas_code.model_time.value_in(units.yr),
                                                              False])) + '\n');self.synchronization.flush()
                reinitialize = True
                return reinitialize
        
        print('(Syn) CODES were Synchronized!  T_SPH : ', (t_start + self.gas_code.model_time).in_(units.yr), ' | T_Nbody',
              (t_start + self.stars_code.model_time).in_(units.yr), flush=True)
        
        print('', flush = True)
        self.synchronization.write(','.join(map(str, [self.last_snap,
                                                      self.time_simulation.value_in(units.yr),
                                                      t_ini_nbody.value_in(units.yr),
                                                      t_ini_sph.value_in(units.yr),
                                                      self.stars_code.model_time.value_in(units.yr),
                                                      self.gas_code.model_time.value_in(units.yr),
                                                      True])) + '\n');self.synchronization.flush()
        return reinitialize
    
    def restart_codes(self, t_now):

        write_set_to_file(self.gas_particles, self.path + 'restart_gas', format='hdf5', timestamp=t_now,
                          compression=True, compression_opts=7, close_file=True, overwrite_file = True)
        write_set_to_file(self.particles, self.path + 'restart_stars', format='hdf5', timestamp=t_now,
                          compression=True, compression_opts=7, close_file=True, overwrite_file = True)

        ### Stopping the codes
        print('(Rs) Stopping codes...', flush = True)
        
        mode_nbody = self.stars_code.code._options['mode']
        n_workers_nbody = self.n_workers_nbody
        time_step_gas = self.gas_code.parameters.timestep
        
        self.gas_code.stop()
        self.stars_code.stop()
        
        ### Initializing code
        print('(Rs) Initializing codes and adding particles, channels...', flush = True)
        self.initialize_codes(mode_nbody = mode_nbody, n_workers_nbody = n_workers_nbody,
                              gas_tstep = 0)
        self.set_parameters_sph()
        self.gas_code.parameters.timestep = time_step_gas
        
        # add particles and create channels
        self.gas_code.gas_particles.add_particles(self.gas_particles) 
        self.channel_from_sph_to_gas=self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph=self.gas_particles.new_channel_to(self.gas_code.gas_particles)

        self.channel_from_proto_stars_to_gravity=self.particles.new_channel_to(self.stars_code.particles)
        self.channel_from_proto_stars_to_local = self.particles.new_channel_to(self.stars_code.local_bodies)
        self.channel_from_gravity_to_proto_stars=self.stars_code.particles.new_channel_to(self.particles)

        print('(Rs) System reinitialized. Time simulation: ', t_now.in_(units.yr), flush = True)
        print('', flush = True)
        return
        
    def check_escaping(self, t_start, conserve_escaped = True):
        escaped = False
        mask_ligated = self.particles.escaped == False
        bounded = self.particles[mask_ligated]

        if not conserve_escaped:
            assert len(self.particles) == len(bounded), 'Using not conserve flag, but some escaped still in code'

        if len(bounded) <= 3:
            print(f'(Esc) Less than 3 particles', flush=True)
            return escaped

        ### Out of box distance
        self.out_of_box_distance = max(bounded.virial_radius()*10, self.out_of_box_distance)

        # First, we check particles out of box
        core_cent, cm_velocity = core_center_corevel(bounded, k = 7)
        #core_cent, core_rad = bounded.densitycentre_coreradius_coredens(self.converter)[:2]
        #core_cent, core_rad = self.converter.to_si(core_cent), self.converter.to_si(core_rad)
        #cm_velocity = bounded[(bounded.position-core_cent).lengths()<=2*core_rad].center_of_mass_velocity()
        out_of_box = bounded[(bounded.position-core_cent).lengths()>=self.out_of_box_distance]

        if out_of_box.is_empty():
            print('(Esc) no stars out', flush=True)
            return escaped

        # Second, We look at the unbound particles
        for pout in out_of_box:
            #pout.potent += self.particles.potential(self.stars_code.smoothing_eps2)[self.particles.index == pout.index]
            pout.potent += self.particles.potential_in_code[self.particles.index == pout.index]
        mask_unbound = 0.5 * (out_of_box.velocity - cm_velocity).lengths() ** 2 > abs(out_of_box.potent)  # We have to check the potential
        unbound = out_of_box[mask_unbound]

        if unbound.is_empty():
            print(f'(Esc) {len(out_of_box)} stars out, all bound', flush=True)
            return escaped

        # Third, we eliminate the unbound particles going outside
        escaping = unbound.select(lambda pos, vel: (pos - core_cent).dot(vel - cm_velocity) > quantities.zero,
                                  ["position", "velocity"])

        if escaping.is_empty():
            return escaped

        else:
            nneighbours = self.particles.nearest_neighbour()
            escaped = True
            count_escaped = 0
            for i in escaping:

                # Calculate potential and kinetic energy respect to nearest neighbour
                nn_i = nneighbours[self.particles.index == i.index]
                two_particles = Particles(particles=[i, nn_i])
                Epot_nneighbour = two_particles.potential_energy(1 | units.RSun ** 2)
                V2 = ((two_particles.velocity - two_particles.center_of_mass_velocity()).lengths() ** 2)
                Ekin = ((V2/2)*two_particles.mass).sum()

                # Mark as escaped if has not near perturbers
                # Factor of 1%
                factor = abs(Epot_nneighbour / Ekin)
                if factor <= 0.01:
                    count_escaped += 1
                    i.escaped = True
                    self.escaping_info.write(','.join(map(str, [self.last_snap,
                                                                (t_start + self.stars_code.model_time).value_in(units.yr),
                                                                self.out_of_box_distance.value_in(units.pc),
                                                                i.index,
                                                                i.mass.value_in(units.MSun),
                                                                i.x.value_in(units.pc),
                                                                i.y.value_in(units.pc),
                                                                i.z.value_in(units.pc),
                                                                i.vx.value_in(units.m * units.s ** -1),
                                                                i.vy.value_in(units.m * units.s ** -1),
                                                                i.vz.value_in(units.m * units.s ** -1),
                                                                i.radius.value_in(units.RSun),
                                                                i.potential().value_in(units.m ** 2 * units.s ** -2),
                                                                i.specific_kinetic_energy().value_in(units.m ** 2 * units.s ** -2)])) + '\n')
            
            if count_escaped == 0:
                escaped = False
                return escaped

            self.escaping_info.flush()

            if conserve_escaped:
                print('(Esc) Escaping stars: ', count_escaped, flush=True)

            if not conserve_escaped:
                self.particles.remove_particles(escaping[escaping.escaped == True])
                self.particles.synchronize_to(self.stars_code.nbody_particles)
                self.particles.synchronize_to(self.stars_code.code.particles)

                #-- Check number of particles
                assert (len(self.stars_code.nbody_particles) == len(self.particles))
                print('(Esc) Escaping and deleted stars: ', count_escaped, flush=True)
            
            print('(Esc) Escaping distance:', self.out_of_box_distance.in_(units.pc), flush=True)
            return escaped
    
    def calculate_dt(self, dt_ini = 0.1 | nbody_system.time, dt_min = None):

        dt_ini = self.converter.to_si(dt_ini)
        modified = False
        tff=(3.*np.pi/(32.*constants.G*self.gas_particles.density.max())).sqrt() #The minimum free-fall time....
        dt_gas = self.gas_code.parameters.timestep
        
        try:
            a_gas = (self.gas_particles.acx**2 + self.gas_particles.acy**2 + self.gas_particles.acz**2).sqrt()
            a_stars = (self.particles.acx**2 + self.particles.acy**2 + self.particles.acz**2).sqrt()
                            
            dt_coup_g = (2.*self.gas_particles.h_smooth.in_(units.m)/a_gas).sqrt().min()
            dt_coup_s = (self.eps_nb.in_(units.m)/a_stars).sqrt().min()
            dt_coup_s*=self.f_coup
            dt_coup_g*=self.f_coup
            dt_coup_g=min(dt_coup_g.value_in(units.yr),dt_coup_s.value_in(units.yr)) | units.yr
        except Exception:
            print('Could not calculate dt. Probably an error in particles acceleration (particles.acx/acy/acz).')
            dt_coup_g=tff

        alpha = min(tff,dt_coup_g)

        if alpha>2.*dt_gas:
            print('|--| dt_gas < 0.5*alpha  ||  alpha = min(tff, dt_coup)', flush = True)
            dt_new = min(2.*dt_gas,dt_ini);modified = True
        
        elif alpha<dt_gas:
            print('|--| alpha < dt_gas  ||  alpha = min(tff, dt_coup)', flush = True)
            dt_new = adjust_timestep(dt_ini,alpha);modified = True
            
        else:
            print('|--| 0.5*alpha < dt_gas < alpha  ||  alpha = min(tff, dt_coup)', flush = True)
            dt_new = dt_gas
        
        # Writing different timesteps before updating
        self.adaptive_timestep.write(','.join(map(str, [self.last_snap, 
                                     self.gas_code.parameters.timestep.value_in(units.yr),
                                     self.particles.timestep.min().value_in(units.yr),
                                     self.particles.timestep.max().value_in(units.yr),
                                     tff.value_in(units.yr),
                                     dt_coup_g.value_in(units.yr),
                                     self.time_simulation.value_in(units.yr)])) + '\n');self.adaptive_timestep.flush()
        if dt_min is not None:
            dt_new = max(dt_min, dt_new)
        self.gas_code.parameters.timestep=dt_new
        print('|--| Bridge timestep = ',self.gas_code.parameters.timestep.in_(units.yr), flush = True)
        print('', flush = True)
        return modified
    
    def evolve_model(self, t_end = 1e4 | units.yr, dt_snapshot = 1 | nbody_system.time,
                     compression_level = 7, max_iter = 200, conserve_escaped = True, dt_bridge = 1 | nbody_system.time):

        # #-# Print some important info before began the simulation

        self.set_parameters_sph()
        print('', flush = True)
        self.print_parameters_sph()
        self.print_parameters_nbody()
        print('', flush = True)
        print('|-|----------- Simulation started -----------|-|', flush=True)
        print('|-|', flush=True)
        print('|-| Initial time: ', self.time_simulation.in_(units.yr), flush=True)
        print('|-| End time: ', self.converter.to_si(t_end).in_(units.yr), flush=True)
        print('|-| dt snapshot: ', self.converter.to_si(dt_snapshot).in_(units.yr), flush=True)
        print('|-| Max. iterations before restart:', max_iter, flush=True)
        print('|-| Conserve escaped stars:', conserve_escaped, flush=True)
        print('|-| Coupling parameter:', self.f_coup, flush = True)
        print('|-|', flush=True)
        print('|-|------------------------------------------|-|', flush=True)

        # #-# Declaration of some important parameters during the simulation

        # --- Time parameters
        dt_snapshot = self.converter.to_si(dt_snapshot).in_(units.yr)
        dt_bridge_in_si = self.converter.to_si(dt_bridge).in_(units.yr)
        min_dt_bridge = dt_bridge_in_si/(2**6)
        self.calculate_dt(dt_ini = dt_bridge_in_si)
        initial_time = time.time() # used for checking time after each loop
        t_now = 0 | units.yr # time during simulation
        t_start = self.time_simulation # actual simulation time (usefully if system is restarted)
        t_evolve = dt_snapshot # Time for the next snapshot
        m_sph_ini = self.gas_particles.mass.mean() # mass of sph particles

        # --- Some other parameters
        iterations = 0  # Variable for checking restart, by comparing with max_iter.
        t_rel_factor = 10  # Checking escapers began at t_relax*t_rel_factor

        # --- Relaxation timescale
        # First, we check relaxation timescale for ligated stars
        R_cluster = self.r_scale*2
        t_cross = (R_cluster ** 3 / (constants.G * self.total_mass)).sqrt()
        t_relax = 0.1 * self.n_stars * t_cross / np.log(self.n_stars)

        # If simulation time is lower than t_relax, do nothing
        if t_start <= t_relax * t_rel_factor:
            first_check_escapers = True
            print(f'|-| Initial relaxation timescale: {t_relax.value_in(units.yr):.2f} yr', flush=True)
        # If simulation time is bigger than t_relax, use last out of box distance
        else:
            t_relax = 0.0 | units.yr
            first_check_escapers = False  # Useful for checking firs escape
            df = read_csv(self.path + 'sim_data/escaping_info.csv')
            try:
                self.out_of_box_distance = df['desc_pc'].to_numpy()[-1] | units.pc
            except:
                self.out_of_box_distance = self.particles.virial_radius() * 10
        
        # #-# Adaptive timestep
        if self.restart:
            
            tff = (3.*np.pi/(32.*constants.G*self.gas_particles.density.max())).sqrt() #The minimum free-fall time....
            
            try:
                # We estimate gravitational acceleration and copy data from sph particles to local gas particles
                ax_gas,ay_gas,az_gas,ax_stars,ay_stars,az_stars,pot_gas,pot_stars = Bridge.calc_accels(stars = self.particles, gas = self.gas_particles,conv = self.converter,eps = self.eps_nb, mode=self.mode)
                
                a_gas = (ax_gas**2 + ay_gas**2 + az_gas**2).sqrt()
                a_stars = (ax_stars**2 + ay_stars**2 + az_stars**2).sqrt()
                
                dt_coup_g = (2.*self.gas_particles.h_smooth.in_(units.m)/a_gas).sqrt().min().in_(units.yr)
                dt_coup_s = (self.eps_nb.in_(units.m)/a_stars).sqrt().min().in_(units.yr)
                dt_coup_s*=self.f_coup
                dt_coup_g*=self.f_coup
            
                dt_coup_g = min(dt_coup_g,dt_coup_s)
            
                if min(tff,dt_coup_g)<self.gas_code.parameters.timestep:
                    
                    dt_new = adjust_timestep(self.dt_ini_gas,min(tff,dt_coup_g)) # new timestep
                    
                    # Writing different timesteps before updating
                    self.adaptive_timestep.write(','.join(map(str, [self.last_snap, 
                                                 self.gas_code.parameters.timestep.value_in(units.yr),
                                                 self.particles.timestep.min().value_in(units.yr),
                                                 self.particles.timestep.max().value_in(units.yr),
                                                 tff.value_in(units.yr),
                                                 dt_new.value_in(units.yr),
                                                 self.time_simulation.value_in(units.yr)])) + '\n');self.adaptive_timestep.flush()
                    self.gas_code.parameters.timestep=dt_new
                    print('Bridge timestep = ',self.gas_code.parameters.timestep.in_(units.yr))
                del ax_gas,ay_gas,az_gas,ax_stars,ay_stars,az_stars,pot_gas,pot_stars
            except:
                self.gas_code.parameters.timestep = self.converter.to_si(2**(-6) | nbody_system.time).in_(units.yr)
                print('Bridge timestep = ',self.gas_code.parameters.timestep.in_(units.yr))

        # #-# Main loop and start of simulation
        while t_start + t_now < t_end:
            actions = 'Actions during loop:'

            # ---- Check if iterations reach max iterations.
            if iterations >= max_iter:
                actions += ' codes rest |'
                t_evolve -= self.stars_code.model_time
                self.time_simulation = t_start + t_now
                self.restart_codes(t_now = self.time_simulation)
                t_now = 0 | units.yr # time during simulation
                t_start = self.time_simulation  # actual simulation time
                iterations = 0
            t_loop = time.time() # Time for a whole loop
            
            if os.path.exists('STOP'):
                print('Manual stop of the simulation...', flush = True);break      
      
            
            # ---- evolve the model for 1 step----------------------------(after every KDK step, check ejections, then perform accretion)
            in_sync, kdk_times = Bridge.evolve_system(self.stars_code, self.gas_code, self.particles,
                                                      self.gas_particles, self.eps_nb, self.converter,
                                                      self.gas_code.parameters.timestep, t_now, t_now + self.gas_code.parameters.timestep,
                                                      t_start, self.gamma, self.mean_mwt, False, m_sph_ini, self.f_coup, mode=self.mode)
            
            self.kdk_info.write(','.join(map(str, [self.last_snap,kdk_times[0],kdk_times[1],kdk_times[2],kdk_times[3],
                                                   in_sync,self.time_simulation.value_in(units.yr)])) + '\n');self.kdk_info.flush()

            self.channel_from_gravity_to_proto_stars.copy()
            self.channel_from_sph_to_gas.copy()
            t_now = min(self.gas_code.model_time, self.stars_code.model_time)
            

            # ---- Check if codes are synchronized. If not, we need to synchronize the codes.....
            time_sync = 0
            if not in_sync:
                
                time_sync = time.time()

                # First, we resync the codes
                restart = self.sync_codes(t_start = t_start);actions+=' codes sync |'
                
                # Restart if necessary
                if restart:
                    actions += ' codes rest |'
                    t_evolve -= self.stars_code.model_time
                    self.time_simulation = t_start + t_now
                    self.restart_codes(t_now=self.time_simulation)
                    t_now = 0 | units.yr  # time during simulation
                    t_start = self.time_simulation  # actual simulation time
                    iterations = 0
                
                time_sync = time.time() - time_sync
            
            # ---- Check escaping stars
            t_check_esc = 0
            if True: #t_start + t_now >= t_relax * t_rel_factor:
                # If first escape, let escape just a few stars
                if first_check_escapers:
                    first_check_escapers = False
                    Lrad = self.particles.LagrangianRadii()[0]
                    self.out_of_box_distance = min(Lrad[-1]*0.99, self.particles.virial_radius()*10)
                    print(f'#-# First out of box distance: {self.out_of_box_distance.in_(units.pc)}')

                t_check_esc = time.time()
                if self.check_escaping(t_start=t_start, conserve_escaped=conserve_escaped): actions += ' stars esc |'
                t_check_esc = time.time() - t_check_esc
            
            # ---- Write snapshot
            t_write = 0
            if max(self.gas_code.model_time, self.stars_code.model_time) >= t_evolve:
                # Begin to measure writing time
                t_write = time.time()
                
                # Next writing time
                t_evolve+=dt_snapshot
                
                # Print some statistics
                self.last_snap += 1
                self.channel_from_sph_to_gas.copy()
                self.stars_code.nbody_particles.synchronize_to(self.particles)
                self.channel_from_gravity_to_proto_stars.copy()
                self.snapshot_info.write(','.join(map(str, [self.last_snap, 
                                         (self.gas_code.model_time+t_start).value_in(units.yr),
                                         (self.stars_code.model_time+t_start).value_in(units.yr),
                                         self.gas_particles.density.max().value_in(units.g/units.cm**3)])) + '\n');self.snapshot_info.flush()
                
                # Write files
                write_set_to_file(self.gas_particles, self.path + 'gas_' + str(self.last_snap), format='hdf5', timestamp=self.gas_code.model_time + t_start,
                                  compression=True, compression_opts=compression_level, close_file=True, overwrite_file = True)
                write_set_to_file(self.particles, self.path + 'stars_' + str(self.last_snap), format='hdf5', timestamp=self.stars_code.model_time + t_start,
                                  compression=True, compression_opts=compression_level, close_file=True, overwrite_file = True)
                
                
                # After writing, update last snap
                t_write = time.time()-t_write
                actions+=' writing snap |'
            
            # ---- Print some runtime information after every full bridge+accretion step (KDK)
            self.time_simulation = t_now+t_start
            t_pot = time.time()
            e_pot=Bridge.potential_energy(self.stars_code,self.gas_code,self.eps_nb,self.converter,mode=self.mode)
            e_th=self.gas_code.thermal_energy
            ek_s=self.stars_code.kinetic_energy
            ek_g=self.gas_code.kinetic_energy
            t_pot = time.time() - t_pot
            
            # ---- Check if is need to modify timestep
            if t_start + t_now <= 25*t_relax:
                if self.calculate_dt(dt_ini = dt_bridge_in_si/(2**4), dt_min = min_dt_bridge): actions += ' dt mod |'
            else:
                if self.calculate_dt(dt_ini = dt_bridge_in_si, dt_min = min_dt_bridge): actions += ' dt mod |'


            t_loop = time.time() - t_loop

            # ---- Finally we print important info
            print(actions, flush = True)
            print("Energy  | " + " | ".join([f"Ekin Gas: {ek_g.in_(units.J)}", f"Ekin Stars: {ek_s.in_(units.J)}",
                                             f"e_pot: {e_pot.in_(units.J)}", f"e_th: {e_th.in_(units.J)}"]), flush = True)
            print("Times loop | " + " | ".join([ f"KDK integration: {truncate(kdk_times[3])} sec", f"Writing: {truncate(t_write)} sec",
                                                 f"Check esc: {truncate(t_check_esc)} sec", f"Sync: {truncate(time_sync)} sec" ,
                                                 f"Pot: {truncate(t_pot)} sec", f"Loop: {truncate(t_loop)} sec"]), flush = True)
            
            print("Times kdk  | " + " | ".join([ f"Kick: {truncate(kdk_times[0])} sec", f"Drift: {truncate(kdk_times[1])} sec", 
                                                f"Copy: {truncate(kdk_times[2])} sec", f"Total: {truncate(kdk_times[3])} sec"]), flush = True)
            
            print("Times Codes  | " + " | ".join([ f"SPH: {(self.gas_code.model_time+t_start).in_(units.yr)}",
                                                  f"Nbody: {(self.stars_code.model_time+t_start).in_(units.yr)}"]), flush = True)
            print('', flush = True)
            print('Time passed: ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - initial_time)), flush=True)
            print('--------------------- Step  finished ---------------------', flush = True)
            print('', flush = True)
            iterations+=1

        self.gas_code.stop()
        self.stars_code.stop()
        return
        

###############################################################################################################################
######################################################## Main function ########################################################
#_____________________________________________________________________________________________________________________________#
def main(total_mass, r_scale, gas_fraction, n_gas, n_stars, path_write, restart = True, gamma = 6./5, eps_nb = 10 | units.AU,
         r_stars =4.7 | units.RSun, mode ='gpu', f_coup = 1.0, mode_nbody ='cpu',n_workers_nbody = 8, gas_tstep = 2, 
         t_end = 5e5 | units.yr, max_iter = 200, seed = 2025, dt_snapshot = 1 | nbody_system.time, conserve_escaped = False, dt_bridge = 1 | nbody_system.time):

    print('Random seed: ', seed, flush = True)
    np.random.seed(seed)
    
    if mode:mode='gpu'
    else:mode='cpu'
    
    code = NewBridgeGasStars(total_mass, r_scale, gas_fraction, n_gas, n_stars, path_write, restart = restart, gamma = gamma, eps_nb = eps_nb,
                               self_gravity= True, isothermal = False, r_stars= r_stars, mode = mode, f_coup = f_coup)
    
    code.setup(mode_nbody, n_workers_nbody, gas_tstep)
    
    code.evolve_model(t_end = t_end, compression_level = 7, max_iter = max_iter, dt_snapshot = dt_snapshot, conserve_escaped = conserve_escaped, dt_bridge = dt_bridge)

    
           


###The function which defines the options....---------------------------------------------------------------------------------------   
def new_option_parser():   
    from amuse.units.optparse import OptionParser
    result = OptionParser()

    # Configurations
    result.add_option("--path",
                      dest="path_write", type="str", default = '',
                      help="Path for writing snapshots and info [%default]")
    result.add_option("--Restart",
                      dest="restart", type="int", default = 0,
                      help="Restart simulation from last snapshot [%default = False]")
    result.add_option("--ConserveEscaped",
                      dest="conserve_escaped", type="int", default=0,
                      help="conserve escaped stars in code [%default = False]")
    result.add_option("--gpu",
                      dest="mode", type="int", default = 0,
                      help="Use gpu accelerated kicks [%default = False]")
    result.add_option("--mode_nbody",
                      dest="mode_nbody", type="str", default = 'cpu',
                      help="Mode for nbody [%default] [gpu]")
    result.add_option("--n_workers",
                      dest="n_workers_nbody", type="int", default = 8,
                      help="Number of workers in nbody (mode cpu) [%default]")
    result.add_option("--iter_restart",
                      dest="max_iter", type="int", default = 200,
                      help="Maximum number of k-d-k iterations before restart [%default]")
    result.add_option("--random_seed",
                      dest="seed", type="int", default = 2025,
                      help="Seed for initializing random state [%default]")
    
    
    # System properties
    result.add_option("--Mtot", unit=units.MSun,
                      dest="total_mass", type="float", default = 1.e5|units.MSun,
                      help="Total mass (gas + stars) [%default]")
    result.add_option("--rscale", unit=units.pc,
                      dest="r_scale", type="float", default = 1.|units.pc,
                      help="radius scale of the system (~r_vir) [%default]")
    result.add_option("--epsnb", unit=units.AU,
                      dest="eps_nb", type="float", default = 10.| units.AU,
                      help="Epsilon for nbody and bridge [%default]")
    result.add_option("--tstep_param",
                      dest="gas_tstep", type="float", default = 1,
                      help="timestep (KDK+accretion) = gas_tstep/2**tstep_param [%default]")
    result.add_option("--tend", unit=units.Myr,
                      dest="t_end", type="float", default = 1.|units.Myr,
                      help="End time [%default]")
    result.add_option("--dt_snap", unit=nbody_system.time,
                      dest="dt_snapshot", type="float", default = 1.|nbody_system.time,
                      help="Timestep snapshot writing [%default]")
    result.add_option("--dt_bridge", unit=nbody_system.time,
                      dest="dt_bridge", type="float", default = 1.|nbody_system.time,
                      help="Maximum timestep for bridge [%default]")


    # Nbody properties
    result.add_option("--Nstars",
                      dest="n_stars", type="int", default = 1000,
                      help="Number of stars [%default]")
    result.add_option("--rstars", unit=units.RSun,
                      dest="r_stars", type="float", default = 4.7| units.RSun,
                      help="Initial radius for stars [%default]")

    # Sph properties
    result.add_option("--gasfrac",
                      dest="gas_fraction", type="float", default = 0.1,
                      help="fraction of total mass in gas [%default]")
    result.add_option("--Ngas",
                      dest="n_gas", type="int", default = 10000,
                      help="Number of sph particles [%default]")
    result.add_option("--gamma",
                      dest="gamma", type="float", default = 5./3,
                      help="Gas polytropic index [%default]")
    result.add_option("--fcoup",
                      dest="f_coup", type="float", default = 1.,
                      help="Coupling parameter for gas timesteps [%default]")
    return result


if __name__ == "__main__":
    print('#########  STARTING AMUSE SIMULATION  ##############')
    o, arguments  = new_option_parser().parse_args()
    main(**o.__dict__)
