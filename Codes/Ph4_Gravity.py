# Script to model protostars embedded in gas cloud with a plummer density profile (for both gas and protostars).
# Collisions are treated using the sticky sphere approximation, with mass and linear momentum conservation.
# Ejections are included by comparing potential and kinetic energy once a star is beyond 20 times the initial virial radius of the cloud.

###--- Libraries to be used ---###
import sys
sys.path.append('/home/bcuevas/')

from Gravity import Gravity
from amuse.ic import plummer

from amuse.datamodel import Particles,particles
from amuse.units import units, constants, nbody_system, quantities, generic_unit_system
from amuse.community.ph4.interface import ph4
from amuse.io import write_set_to_file, read_set_from_file

import os,time
import numpy as np
from pandas import read_csv

from Analysis.tools.get_data import core_center_vel

# Truncate function
def truncate(num, decimals=4):
    factor = 10 ** decimals
    return int(num * factor) / factor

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

class Ph4Gravity:
    def __init__(self,
                 total_mass,
                 r_scale,
                 n_stars,
                 path_write,
                 restart = False,
                 r_stars =1. | units.RSun):
        
        # System properties
        self.total_mass = total_mass           # Total mass of stars
        self.r_scale = r_scale                 # Scale parameter for system
        self.converter = nbody_system.nbody_to_si(self.total_mass, self.r_scale)
        self.restart = restart                 # True for restart system
        self.path = path_write                 # Path for writing (and reading) simulation files
        self.time_simulation = 0 | units.yr    # Time of simulation (epoche)
        self.status = 'None'                   # Status of the code: None, Restarted, Initialized
        
        # Stars
        self.n_stars = n_stars                      # Stars number of particles
        self.r_stars = r_stars                      # Initial stars radius
        
        # Register files
        os.makedirs(self.path + str('sim_data'), exist_ok=True)

        self.escaping_info = open(self.path + "sim_data/escaping_info.csv", "a")
        self.snapshot_info = open(self.path + "sim_data/snapshot_info.csv", "a")
        self.parameters_codes = open(self.path + "sim_data/Initial_parameters.txt", "a")

        if self.escaping_info.tell() == 0:
            self.escaping_info.write(
                'N_snap,time_sim_yr,desc_pc,Index,mass_MSun,x_pc,y_pc,z_pc,vx [m/s],vy [m/s],vz [m/s],radius_RSun,Epot [m**2*s**-2],Ek [m**2*s**-2]' + '\n')
            self.escaping_info.flush()
    
    def setup(self, mode_nbody = 'cpu', n_workers_nbody = 8):
        
        # initialize particles distribution (gas and stars)
        if self.restart:
            
            # Code for restarting from last snap
            print('#-----------------------------',flush=True)
            print('#  Restarting particles ...', flush=True)
        
            content = os.listdir(self.path)
            
            # stars files
            stars_files = list(filter(lambda x: x[:6] == 'stars_', content))
            self.last_snap = len(stars_files) - 1
            stars_f = sorted(sorted(stars_files), key = len)
            stars_last = stars_f[self.last_snap]
            self.last_snap = int(stars_last[6:])
            self.particles = read_set_from_file(self.path + stars_last, format='hdf5', close_file=True)
            
            # Verify stars particles has radius, index
            assert hasattr(self.particles, 'radius'), '#  Particle radius is not defined'
            assert hasattr(self.particles, 'index'), '#  Particle index is not defined'
            
            try:
                self.time_simulation = self.particles.get_timestamp()
                print(f'#  Timestep from particles {self.time_simulation.in_(units.yr)}', flush=True)
            except Exception as e:
                print(f'#  Unexpected error: {type(e).__name__} - {e}. No timestep in particles', flush=True)
                pass

            self.status = 'Restarted'

            print('#  Particles restarted.', flush=True)
                
        
        else:
            print('#-----------------------------', flush=True)
            print('#  Initializing particles ...', flush=True)
            self.initialize_plummer_model()
            self.status = 'Initialized'
            print('#  Stars particles initialized.', flush=True)
        
        # initialize codes
        self.initialize_code(mode_nbody = mode_nbody, n_workers_nbody = n_workers_nbody)
        print('#  Codes initialized.', flush=True)
        
        # add particles and create channels
        self.channel_from_proto_stars_to_gravity=self.particles.new_channel_to(self.stars_code.particles)
        self.channel_from_proto_stars_to_local = self.particles.new_channel_to(self.stars_code.local_bodies)
        self.channel_from_gravity_to_proto_stars=self.stars_code.particles.new_channel_to(self.particles)
        self.channel_from_gravity_to_proto_stars.copy_all_attributes()
        print('#  Channels done!', flush=True)
        print('#', flush=True)
        print('#-----------------------------', flush=True)

        self.write_snap_info(initialize=True)
        
        # Print of properties
        self.print_stats()
    
    def initialize_plummer_model(self):
        self.particles = plummer.new_plummer_model(self.n_stars, convert_nbody=self.converter, do_scale=True,
                                                   radius_cutoff=3.35, mass_cutoff=0.95535)
        self.particles.radius = self.r_stars
        self.particles.index = np.arange(len(self.particles)) + 1
        self.particles.mass = self.total_mass / self.n_stars
        self.particles.escaped = False
        self.particles.move_to_center()
        self.last_snap = 0
        write_set_to_file(self.particles, self.path + 'stars_0', format='hdf5', timestamp=0 | units.yr,
                          compression=True, compression_opts=7, close_file=True, overwrite_file=True)
        return

    def initialize_code(self, mode_nbody = 'cpu', n_workers_nbody = 8):

        # --- Creating code
        if mode_nbody == 'gpu':
            nbody_code = ph4(self.converter, mode=mode_nbody, redirection='none', verbose=False)
            n_workers_nbody = 1
        else:
            nbody_code = ph4(self.converter, mode = mode_nbody, number_of_workers=n_workers_nbody,redirection='none', verbose=False)

        # --- Code setup
        nbody_code.initialize_code()
        nbody_code.parameters.epsilon_squared = (0.05 | units.RSun) ** 2
        nbody_code.parameters.force_sync = True
        nbody_code.parameters.timestep_parameter=0.01

        self.stars_code = Gravity(gravity_code = nbody_code, bodies = self.particles, t_start=self.time_simulation, path = self.path)
        self.n_workers_nbody = n_workers_nbody
    
    # Function for writing parameters of nbody code
    def print_parameters_nbody(self):
    
        self.parameters_codes.write(''+"\n");self.parameters_codes.flush()
        self.parameters_codes.write(f'----------  Parameters {self.stars_code.model_name}  ----------'+"\n");self.parameters_codes.flush()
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
        print('# Path writing: ', self.path, flush=True)
    
        # Stars system
        print('#',flush=True)
        print('####------   Stars system   ------###',flush=True)
        print('# Total mass: ', self.stars_code.particles.total_mass().in_(units.MSun), flush=True)
        print('# Particles masses: ', np.unique(self.stars_code.particles.mass.value_in(units.MSun)), ' [MSun]', flush=True)
        print('# Particles radius:', np.unique(self.stars_code.particles.radius.value_in(units.RSun)), ' [RSun]', flush=True)
        print('# Number of stars: ', len(self.stars_code.particles), flush=True)
        print('# Virial radius: ', self.stars_code.particles.virial_radius().in_(units.pc), flush=True)
        print('#', flush=True)
        print('# Code name: ', self.stars_code.code.model_name, flush=True)
        print('# Code mode: ', self.stars_code.code._options['mode'], flush=True)
        print('# Number of workers', self.n_workers_nbody, flush = True)
        print('# Initial timesteps: ', np.unique(self.stars_code.particles.timestep.value_in(units.yr)), '[yr]', flush=True)
        print('# Epsilon squared: ', self.stars_code.code.parameters.epsilon_squared.in_(units.RSun**2), flush=True)
        print('# Sim time=',self.time_simulation.in_(units.yr), flush=True)
        print('#', flush=True)
        print('#####################################',flush=True)
        
        return
    
    def restart_codes(self, t_now):

        write_set_to_file(self.particles, self.path + 'restart_stars', format='hdf5', timestamp=t_now,
                          compression=True, compression_opts=7, close_file=True, overwrite_file = True)

        ### Stopping the codes
        print('(Rs) Stopping code...', flush = True)
        
        mode_nbody = self.stars_code.code._options['mode']
        n_workers_nbody = self.n_workers_nbody
        self.stars_code.stop()
        
        ### Initializing code
        print('(Rs) Initializing codes and adding particles, channels...', flush = True)
        self.initialize_code(mode_nbody = mode_nbody, n_workers_nbody = n_workers_nbody)
        
        # add particles and create channels
        self.channel_from_proto_stars_to_gravity=self.particles.new_channel_to(self.stars_code.particles)
        self.channel_from_proto_stars_to_local = self.particles.new_channel_to(self.stars_code.local_bodies)
        self.channel_from_gravity_to_proto_stars=self.stars_code.particles.new_channel_to(self.particles)

        print('(Rs) System reinitialized. Time simulation: ', t_now.in_(units.yr), flush = True)
        print('', flush = True)
        return
        
    def check_escaping(self, t_start, conserve_escaped = True):
        escaped=False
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
            #pout.potent=self.particles.potential(self.stars_code.smoothing_eps2)[self.particles.key == pout.key]
            pout.potent=self.particles.potential_in_code[self.particles.key == pout.key]
        mask_unbound = 0.5*(out_of_box.velocity-cm_velocity).lengths()**2 > abs(out_of_box.potent) # We have to check the potential
        unbound=out_of_box[mask_unbound]
        
        if unbound.is_empty():
            print(f'(Esc) {len(out_of_box)} stars out, all bound', flush=True)
            return escaped
        
        # Third, select the unbound particles going outside
        escaping=unbound.select(lambda pos, vel: (pos-core_cent).dot(vel-cm_velocity) > quantities.zero, ["position", "velocity"])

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
                Epot_nneighbour = two_particles.potential_energy(1 | units.RSun**2)
                V2 = ((two_particles.velocity - two_particles.center_of_mass_velocity()).lengths()**2)
                Ekin = (((V2/2)*two_particles.mass)).sum()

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
                                                                i.vx.value_in(units.m*units.s**-1),
                                                                i.vy.value_in(units.m*units.s**-1),
                                                                i.vz.value_in(units.m*units.s**-1),
                                                                i.radius.value_in(units.RSun),
                                                                i.potential().value_in(units.m**2*units.s**-2),
                                                                i.specific_kinetic_energy().value_in(units.m**2*units.s**-2)]))+ '\n')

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

    def write_snap_info(self, t_start = 0 | units.yr, initialize = False):
        if initialize:
            if self.snapshot_info.tell() == 0:
                self.snapshot_info.write('N_Snap,Time_nbody_yr,min_stars_tstep_yr,max_stars_tstep_yr,block_tsteps,sync_time_s,total_steps'+ '\n')
                self.snapshot_info.flush()
            return

        self.snapshot_info.write(','.join(map(str, [self.last_snap,
                                                    (self.stars_code.model_time + t_start).value_in(units.yr),
                                                    self.stars_code.particles.timestep.min().value_in(units.yr),
                                                    self.stars_code.particles.timestep.max().value_in(units.yr),
                                                    self.stars_code.parameters.block_steps,
                                                    self.stars_code.parameters.sync_time.value_in(units.s),
                                                    self.stars_code.parameters.total_steps])) + '\n')
        self.snapshot_info.flush()
    
    def evolve_model(self, t_end = 1e4 | units.yr, dt_output = 1 | nbody_system.time, dt_snapshot = 1 | nbody_system.time,
                     compression_level = 7, max_iter = 200, conserve_escaped = True):

        # #-# Print some important info before began the simulation

        print('', flush = True)
        self.print_parameters_nbody()
        print('', flush = True)
        print('|-|----------- Simulation started -----------|-|', flush=True)
        print('|-|', flush=True)
        print('|-| Initial time: ', self.time_simulation.in_(units.yr), flush=True)
        print('|-| End time: ', self.converter.to_si(t_end).in_(units.yr), flush=True)
        print('|-| dt output: ', self.converter.to_si(dt_output).in_(units.yr), flush=True)
        print('|-| dt snapshot: ', self.converter.to_si(dt_snapshot).in_(units.yr), flush=True)
        print('|-| Max. iterations before restart:', max_iter, flush=True)
        print('|-| Conserve escaped stars:', conserve_escaped, flush=True)
        print('|-|', flush=True)
        print('|-|------------------------------------------|-|', flush=True)

        # #-# Declaration of some important parameters during the simulation

        #--- Time parameters
        dt_output = self.converter.to_si(dt_output).in_(units.yr)
        dt_snapshot = self.converter.to_si(dt_snapshot).in_(units.yr)
        initial_time = time.time() # used for checking time after each loop
        t_now = 0 | units.yr # time during simulation
        t_start = self.time_simulation # actual simulation time (usefully if system is restarted)
        t_evolve = dt_snapshot # Time for the next snapshot

        #--- Some other parameters
        iterations=0 # Variable for checking restart, by comparing with max_iter.
        t_rel_factor = 10 # Checking escapers began at t_relax*t_rel_factor

        # --- Relaxation timescale for checking escapers
        # First, we check relaxation timescale for ligated stars
        R_cluster = self.r_scale*2
        t_cross = (R_cluster ** 3 / (constants.G * self.total_mass)).sqrt()
        t_relax = 0.1 * self.n_stars * t_cross / np.log(self.n_stars)

        # If simulation time is lower than t_relax, do nothing
        if t_start <= t_relax*t_rel_factor:
            first_check_escapers = True
            print(f'|-| Initial relaxation timescale: {t_relax.value_in(units.yr):.2f} yr. Checking escapers after '
                  f'{(t_relax*t_rel_factor).value_in(units.yr):.2f} yr', flush=True)
        # If simulation time is bigger than t_relax, use last out of box distance
        else:
            t_relax = 0.0 | units.yr
            first_check_escapers = False  # Useful for checking firs escape
            df = read_csv(self.path + 'sim_data/escaping_info.csv')
            try:
                self.out_of_box_distance = df['desc_pc'].to_numpy()[-1] | units.pc
            except:
                self.out_of_box_distance = self.particles.virial_radius()*10
        
        # #-# Main loop and start of simulation
        while t_start + t_now < t_end:
            actions = 'Actions during loop:'

            # ---- Check if iterations reach max iterations.
            if iterations >= max_iter:
                actions += ' codes rest |'
                t_evolve -= self.stars_code.model_time
                self.restart_codes(t_now = self.time_simulation)
                t_now = 0 | units.yr # time during simulation
                t_start = self.time_simulation  # actual simulation time
                iterations = 0
            t_loop = time.time() # Time for a whole loop
            
            if os.path.exists('STOP'):
                print('Manual stop of the simulation...', flush = True);break
      
            
            # ---- evolve the model to dt_output----------------------------
            t_integration = time.time()
            self.stars_code.evolve_model(t_now + dt_output)
            self.channel_from_gravity_to_proto_stars.copy()
            if hasattr(self.stars_code.code,"synchronize_model"):
                self.stars_code.code.synchronize_model()
            t_now=self.stars_code.model_time
            t_integration = time.time() - t_integration
            
            # ---- Check escaping stars
            t_check_esc = 0
            if True:#t_start + t_now >= t_relax * t_rel_factor:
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
            if self.stars_code.model_time >= t_evolve:
                # Begin to measure writing time
                t_write = time.time()

                # Next writing time
                t_evolve += dt_snapshot

                # Print some statistics
                self.last_snap += 1
                self.channel_from_gravity_to_proto_stars.copy()
                self.write_snap_info(t_start = t_start)

                # Write files
                self.stars_code.nbody_particles.synchronize_to(self.particles)
                write_set_to_file(self.particles, self.path + 'stars_' + str(self.last_snap), format='hdf5',
                                  timestamp=self.stars_code.model_time + t_start,
                                  compression=True, compression_opts=compression_level, close_file=True,
                                  overwrite_file=True)

                # After writing, update last snap
                t_write = time.time() - t_write
                actions += ' writing snap |'
            
            # ---- Print some runtime information after every full bridge+accretion step (KDK)

            self.time_simulation = t_now+t_start
            ep_stars = self.stars_code.potential_energy
            ek_s=self.stars_code.kinetic_energy


            t_loop = time.time() - t_loop

            # ---- Finally we print important info
            print(actions, flush = True)
            print("Energy  | " + " | ".join([f"Ek: {ek_s.in_(units.J)}", f"Ep: {ep_stars.in_(units.J)}"]), flush = True)
            print("Times loop | " + " | ".join([f"Integrating: {truncate(t_integration)} sec", f"Writing: {truncate(t_write)} sec",
                                                f"Check esc: {truncate(t_check_esc)} sec", f"Total: {truncate(t_loop)} sec"]), flush = True)
            
            print("Time Code  | " + " | ".join([f"{(self.stars_code.model_time+t_start).in_(units.yr)}"]), flush = True)
            print('', flush = True)
            print('Time passed: ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - initial_time)), flush=True)
            print('--------------------- Step  finished ---------------------', flush = True)
            print('', flush = True)
            iterations+=1

        self.stars_code.stop()
        return
        

###############################################################################################################################
######################################################## Main function ########################################################
#_____________________________________________________________________________________________________________________________#
def main(total_mass, r_scale, n_stars, path_write, restart = True, r_stars =4.7 | units.RSun, mode_nbody ='cpu',
         n_workers_nbody = 8, t_end = 5e5 | units.yr, dt_output = 1 | nbody_system.time, dt_snapshot = 1 | nbody_system.time,
         max_iter = 200, seed = 2025, conserve_escaped = False):

    print('Random seed: ', seed, flush = True)
    np.random.seed(seed)
    
    code = Ph4Gravity(total_mass, r_scale, n_stars, path_write, restart = restart,
                      r_stars= r_stars)
    
    code.setup(mode_nbody, n_workers_nbody)
    
    code.evolve_model(t_end = t_end, dt_output = dt_output, dt_snapshot = dt_snapshot,
                      compression_level = 7, max_iter = max_iter, conserve_escaped = conserve_escaped)

    
           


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
    result.add_option("--tend", unit=units.Myr,
                      dest="t_end", type="float", default = 1.|units.Myr,
                      help="End time [%default]") 
    result.add_option("--dt_output", unit=nbody_system.time,
                      dest="dt_output", type="float", default = 1.|nbody_system.time,
                      help="Timestep output print [%default]")
    result.add_option("--dt_snap", unit=nbody_system.time,
                      dest="dt_snapshot", type="float", default=1. | nbody_system.time,
                      help="Timestep snapshot writing [%default]")

    # Nbody properties
    result.add_option("--Nstars",
                      dest="n_stars", type="int", default = 1000,
                      help="Number of stars [%default]")
    result.add_option("--rstars", unit=units.RSun,
                      dest="r_stars", type="float", default = 4.7| units.RSun,
                      help="Initial radius for stars [%default]")
    return result


if __name__ == "__main__":
    print('#########  STARTING AMUSE SIMULATION  ##############')
    o, arguments  = new_option_parser().parse_args()
    main(**o.__dict__)
