# Gravity class

###--- Libraries to be used ---###

import time

from amuse.units import units
from amuse.datamodel import Particles,particles

import numpy as np

# Trunkate function
def truncate(num, decimals=4):
    factor = 10 ** decimals
    return int(num * factor) / factor

##-+-+- The gravity class (better suited to use with bridge) -+-+-##
class Gravity:
    def __init__(self, gravity_code, bodies, t_start=0.|units.yr, path = ''):
        # --- Some configurations
        self.path = path        # Path for writing info files
        self.t_start=t_start    # Actual time of the simulation

        self.code = gravity_code
        self.code.particles.add_particles(bodies)
        self.code.commit_particles()
        
        try:
            self.get_gravity_at_point = self.code.get_gravity_at_point
        except Exception as e:
            print(f'#  Unexpected error: {type(e).__name__} - {e}. Not "get_gravity_at_point" in gravity code')

        try:
            self.get_potential_at_point = self.code.get_potential_at_point
        except Exception as e:
            print(f'#  Unexpected error: {type(e).__name__} - {e}. Not "get_potential_at_point" in gravity code')

        self.kinetic_energy=self.code.kinetic_energy
        self.potential_energy=self.code.potential_energy

        # --- Stopping conditions: collision detection
        self.sc_col=self.code.stopping_conditions.collision_detection
        self.sc_col.enable()

        # --- Local set of nbody particles
        self.local_bodies=Particles(0)
        self.local_bodies.add_particles(bodies)
        self.chan_to_code = self.local_bodies.new_channel_to(self.code.particles)
        self.chan_to_part = self.code.particles.new_channel_to(self.local_bodies)

        # --- Files for writing collisions info
        self.collision_info = open(self.path+"sim_data/collision_info.csv","a")
        self.collision_energy_loss = open(self.path+"sim_data/collision_energy_loss.csv","a")
        
        if self.collision_info.tell() == 0:
            self.collision_info.write('Sim_time_yr,mass_MSun,x_pc,y_pc,z_pc,vx_km_s,vy_km_s,vz_km_s,rad_RSun,index,status'+ '\n')
            self.collision_info.flush()
        
        if self.collision_energy_loss.tell() == 0:
            self.collision_energy_loss.write('Sim_time_yr,Ek_ini_J,Ek_f_J,dif_Ek_perc,Ep_ini_J,Ep_f_J,dif_Ep_perc'+ '\n')
            self.collision_energy_loss.flush()

    @property
    def model_time(self):
        return self.code.model_time
    @property
    def model_name(self):
        return self.code.model_name
    @property
    def parameters(self):
        return self.code.parameters
    @property
    def recommit_particles(self):
        return self.code.recommit_particles
    @property
    def recompute_timesteps(self):
        return self.code.recompute_timesteps    
    @property
    def stop(self):
        return self.code.stop
    @property
    def particles(self):
        return self.code.particles
    @property
    def nbody_particles(self):
        return self.local_bodies
    @property
    def smoothing_eps2(self):
        return self.code.parameters.epsilon_squared

    # evolve_model: time -> None
    # Given a time t > initial_time, the function evolves the system until the time t
    def evolve_model(self, t_end):
        t=time.time()
        print(f'#-# Starting {self.code.model_name} integration...',flush=True)
        count = 0
        while self.code.model_time < t_end:
            if count >= 3:
                print(f'#-# Manual break for loop...', flush=True)
                print(f'#-# Model time {(self.code.model_time + self.t_start).in_(units.yr)} | '
                      f'End time {(t_end + self.t_start).in_(units.yr)}', flush=True)
                break
            time_old = self.code.model_time
            self.code.evolve_model(t_end)
            if self.sc_col.is_set():
                self.chan_to_part.copy()
                self.solve_collision()
                #self.code.recommit_particles

            if self.code.model_time == time_old:
                count += 1
        

        self.chan_to_part.copy()
        t_int = time.time()-t   
        print(f'#-# {self.code.model_name} integration ended after',truncate(t_int),'s',flush=True)
        return

    def solve_collision(self):
        #-- Check mass conservation
        initial_mass = self.particles.total_mass()
        for i in range(len(self.sc_col.particles(0))):
            # First, we find the particles that fulfill the collision criteria, and intersect with local bodies
            particles_in_encounter=Particles(particles=[self.sc_col.particles(0)[i], self.sc_col.particles(1)[i]]) # Particles that fulfill the collision criteria

            #-- Check collision_detection is activated correctly
            distance_position = (particles_in_encounter[0].position - particles_in_encounter[1].position).lengths()
            distance_radius = particles_in_encounter[0].radius + particles_in_encounter[1].radius
            assert distance_position <= distance_radius, f"#-# (coll. error) particles distance {distance_position.in_(units.RSun)} > radius sum {distance_radius.in_(units.RSun)}!"

            bodies_in_encounter=particles_in_encounter.get_intersecting_subset_in(self.local_bodies)
            ep_ini = self.local_bodies.potential_energy()
            ek_ini = self.local_bodies.kinetic_energy()
            
            print('#-# Encounter at t: ', (self.code.model_time + self.t_start).in_(units.yr),
                  ' | Masses: ',particles_in_encounter.mass.in_(units.MSun), flush = True) # Print the time of encounter and masses of the stars
            
            # Second, we differentiate the index of the most massive star (if they have different masses), and save the info
            if max(particles_in_encounter.mass)>min(particles_in_encounter.mass):
                id_mmo = bodies_in_encounter[bodies_in_encounter.mass==bodies_in_encounter.mass.max()].index
                id_to_rm = bodies_in_encounter[bodies_in_encounter.mass==bodies_in_encounter.mass.min()].index
            else:
                id_mmo = max(bodies_in_encounter.index)
                id_to_rm = min(bodies_in_encounter.index)

            #-- Check the particles in the encounter are different
            assert id_mmo != id_to_rm, f"#-# (coll. error) same particles index {id_mmo}, {id_to_rm}!"

            # We save info of the particles
            part_to_del = bodies_in_encounter[bodies_in_encounter.index==id_to_rm]
            part_to_conserve = bodies_in_encounter[bodies_in_encounter.index==id_mmo]

            self.collision_info.write(','.join(map(str, [(self.code.model_time + self.t_start).value_in(units.yr),
                                                         part_to_conserve.mass.value_in(units.MSun)[0],
                                                         part_to_conserve.x.value_in(units.pc)[0],
                                                         part_to_conserve.y.value_in(units.pc)[0],
                                                         part_to_conserve.z.value_in(units.pc)[0],
                                                         part_to_conserve.vx.value_in(units.km/units.s)[0],
                                                         part_to_conserve.vy.value_in(units.km/units.s)[0],
                                                         part_to_conserve.vz.value_in(units.km/units.s)[0],
                                                         part_to_conserve.radius.value_in(units.RSun)[0],
                                                         part_to_conserve.index[0],
                                                         'conserved'])) + '\n');self.collision_info.flush()
            
            self.collision_info.write(','.join(map(str, [(self.code.model_time + self.t_start).value_in(units.yr),
                                                         part_to_del.mass.value_in(units.MSun)[0],
                                                         part_to_del.x.value_in(units.pc)[0],
                                                         part_to_del.y.value_in(units.pc)[0],
                                                         part_to_del.z.value_in(units.pc)[0],
                                                         part_to_del.vx.value_in(units.km/units.s)[0],
                                                         part_to_del.vy.value_in(units.km/units.s)[0],
                                                         part_to_del.vz.value_in(units.km/units.s)[0],
                                                         part_to_del.radius.value_in(units.RSun)[0],
                                                         part_to_del.index[0],
                                                         'deleted'])) + '\n');self.collision_info.flush()
            
            # Third, we update the properties of the particle: conservation of mass, lineal momentum

            new_mass = bodies_in_encounter.total_mass()
            new_pos = bodies_in_encounter.center_of_mass()
            new_vel = bodies_in_encounter.center_of_mass_velocity()
            new_radius = bodies_in_encounter[0].radius*pow(bodies_in_encounter.total_mass().value_in(units.MSun)/
                                                                       bodies_in_encounter[0].mass.value_in(units.MSun),1./3)
            lineal_momentum = bodies_in_encounter.total_momentum().lengths()

            self.local_bodies[self.local_bodies.index == id_mmo].mass = new_mass
            self.local_bodies[self.local_bodies.index==id_mmo].position = new_pos
            self.local_bodies[self.local_bodies.index==id_mmo].velocity = new_vel
            self.local_bodies[self.local_bodies.index==id_mmo].radius = new_radius
            new_linear_momentum = self.local_bodies[self.local_bodies.index == id_mmo].total_momentum().lengths()

            #-- Check linear momentum conservation
            assert abs(new_linear_momentum - new_linear_momentum)/min(new_linear_momentum, new_linear_momentum) < 0.001, \
                f'#-# (coll. error) linear momentum not conserved {lineal_momentum} (before), {new_linear_momentum} (after)!'
            
            # Finally, delete the absorbed particle
            self.code.particles.remove_particles(part_to_del.get_intersecting_subset_in(self.code.particles))
            self.local_bodies.remove_particle(part_to_del.get_intersecting_subset_in(self.local_bodies))
            self.chan_to_code.copy()

            # -- Check mass conservation
            assert abs(initial_mass - self.local_bodies.total_mass())/min(initial_mass, self.local_bodies.total_mass()) <= .001, \
                f"#-# (coll. error) total mass not conserved {initial_mass.in_(units.MSun)}, {self.local_bodies.total_mass().in_(units.MSun)}!"

            ep_f = self.local_bodies.potential_energy()
            ek_f = self.local_bodies.kinetic_energy()

            self.collision_energy_loss.write(','.join(map(str, [(self.code.model_time + self.t_start).value_in(units.yr),
                                                                ek_ini.value_in(units.J),
                                                                ek_f.value_in(units.J),
                                                                100*(ek_ini - ek_f)/ek_ini,
                                                                ep_ini.value_in(units.J),
                                                                ep_f.value_in(units.J),
                                                                100*(ep_ini - ep_f)/ep_ini])) + '\n');self.collision_info.flush()
        
        return