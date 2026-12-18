"""Adapter around an AMUSE N-body code with sticky-sphere collisions.

``Gravity`` wraps an already initialized AMUSE gravity code (``ph4``) and
adds collision detection and merging on top of its integrator.
The code's own particle set (``particles``) is the state used for the
integration; ``local_bodies`` (``nbody_particles``) is a local copy used as a
writable staging area during a collision. Two AMUSE channels keep them
synchronized: code to local after each evolution step, and local to code
after a merge.

Collisions use a sticky-sphere approximation: the pair is merged into the
more massive particle (larger index if masses are equal), conserving total
mass and linear momentum. The survivor takes the center-of-mass position and
velocity, and its radius is rescaled assuming constant density. Collision
events and the kinetic and potential energies before and after the merge
(an energy-loss row) are appended to
``<path>sim_data/collision_info.csv`` and
``<path>sim_data/collision_energy_loss.csv``.

Units and time
--------------
Particle attributes are AMUSE quantities; the converter given to the wrapped
code defines the mapping to SI. ``t_start`` is the absolute initial epoch
[yr]: after the particles are committed, ``__init__`` calls
``code.set_time(t_start)``, so the wrapped code's ``model_time`` and all
stored/printed timestamps are absolute. ``evolve_model`` takes ``t_end`` as an
absolute target time in that same coordinate.

Notes
-----
- The wrapped code must provide ``set_time``; it is called in ``__init__``
  after ``commit_particles()``.
- ``path`` must end with ``/`` and ``<path>sim_data/`` must already exist;
  the driver classes create it before instantiating ``Gravity``.
- ``local_bodies`` gets an ``index`` channel numbered from 1 when the input
  ``bodies`` do not provide one; collision handling uses it to identify
  particles.
- Local imports require the working directory to be ``Codes/`` for
  ``Ph4_Gravity.py``; ``NewTiger.py`` imports the module as ``Codes.Gravity``.
- ``kinetic_energy`` and ``potential_energy`` are properties delegating to
  the wrapped code, so they return the current energies.
- The linear-momentum assertion in ``solve_collision`` compares the
  post-merge momentum with the pre-merge total using a relative tolerance of
  1e-3 (on magnitudes, so a change of direction alone is not detected).
- Collision energies are read from the wrapped code through the
  ``potential_energy`` and ``kinetic_energy`` properties. The potential is
  the code's softened potential; PH4 adds an internal ``_TINY_ = 2**-52``
  term to the squared distance (with the 1 pc converter this is an effective
  constant floor of ``0.437 RSun**2``), so it differs from the unsoftened
  Newtonian potential. Reading these properties can trigger the automatic
  ``synchronize_model`` transition to ``RUN``.
- If the wrapped code does not advance its ``model_time``, ``evolve_model``
  aborts after three such steps and can return before ``t_end``.
"""

###--- Libraries to be used ---###

import time

from amuse.units import units
from amuse.datamodel import Particles

import numpy as np


def truncate(num, decimals=4):
    """Truncate a float toward zero to the given number of decimals.

    Parameters
    ----------
    num : float
        Value to truncate; used here for elapsed times [s].
    decimals : int, optional
        Number of decimal places kept. Defaults to 4.

    Returns
    -------
    float
        Truncated value. Unlike ``round``, this never rounds up.
    """
    factor = 10 ** decimals
    return int(num * factor) / factor

# FROZEN: imported by Codes/Ph4_Gravity.py, Codes/Bridge/NewTiger.py
# - do not rename or remove
class Gravity:
    """Adapter around an AMUSE N-body code with sticky-sphere collisions.

    The wrapped code performs the integration and owns the authoritative
    particle set (``particles``). ``nbody_particles`` is a local, writable
    copy synchronized through two AMUSE channels: code to local after each
    evolution step and local to code after a collision merge.

    Attributes
    ----------
    code : AMUSE code
        The wrapped gravity code.
    local_bodies : Particles
        Local copy of the code particles, exposed as ``nbody_particles``.
    path : str
        Output directory prefix, ending with ``/``.

    Notes
    -----
    ``kinetic_energy`` and ``potential_energy`` are properties that read the
    current energies from the wrapped code. The absolute epoch is passed to
    the code with ``set_time`` during construction; it is not stored as an
    attribute.
    """

    def __init__(self, gravity_code, bodies, t_start=0.|units.yr, path = ''):
        """Initialize the wrapped code, channels and collision logs.

        Parameters
        ----------
        gravity_code : AMUSE code
            Initialized N-body code (e.g. ``ph4``) providing ``particles``,
            ``model_time``, ``model_name``, ``parameters``,
            ``kinetic_energy``, ``potential_energy``,
            ``stopping_conditions.collision_detection`` and ``stop``.
            ``get_gravity_at_point`` and ``get_potential_at_point`` are
            optional and only bound when available. It must also provide
            ``set_time``, called after the particles are committed.
        bodies : Particles
            Stellar particles to add to the code. Must provide ``position``,
            ``velocity``, ``mass`` and ``radius`` as AMUSE quantities. If
            ``index`` is missing, ``local_bodies`` receives ``1..N``.
        t_start : Quantity, optional
            Absolute initial epoch [yr], applied with
            ``code.set_time(t_start)`` after ``commit_particles()``. Defaults
            to ``0. | units.yr``.
        path : str, optional
            Prefix for the output files. Must end with ``/`` and point to a
            directory that already contains ``sim_data/``.

        Raises
        ------
        FileNotFoundError
            If ``<path>sim_data/`` does not exist when the logs are opened.

        Notes
        -----
        Adds ``bodies`` to the code and commits them, sets the absolute code
        time with ``code.set_time(t_start)``, binds the optional gravity-field
        methods, enables ``collision_detection``, builds ``local_bodies``
        (creating ``index`` if absent) and the two channels, and opens the
        collision CSV files in append mode. Headers are written only when a
        file is empty.
        """
        # --- Some configurations
        self.path = path        # Path for writing info files

        self.code = gravity_code
        self.code.particles.add_particles(bodies)
        self.code.commit_particles()
        self.code.set_time(t_start)
        
        # Optional gravity-field interface: not all codes expose it.
        try:
            self.get_gravity_at_point = self.code.get_gravity_at_point
        except Exception as e:
            print(f'#  Unexpected error: {type(e).__name__} - {e}. Not "get_gravity_at_point" in gravity code')

        try:
            self.get_potential_at_point = self.code.get_potential_at_point
        except Exception as e:
            print(f'#  Unexpected error: {type(e).__name__} - {e}. Not "get_potential_at_point" in gravity code')

        # --- Stopping conditions: collision detection
        self.sc_col=self.code.stopping_conditions.collision_detection
        self.sc_col.enable()

        # --- Local set of nbody particles
        # Channels match particles by key, so they survive particle removal
        # during a collision.
        self.local_bodies=Particles(0)
        self.local_bodies.add_particles(bodies)
        if not hasattr(self.local_bodies, 'index'):
            self.local_bodies.index = np.arange(1, len(self.local_bodies) + 1)
        
        self.chan_to_code = self.local_bodies.new_channel_to(self.code.particles)
        self.chan_to_part = self.code.particles.new_channel_to(self.local_bodies)

        # --- Files for writing collisions info
        self.collision_info = open(self.path+"sim_data/collision_info.csv","a")
        self.collision_energy_loss = open(self.path+"sim_data/collision_energy_loss.csv","a")

        # Append mode: write headers only when the files are empty.
        if self.collision_info.tell() == 0:
            self.collision_info.write('Sim_time_yr,mass_MSun,x_pc,y_pc,z_pc,vx_km_s,vy_km_s,vz_km_s,rad_RSun,index,status'+ '\n')
            self.collision_info.flush()
        
        if self.collision_energy_loss.tell() == 0:
            self.collision_energy_loss.write('Sim_time_yr,Ek_ini_J,Ek_f_J,dif_Ek_perc,Ep_ini_J,Ep_f_J,dif_Ep_perc'+ '\n')
            self.collision_energy_loss.flush()
    
    @property
    def kinetic_energy(self):
        """Current total kinetic energy of the wrapped code."""
        return self.code.kinetic_energy

    @property
    def potential_energy(self):
        """Current total potential energy of the wrapped code."""
        return self.code.potential_energy
    
    @property
    def model_time(self):
        """Current model time of the wrapped code (AMUSE quantity)."""
        return self.code.model_time
    @property
    def model_name(self):
        """Name of the wrapped code (e.g. ``'ph4'``)."""
        return self.code.model_name
    @property
    def parameters(self):
        """Parameter object of the wrapped code."""
        return self.code.parameters
    @property
    def recommit_particles(self):
        """Bound ``recommit_particles`` method of the wrapped code.

        Exposed through a property, so it is called as
        ``gravity.recommit_particles()``. On ``ph4`` it is only valid from
        the ``UPDATE`` state and is not needed after a channel copy.
        """
        return self.code.recommit_particles
    @property
    def recompute_timesteps(self):
        """Bound ``recompute_timesteps`` method of the wrapped code."""
        return self.code.recompute_timesteps    
    @property
    def stop(self):
        """Bound ``stop`` method of the wrapped code."""
        return self.code.stop
    @property
    def particles(self):
        """Particle set owned by the wrapped code."""
        return self.code.particles
    @property
    def nbody_particles(self):
        """Local copy of the code particles used during collisions."""
        return self.local_bodies
    @property
    def channel_code_to_local(self):
        """Channel copying wrapped-code particles into ``local_bodies``."""
        return self.chan_to_part
    @property
    def channel_local_to_code(self):
        """Channel copying ``local_bodies`` into the wrapped code."""
        return self.chan_to_code
    @property
    def smoothing_eps2(self):
        """Squared softening length ``epsilon_squared`` of the code."""
        return self.code.parameters.epsilon_squared

    def evolve_model(self, t_end):
        """Evolve the wrapped code to ``t_end`` and resolve collisions.

        Parameters
        ----------
        t_end : Quantity
            Absolute target time in the code's time coordinate, e.g.
            ``0.5 | units.Myr``.

        Returns
        -------
        None
            The local particle set is updated in place.

        Notes
        -----
        The code is advanced until its ``model_time`` reaches or exceeds
        ``t_end``. When the collision stopping condition is set after a
        step, the code particles are copied to ``local_bodies`` and
        ``solve_collision`` merges the pair. A counter is incremented each
        time the code does not advance; once it reaches 3 the loop is
        aborted with a diagnostic and the method can return with
        ``model_time`` slightly before ``t_end``.
        """
        t=time.time()
        print(f'#-# Starting {self.code.model_name} integration...',flush=True)
        # Abort if the code stops advancing, to avoid an infinite loop.
        count = 0
        while self.code.model_time < t_end:
            if count >= 3:
                print(f'#-# Manual break for loop...', flush=True)
                print(f'#-# Model time {self.code.model_time.in_(units.yr)} | '
                      f'End time {t_end.in_(units.yr)}', flush=True)
                break
            time_old = self.code.model_time
            self.code.evolve_model(t_end)
            if self.sc_col.is_set():
                # Refresh the local copy before merging; solve_collision pushes
                # the merged state back to the code through chan_to_code.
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
        """Merge all pairs reported by the collision stopping condition.

        Reads the pairs from ``collision_detection.particles(0)`` and
        ``particles(1)``. For each pair the more massive particle is kept
        (the larger index if masses are equal); its mass becomes the sum of
        both masses, its position and velocity become the center of mass and
        center-of-mass velocity of the pair, and its radius is rescaled as
        ``r_0 * (m_total / m_0)**(1/3)`` assuming constant density, where
        ``[0]`` is the first particle of the stopping-condition pair. The
        other particle is removed from the code and from ``local_bodies``.

        Returns
        -------
        None
            Modifies ``local_bodies`` and the code's particle set in place.

        Notes
        -----
        - The surviving and deleted particles are appended to
          ``collision_info.csv`` before the merge.
        - The kinetic and potential energy of the wrapped code before and
          after the merge are appended to ``collision_energy_loss.csv``.
          They are read from ``self.potential_energy`` and
          ``self.kinetic_energy``, which delegate to the PH4 code (softened
          potential, including PH4's ``_TINY_ = 2**-52`` floor in the squared
          distance). Reading them from ``EVOLVED`` or ``CHANGED`` triggers
          the automatic ``synchronize_model`` transition to ``RUN``; do not
          read them while the code is in state ``UPDATE``.
        - Mass conservation is checked with a relative tolerance of 1e-3.
        - The linear-momentum assertion compares the magnitude of the
          survivor's momentum after the merge with the pair's total momentum
          before it, with tolerance ``1e-3 * max(before, after)``. Comparing
          magnitudes does not detect a change of direction.
        - The radius scaling uses particle ``[0]`` of the pair, whose order
          comes from the stopping condition, so the reference radius is not
          necessarily that of the surviving particle.
        """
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
            ep_ini = self.potential_energy
            ek_ini = self.kinetic_energy
            
            print('#-# Encounter at t: ', self.code.model_time.in_(units.yr),
                  ' | Masses: ',particles_in_encounter.mass.in_(units.MSun), flush = True) # Print the time of encounter and masses of the stars
            
            # Second, we differentiate the index of the most massive star (if they have different masses), and save the info
            # Keep the most massive particle; ties go to the larger index.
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

            self.collision_info.write(','.join(map(str, [self.code.model_time.value_in(units.yr),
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
            
            self.collision_info.write(','.join(map(str, [self.code.model_time.value_in(units.yr),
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
            # Survivor gets summed mass, center-of-mass position and velocity,
            # and a constant-density radius scaling from particle [0].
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
            assert abs(new_linear_momentum - lineal_momentum) <= 1e-3 * max(lineal_momentum, new_linear_momentum), \
                f'#-# (coll. error) linear momentum not conserved {lineal_momentum} (before), {new_linear_momentum} (after)!'
            
            # Finally, delete the absorbed particle
            self.code.particles.remove_particles(part_to_del.get_intersecting_subset_in(self.code.particles))
            self.local_bodies.remove_particle(part_to_del.get_intersecting_subset_in(self.local_bodies))
            # Push the merged local state to the code. After a collision stop,
            # ph4 block-timestep particles are at staggered times; the code
            # enters state CHANGED and AMUSE calls synchronize_model (syncing
            # all particles to the system time) on the next evolve_model.
            self.chan_to_code.copy()

            # -- Check mass conservation
            assert abs(initial_mass - self.local_bodies.total_mass())/min(initial_mass, self.local_bodies.total_mass()) <= .001, \
                f"#-# (coll. error) total mass not conserved {initial_mass.in_(units.MSun)}, {self.local_bodies.total_mass().in_(units.MSun)}!"

            ep_f = self.potential_energy
            ek_f = self.kinetic_energy

            self.collision_energy_loss.write(','.join(map(str, [self.code.model_time.value_in(units.yr),
                                                                ek_ini.value_in(units.J),
                                                                ek_f.value_in(units.J),
                                                                100*(ek_ini - ek_f)/ek_ini,
                                                                ep_ini.value_in(units.J),
                                                                ep_f.value_in(units.J),
                                                                100*(ep_ini - ep_f)/ep_ini])) + '\n')
            self.collision_energy_loss.flush()
        return