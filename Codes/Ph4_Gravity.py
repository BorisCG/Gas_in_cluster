"""Standalone PH4 simulation of a truncated Plummer star cluster.

Drives one AMUSE ``ph4`` code through the ``Gravity`` adapter
(``Codes/Gravity.py``): generates initial conditions, advances the system in
chunks, delegates sticky-sphere collision handling to ``Gravity``, detects
escaping stars, and writes HDF5 snapshots plus CSV logs.

Physics
-------
- Initial stars: ``amuse.ic.plummer.new_plummer_model`` with
  ``radius_cutoff=3.35``, ``mass_cutoff=0.95535`` and ``do_scale=True``.
  Both cutoffs select the same truncation (~95.5 % of the mass is kept); the
  model is then mapped to SI with ``nbody_to_si(total_mass, r_scale)``.
  AMUSE produces equal masses, so the later ``mass = total_mass / n_stars``
  override found in older versions was redundant.
- Gravity: ``ph4`` with softening ``epsilon_squared = (0.05 RSun)**2``,
  ``force_sync=True`` and ``timestep_parameter=0.01``.
- Collisions: sticky-sphere merges with mass and linear momentum conservation,
  implemented in ``Gravity.solve_collision``.
- Ejections (``check_escaping``): N-body6xx-like criterion. A star is flagged
  as escaped when it is beyond the out-of-box distance, has positive total
  specific energy relative to the density-weighted core velocity (kinetic >
  |potential|), moves outward (``(r - r_core) . (v - v_core) > 0``), and its
  pair potential with its nearest neighbour is less than 1 % of the pair
  internal kinetic energy (so removing it would not perturb that neighbour).
  Escape checks start after ``25 * t_relax`` to avoid flagging stars during
  core collapse. The binary-neighbour refinement (skip a binary neighbour and
  retry the next closest) is not implemented.
- Core frame: the density-weighted core position/velocity comes from
  ``core_center_vel`` (``Codes/core_center_vel.py``), which weights particles
  by the inverse cube of their k-th nearest-neighbour distance so that a
  distant escaping star cannot drag the core centre (as a plain centre of mass
  would).

Files and time convention
-------------------------
All outputs go under ``<path>`` (must end with ``/``):
- ``stars_0``, ``stars_<N>``: HDF5 snapshots (AMUSE ``write_set_to_file``).
- ``restart_stars``: HDF5 checkpoint written by ``restart_codes`` (not read
  automatically by ``setup``, which resumes from the last ``stars_<N>``).
- ``sim_data/snapshot_info.csv`` and ``sim_data/escaping_info.csv``: see
  ``docs/reference/output-files.md``.
- ``sim_data/Initial_parameters.txt``: PH4 parameter dump.
- ``sim_data/collision_info.csv`` and ``sim_data/collision_energy_loss.csv``:
  written by ``Gravity``.

The PH4 code always starts at ``model_time = 0``; absolute epoch time is kept
in ``self.time_simulation`` and added to ``model_time`` whenever times are
printed or written.

Notes
-----
- The local imports require the working directory to be ``Codes/`` (or the
  script directory on ``sys.path``).
- ``sys.path.append('/home/bcuevas/')`` is a legacy cluster path; it is
  harmless when the directory does not exist.
- See ``docs/codes/ph4_gravity.md`` for the runtime checks and known
  limitations (escape criteria, restart timing, parameter dump warnings).
"""

###--- Libraries to be used ---###
import sys
# Legacy cluster path; harmless when it does not exist.
sys.path.append('/home/bcuevas/')

from Gravity import Gravity
from amuse.ic import plummer

from amuse.datamodel import Particles
from amuse.units import units, constants, nbody_system, quantities
from amuse.community.ph4.interface import ph4
from amuse.io import write_set_to_file, read_set_from_file

import os,time
import numpy as np
from pandas import read_csv

from core_center_vel import core_center_vel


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
        Truncated value.
    """
    factor = 10 ** decimals
    return int(num * factor) / factor


def core_center_corevel(particles, k = 6):
    """Compute the density-weighted core position and velocity.

    Wrapper around ``core_center_vel`` that passes AMUSE quantities.

    Parameters
    ----------
    particles : Particles
        Particle set with ``x``, ``y``, ``z``, ``vx``, ``vy``, ``vz`` and
        ``mass`` quantities.
    k : int, optional
        Neighbour order for the inverse-distance-cubed weights. Defaults to 6.

    Returns
    -------
    tuple of VectorQuantity
        Core center (unit ``pc``) and core velocity (unit ``km/s``; this is
        the fixed output unit of ``core_center_vel``'s unit-aware branch).
    """
    center, velocity = core_center_vel(particles.x,
                                       particles.y,
                                       particles.z,
                                       particles.vx,
                                       particles.vy,
                                       particles.vz,
                                       particles.mass,
                                       k_neighbors=k, 
                                       unit = units.pc)
    return center, velocity

###############################################################################################################################
######################################################### Super Class #########################################################
#_____________________________________________________________________________________________________________________________#

class Ph4Gravity:
    """Standalone PH4 N-body simulation of a star cluster.

    Attributes
    ----------
    converter : nbody_system.nbody_to_si
        Unit converter defined by ``total_mass`` and ``r_scale``.
    particles : Particles
        Driver particle set. After ``setup`` it contains the attributes
        ``radius``, ``index``, ``escaped`` and the PH4-derived channels.
    stars_code : Gravity
        Wrapped PH4 code and collision handler, created by ``initialize_code``.
    time_simulation : Quantity
        Absolute epoch time [yr] of the current state.
    last_snap : int
        Index of the most recent snapshot ``stars_<N>``.
    status : str
        ``'None'``, ``'Initialized'`` or ``'Restarted'``.
    """

    def __init__(self,
                 total_mass,
                 r_scale,
                 n_stars,
                 path_write,
                 restart = False,
                 r_stars =1. | units.RSun):
        """Configure the simulation and open the output logs.

        Parameters
        ----------
        total_mass : Quantity
            Total stellar mass; with ``r_scale`` defines the nbody-to-SI
            converter.
        r_scale : Quantity
            Length scale (~virial radius) for the converter.
        n_stars : int
            Number of star particles.
        path_write : str
            Output directory prefix. Must end with ``/``; the code appends
            ``stars_*`` and ``sim_data/...`` directly.
        restart : bool, optional
            If True, ``setup`` resumes from the last ``stars_<N>`` file.
        r_stars : Quantity, optional
            Stellar radius assigned to every particle (default
            ``1. | units.RSun``).

        Notes
        -----
        Creates ``<path>sim_data`` and opens ``escaping_info.csv``,
        ``snapshot_info.csv`` and ``Initial_parameters.txt`` in append mode.
        Headers are written only when a file is empty.
        """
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
        """Initialize particles, the PH4 code and the particle channels.

        Parameters
        ----------
        mode_nbody : str, optional
            PH4 execution mode (``'cpu'`` or ``'gpu'``). Defaults to ``'cpu'``.
        n_workers_nbody : int, optional
            Number of PH4 workers in CPU mode. Forced to 1 in GPU mode.

        Notes
        -----
        With ``self.restart=True``, reads the last ``stars_<N>`` snapshot
        (ordered by filename length), requires the ``radius`` and ``index``
        channels, and takes the epoch from the HDF5 timestamp. Otherwise calls
        ``initialize_plummer_model`` and writes ``stars_0``.

        Then calls ``initialize_code``, creates three AMUSE channels, copies
        all attributes from gravity particles to ``self.particles``, writes the
        ``snapshot_info.csv`` header if needed, and calls ``print_stats``.
        """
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
        """Create the initial truncated Plummer particle set and write ``stars_0``.

        Notes
        -----
        AMUSE ``plummer.new_plummer_model`` truncates the Plummer model at
        ``mass_cutoff = min(mass_cutoff, fraction(radius_cutoff))``, where
        ``fraction(r) = rfrac**3 / (1 + rfrac**2)**1.5`` and
        ``rfrac = r * 16 / (3 * pi)``. With ``radius_cutoff=3.35`` this
        fraction is ~0.9553, matching ``mass_cutoff=0.95535``: the outer
        ~4.5 % of the infinite Plummer mass is discarded. ``do_scale=True``
        rescales the truncated set to standard nbody units (virial
        equilibrium) and ``convert_nbody=self.converter`` maps it to SI, so
        masses are already equal to ``total_mass / n_stars``.
        """
        self.particles = plummer.new_plummer_model(self.n_stars, convert_nbody=self.converter, do_scale=True,
                                                   radius_cutoff=3.35, mass_cutoff=0.95535)
        self.particles.radius = self.r_stars
        self.particles.index = np.arange(len(self.particles)) + 1
        self.particles.escaped = False
        self.particles.move_to_center()
        self.last_snap = 0
        write_set_to_file(self.particles, self.path + 'stars_0', format='hdf5', timestamp=0 | units.yr,
                          compression=True, compression_opts=7, close_file=True, overwrite_file=True)
        return

    def initialize_code(self, mode_nbody = 'cpu', n_workers_nbody = 8):
        """Create and configure the PH4 code, then wrap it in ``Gravity``.

        Parameters
        ----------
        mode_nbody : str, optional
            PH4 execution mode (``'cpu'`` or ``'gpu'``). Defaults to ``'cpu'``.
        n_workers_nbody : int, optional
            Number of PH4 workers in CPU mode (forced to 1 in GPU mode).

        Notes
        -----
        Parameters must be set *after* ``initialize_code()`` because PH4
        resets them when initialized. ``Gravity`` adds the particles, commits
        them, enables collision detection and creates the local copy used for
        collision handling.
        """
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
    
    def print_parameters_nbody(self):
        """Append the PH4 parameter list to ``Initial_parameters.txt``.

        Notes
        -----
        Iterates over ``self.stars_code.parameters.__dir__()``; parameters that
        can be read are written as ``name: value``, others only as ``name``.
        The file is appended, not rewritten, and this method is called at the
        start of every ``evolve_model`` run, so repeated calls (including
        after restarts) duplicate the dump. No timestamp is recorded. Some
        unconverted parameter values can trigger AMUSE overflow warnings.
        """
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
        """Print a summary of the initialized system to stdout.

        Notes
        -----
        Reads PH4 private option ``_options['mode']`` and ``n_workers_nbody``,
        so it should be called after ``initialize_code``. Prints total mass,
        particle masses/radii, virial radius, code mode, timesteps, softening
        and epoch time.
        """
        print('#####################################',flush=True)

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
        """Write a checkpoint and re-create the PH4 wrapper and channels.

        Parameters
        ----------
        t_now : Quantity
            Absolute epoch time [yr] stored as the timestamp of
            ``restart_stars``.

        Notes
        -----
        Intended to work around memory growth during long runs. Writes
        ``<path>restart_stars`` (not read automatically by ``setup``), stops
        the ``Gravity``/PH4 code, rebuilds it with ``initialize_code`` (new
        PH4 ``model_time = 0``), and recreates the three channels. It does not
        update ``self.time_simulation`` (the caller in ``evolve_model``
        already tracks the absolute time) and does not call
        ``copy_all_attributes()`` on the recreated gravity-to-stars channel.
        The previous ``Gravity`` CSV handles are left for garbage collection;
        the new instance reopens them in append mode without duplicating
        headers.
        """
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
        """Flag or delete stars that satisfy the escape criteria.

        Parameters
        ----------
        t_start : Quantity
            Absolute epoch offset [yr] added to ``stars_code.model_time``
            when writing ``escaping_info.csv``.
        conserve_escaped : bool, optional
            If True (default), escaped particles stay in the code and are
            marked with ``escaped = True``. If False, they are removed from
            ``self.particles``, ``nbody_particles`` and the code particles.

        Returns
        -------
        bool
            True if at least one particle was flagged as escaped.

        Notes
        -----
        Works on ``bounded = particles[escaped == False]``; returns False if
        there are 3 or fewer bounded particles. Updates
        ``out_of_box_distance = max(10 * bounded.virial_radius(), previous)``
        (so the boundary never shrinks) and computes the core position and
        velocity with ``core_center_corevel(bounded, k=7)``.

        Candidate selection outside the box:
        - positive total specific energy relative to the core velocity:
          ``0.5 * |v - v_core|**2 > |potential_in_code|``, where
          ``potential_in_code`` is PH4's softened specific potential;
        - outward motion: ``(r - r_core) . (v - v_core) > 0``.

        Then each candidate is compared with its nearest neighbour (search
        over ``self.particles``): the pair potential energy is computed with
        the PH4 softening ``smoothing_eps2`` and compared with the pair
        internal kinetic energy in the pair center-of-mass frame. A star is
        marked escaped when ``|Epot| / Ekin <= 0.01``, i.e. it moves fast
        enough relative to its neighbour that removing it should not affect
        it (N-body6xx-like criterion).

        Known limitations: the nearest-neighbour search includes already
        escaped particles when ``conserve_escaped=True``; ``Ekin == 0`` is
        not guarded; there is no special treatment when the nearest neighbour
        belongs to a binary (no retry with the next neighbour); escaped flags
        are never cleared (no re-entry); deleting particles removes their
        mass, momentum and potential without bookkeeping; the CSV columns
        ``Epot`` and ``Ek`` log ``i.potential()`` (unsoftened) and
        ``i.specific_kinetic_energy()`` (origin frame), not the selection
        quantities.
        """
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
        out_of_box = bounded[(bounded.position-core_cent).lengths()>=self.out_of_box_distance]

        if out_of_box.is_empty():
            print('(Esc) no stars out', flush=True)
            return escaped
        
        # Second, We look at the unbound particles
        for pout in out_of_box:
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
                Epot_nneighbour = two_particles.potential_energy(self.stars_code.smoothing_eps2)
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
        """Write the header or one row of ``sim_data/snapshot_info.csv``.

        Parameters
        ----------
        t_start : Quantity, optional
            Absolute epoch offset [yr] added to the code's ``model_time``.
        initialize : bool, optional
            If True, write only the header when the file is empty.

        Notes
        -----
        Columns: ``N_Snap,Time_nbody_yr,min_stars_tstep_yr,
        max_stars_tstep_yr,block_tsteps,sync_time_s,total_steps``.
        """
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
    
    def evolve_model(self, t_end = 1e4 | units.yr, dt_output = 1 | nbody_system.time, 
                     dt_snapshot = 1 | nbody_system.time, compression_level = 7, max_iter = 200, 
                     conserve_escaped = True):
        """Run the simulation loop until ``t_end``.

        Parameters
        ----------
        t_end : Quantity, optional
            Absolute end time [yr]; compared with ``t_start + t_now``.
        dt_output : Quantity, optional
            Evolution chunk per loop; converted with ``converter.to_si`` and
            then expressed in ``yr``.
        dt_snapshot : Quantity, optional
            Snapshot cadence; converted the same way.
        compression_level : int, optional
            HDF5 compression level passed to ``write_set_to_file`` (default 7).
        max_iter : int, optional
            Number of loop iterations before ``restart_codes`` is called
            (default 200).
        conserve_escaped : bool, optional
            Passed to ``check_escaping``; if False, escaped particles are
            deleted from both particle sets.

        Notes
        -----
        Prints the run configuration and PH4 parameter dump, converts the time
        steps, and computes
        ``t_cross = sqrt((2 * r_scale)**3 / (G * total_mass))`` and
        ``t_relax = 0.1 * n_stars * t_cross / log(n_stars)``. The escape
        check is only executed when ``t_start + t_now >= 25 * t_relax``, to
        avoid flagging stars during core collapse (which typically occurs
        around 20-25 relaxation times). If the run starts after that time,
        the last out-of-box distance is recovered from
        ``escaping_info.csv``.

        Each loop iteration: restarts codes if ``iterations >= max_iter``;
        stops if a ``STOP`` file exists in the current working directory;
        advances ``Gravity.evolve_model(t_now + dt_output)`` and copies the
        gravity-to-stars channel; calls ``synchronize_model`` if available;
        runs ``check_escaping`` when the relaxation gate is satisfied; writes
        ``stars_<last_snap>`` and a ``snapshot_info.csv`` row when
        ``model_time >= t_evolve``; updates ``self.time_simulation`` and
        prints energies, timings and the absolute time. At the end it stops
        the code. A final snapshot is not forced on exit.

        Known quirks: the snapshot test is an exact ``>=`` comparison, so the
        first snapshot after a ``max_iter`` restart can be delayed by one
        loop because of floating-point rounding; ``t_end`` is not converted
        through ``converter.to_si`` and must be an absolute physical time.
        """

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
        t_rel_factor = 25 # Start escape checks after 25 initial t_relax (core collapse).

        # --- Relaxation timescale for checking escapers
        # First, we check relaxation timescale for ligated stars
        R_cluster = self.r_scale*2
        t_cross = (R_cluster ** 3 / (constants.G * self.total_mass)).sqrt()
        t_relax = 0.1 * self.n_stars * t_cross / np.log(self.n_stars)

        # Before the escape-check epoch, arm the first check; after it, start
        # checking immediately and recover the last out-of-box distance.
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
            if t_start + t_now >= t_relax * t_rel_factor:
                # If first escape, let escape just a few stars
                if first_check_escapers:
                    first_check_escapers = False
                    self.out_of_box_distance = self.particles.virial_radius()*10
                    print(f'#-# First out of box distance: {self.out_of_box_distance.in_(units.pc)}')

                t_check_esc = time.time()
                if self.check_escaping(t_start=t_start, conserve_escaped=conserve_escaped): actions += ' stars esc |'
                t_check_esc = time.time() - t_check_esc

            # ---- Write snapshot
            # NOTE: exact comparison; after a restart a boundary value can be
            # missed because of floating-point rounding (one loop late).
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
            
            # ---- Print runtime information after every loop iteration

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
    """Run a standalone Ph4Gravity simulation.

    Parameters
    ----------
    total_mass : Quantity
        Total stellar mass.
    r_scale : Quantity
        Length scale (~virial radius) used by the converter.
    n_stars : int
        Number of stars.
    path_write : str
        Output directory prefix; must end with ``/``.
    restart : bool, optional
        Resume from the last ``stars_<N>`` snapshot (default True).
    r_stars : Quantity, optional
        Initial stellar radius (default ``4.7 | units.RSun``).
    mode_nbody : str, optional
        PH4 mode (``'cpu'`` or ``'gpu'``).
    n_workers_nbody : int, optional
        Number of CPU workers.
    t_end : Quantity, optional
        Absolute end time (default ``5e5 | units.yr``).
    dt_output, dt_snapshot : Quantity, optional
        Evolution and snapshot steps (default ``1 | nbody_system.time``).
    max_iter : int, optional
        Loop iterations before ``restart_codes`` (default 200).
    seed : int, optional
        Seed for the global NumPy RNG (default 2025).
    conserve_escaped : bool, optional
        Keep escaped stars in the code (default False).

    Notes
    -----
    The defaults differ from ``new_option_parser`` (CLI defaults: restart 0,
    ``t_end = 1 Myr``) and from ``Ph4Gravity`` (``restart=False``,
    ``r_stars = 1 RSun``).
    """
    print('Random seed: ', seed, flush = True)
    np.random.seed(seed)
    
    code = Ph4Gravity(total_mass, r_scale, n_stars, path_write, restart = restart,
                      r_stars= r_stars)
    
    code.setup(mode_nbody, n_workers_nbody)
    
    code.evolve_model(t_end = t_end, dt_output = dt_output, dt_snapshot = dt_snapshot,
                      compression_level = 7, max_iter = max_iter, conserve_escaped = conserve_escaped)

    
           


def new_option_parser():   
    """Build the command-line option parser for the standalone script.

    Options include output path and restart flag, PH4 mode/workers, loop
    restart count, random seed, system mass/scale, end time, output and
    snapshot steps, star count and stellar radius. Units are handled by
    AMUSE's ``OptionParser`` (``--Mtot`` in MSun, ``--rscale`` in pc,
    ``--tend`` in Myr, time steps in nbody time, ``--rstars`` in RSun).
    """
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
