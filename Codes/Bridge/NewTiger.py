"""Coupled SPH + N-body simulation of protostars in a gas cloud.

The simulation combines three components:

- ``Fi`` (AMUSE SPH code) for the self-gravitating, hydrodynamical gas;
- ``ph4`` (AMUSE N-body code), wrapped by ``Gravity``, for the stars
  (including sticky-sphere collisions);
- ``Bridge`` (``Codes/Bridge/Bridge.py``) for the second-order
  kick-drift-kick (KDK) gravitational coupling between gas and stars.

Each bridge step performs an independent drift of both codes and kicks by
``dt/2`` at each side (kick-drift-kick). During the stellar drift, collisions
are resolved by ``Gravity``. After each KDK step the driver checks code
synchronization, flags escaping stars, updates the adaptive bridge timestep
and writes snapshots/logs. The bridge timestep is the Fi timestep; PH4 uses
its own block timesteps.

Time and timesteps
------------------
The simulation uses absolute time. Fi starts at
``begin_time = time_simulation`` (set while Fi is in ``INITIALIZED`` before
particles are added) and PH4 starts at the same epoch because ``Gravity``
applies ``set_time(t_start)`` after committing particles. ``calculate_dt``
adjusts the bridge timestep from the gas free-fall time and Courant-like
gas/star crossing times, quantized to powers of two of the n-body time unit.

Coupling channels
-----------------
The stellar channels are exposed as properties on the driver:
``chan_nb_stars`` is ``stars_code.channel_code_to_local`` (PH4 particles to
the local working stars) and ``chan_stars_nb`` is
``stars_code.channel_local_to_code`` (local working stars to PH4). The gas
channels are ``channel_from_sph_to_gas`` (Fi particles to the working gas)
and ``channel_from_gas_to_sph`` (working gas to Fi particles). All four are
passed to ``Bridge.evolve_system``. After each drift the code-to-working
channels (``chan_nb_stars``, ``channel_from_sph_to_gas``) update the working
sets from the codes; after each kick or accretion step the working-to-code
channels (``chan_stars_nb``, ``channel_from_gas_to_sph``) write the updated
velocities back to the codes.

Escape criterion
----------------
``check_escaping`` flags a star when it is outside a growing boundary
(10 times the current bounded virial radius), has positive total specific
energy relative to the density-weighted core velocity, moves radially
outward, and its pair binding with the nearest neighbour is at most 1 % of
the pair internal kinetic energy. The potential used is the gas-only
``potent`` written by ``Bridge.kick_particles`` plus the stellar
``potential_in_code`` from PH4. Escaped flags are never cleared (no
re-entry) and the binary-neighbour retry is not implemented.

Files
-----
All outputs go under ``<path>`` (must end with ``/``) in append mode:

- ``gas_0``, ``stars_0``: initial HDF5 snapshots (always written during
  setup).
- ``gas_<N>``, ``stars_<N>``: evolution HDF5 snapshots, written only when
  ``evolve_model(..., save_snapshots=True)`` (default).
- ``sim_data/snapshot_info.csv``: snapshot times and maximum gas density.
- ``sim_data/escaping_info.csv``: one row per escaped star.
- ``sim_data/adaptive_tstep.csv``: bridge timestep diagnostics.
- ``sim_data/synchronization.csv``: synchronization events.
- ``sim_data/kdk_info.csv``: KDK timings and ``In_sync`` flag.
- ``sim_data/parameters_codes.txt``: Fi and PH4 parameter dumps.
- ``sim_data/collision_info.csv`` and
  ``sim_data/collision_energy_loss.csv``: written by ``Gravity``.

Dependencies: ``Codes/Gravity.py``, ``Codes/gas_stars_plummer.py``,
``Codes/Bridge/Bridge.py`` and its compiled extensions (``kick_f``,
``Accretion_f``, ``kick_gpu.so``; third-party, not in the repository). Local
imports require the repository root and ``Codes/Bridge`` on ``sys.path``.
"""

###--- Libraries to be used ---###

from Codes.Gravity import Gravity
from Codes.gas_stars_plummer import initialize_gas_stars_plummer
import Bridge

from amuse.datamodel import Particles,particles
from amuse.units import units, constants, nbody_system, quantities

from amuse.community.ph4.interface import ph4
from amuse.community.fi.interface import Fi
from amuse.io import write_set_to_file, read_set_from_file

import os,time
import numpy as np
from pandas import read_csv
from scipy.spatial import cKDTree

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


def adjust_timestep(dt_ini, dt_wanted):
    """Choose a power-of-two fraction of ``dt_ini`` below ``dt_wanted / 2``.

    Parameters
    ----------
    dt_ini : Quantity
        Reference timestep (typically the bridge/n-body step).
    dt_wanted : Quantity
        Desired upper bound for the new timestep.

    Returns
    -------
    Quantity
        ``dt_ini * 2**x`` with ``x`` in ``{0, -1, ..., -29}`` the largest
        exponent satisfying ``2**x <= 0.5 * dt_wanted / dt_ini``.
    """
    exps = -np.arange(30)
    x = exps[np.where(0.5 * dt_wanted / dt_ini - 2.**exps >= 0)][0]
    dt_new = dt_ini * (2.**x)
    return dt_new


def n_nearest_distance_fast(x, y, z, k=7):
    """Compute each particle's distance to its k-th nearest neighbour.

    Uses a ``scipy.spatial.cKDTree`` for fast neighbour queries.

    Parameters
    ----------
    x, y, z : array_like
        Particle coordinates; any consistent length unit.
    k : int, optional
        Neighbour order (self excluded). Defaults to 7.

    Returns
    -------
    ndarray
        Distance to the k-th nearest neighbour for each particle.

    Notes
    -----
    The tree is queried for ``k + 1`` neighbours because the first result is
    the particle itself at distance zero; column ``k`` is the k-th other
    particle.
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
    """Compute density-weighted core position and velocity from arrays.

    Parameters
    ----------
    x, y, z : array_like
        Particle positions in a common length unit.
    vx, vy, vz : array_like
        Particle velocities in a common velocity unit.
    mass : array_like
        Particle masses in a common mass unit.
    k : int, optional
        Neighbour order used for the inverse-cube weights. Defaults to 6.

    Returns
    -------
    tuple of ndarray
        ``(core_center, core_vel)``: each is a length-3 numeric array in the
        units of the input coordinates and velocities.

    Notes
    -----
    Positions are weighted by ``1 / d_k**3`` where ``d_k`` is the distance to
    the k-th nearest neighbour; velocities are weighted by mass times the
    same factor. This makes distant particles contribute negligibly, keeping
    the core frame stable when a star is ejected.
    """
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
    """Compute the density-weighted core position and velocity of a set.

    Parameters
    ----------
    particles : Particles
        Particle set with ``position``, ``velocity``, ``x``, ``y``, ``z``,
        ``vx``, ``vy``, ``vz`` and ``mass`` channels.
    k : int, optional
        Neighbour order for the inverse-cube weights. Defaults to 6.

    Returns
    -------
    tuple of VectorQuantity
        Core center in the particle position units and core velocity in the
        particle velocity units.
    """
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
    """Driver coupling AMUSE Fi (gas) and PH4 via Gravity (stars).

    The class builds both codes from a Plummer initial condition, creates the
    gas and star particle sets and channels, advances the coupled system with
    a kick-drift-kick bridge, detects escaping stars, adjusts the bridge
    timestep, and writes snapshots and diagnostic tables.

    Attributes
    ----------
    converter : nbody_system.nbody_to_si
        Unit converter defined by ``total_mass`` and ``r_scale``.
    gas_particles : Particles
        Driver gas particle set (working copy for Fi).
    particles : Particles
        Property: the initial star set before setup creates the code, then
        ``stars_code.nbody_particles`` (the local copy inside ``Gravity``).
    chan_nb_stars : Channel or None
        Property: ``stars_code.channel_code_to_local`` (PH4 particles to the
        local working stars) once ``stars_code`` exists, else ``None``.
    chan_stars_nb : Channel or None
        Property: ``stars_code.channel_local_to_code`` (local working stars to
        PH4 particles) once ``stars_code`` exists, else ``None``.
    gas_code : Fi
        AMUSE SPH code instance.
    stars_code : Gravity
        PH4 gravity code wrapped with collision handling.
    time_simulation : Quantity
        Absolute simulation time [yr].
    """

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
        """Configure the coupled simulation and open the output logs.

        Parameters
        ----------
        total_mass : Quantity
            Total mass (gas + stars) used by the nbody-to-SI converter.
        r_scale : Quantity
            Length scale (~virial radius) for the converter.
        gas_fraction : float
            Gas mass fraction relative to the stars (used for the initial
            condition mass split and as stored metadata).
        n_gas : int
            Number of SPH gas particles.
        n_stars : int
            Number of star particles.
        path_write : str
            Output directory prefix. Must end with ``/`` so ``<path>sim_data``
            and snapshot names concatenate correctly.
        restart : bool, optional
            If True, ``setup`` resumes from the last ``gas_<N>``/``stars_<N>``
            snapshots. Defaults to False.
        gamma : float, optional
            Adiabatic index applied to Fi and passed to the bridge. Defaults
            to ``6./5``.
        eps_nb : Quantity, optional
            Coupling/softening length between gas and stars (default
            ``5 | units.AU``).
        self_gravity : bool, optional
            Fi self-gravity flag (default True).
        isothermal : bool, optional
            Fi isothermal flag (default False).
        r_stars : Quantity, optional
            Stellar radius assigned in the initial condition (default
            ``1. | units.RSun``).
        mode : str, optional
            Bridge kernel mode, ``'cpu'`` or ``'gpu'`` (default ``'gpu'``).
        f_coup : float, optional
            Scaling factor for the gas/star coupling timestep criteria
            (default 1.0; smaller values give finer time resolution).

        Notes
        -----
        Creates ``<path>sim_data`` and opens ``snapshot_info.csv``,
        ``adaptive_tstep.csv``, ``kdk_info.csv``, ``synchronization.csv``,
        ``escaping_info.csv`` and ``parameters_codes.txt`` in append mode,
        writing headers only when a file is empty.
        """
        # System properties
        self.total_mass = total_mass           # Total mass for converter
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
    

    @property
    def particles(self):
        """Working star set: initial set before setup, ``Gravity`` local copy after."""
        if getattr(self, 'stars_code', None) is None:
            return self._initial_particles
        return self.stars_code.nbody_particles

    @particles.setter
    def particles(self, value):
        self._initial_particles = value

    @property
    def chan_nb_stars(self):
        """Channel copying PH4 particles into the local working stars.

        Returns ``stars_code.channel_code_to_local`` (code to local), or
        ``None`` before ``stars_code`` exists. Used after the bridge drift.
        """
        if getattr(self, 'stars_code', None) is None:
            return None
        return self.stars_code.channel_code_to_local
    
    @property
    def chan_stars_nb(self):
        """Channel copying the local working stars into PH4 particles.

        Returns ``stars_code.channel_local_to_code`` (local to code), or
        ``None`` before ``stars_code`` exists. Used after kicks and
        accretion updates.
        """
        if getattr(self, 'stars_code', None) is None:
            return None
        return self.stars_code.channel_local_to_code

    def setup(self, mode_nbody = 'cpu', n_workers_nbody = 8, gas_tstep_param = 0):
        """Initialize particles and codes and build working channels.

        Parameters
        ----------
        mode_nbody : str, optional
            PH4 execution mode (``'cpu'`` or ``'gpu'``). Defaults to ``'cpu'``.
        n_workers_nbody : int, optional
            Number of PH4 workers in CPU mode (forced to 1 on GPU).
        gas_tstep_param : int, optional
            Exponent used to divide the initial Fi timestep by
            ``2**gas_tstep_param`` (0 leaves the Fi default).

        Notes
        -----
        Fresh runs call ``initialize_gas_stars_plummer`` (writing ``gas_0``
        and ``stars_0``); ``restart=True`` reads the highest-numbered pair of
        ``gas_<N>``/``stars_<N>`` snapshots and takes the epoch from the HDF5
        timestamp. Then ``initialize_codes`` creates PH4 (wrapped in
        ``Gravity``, whose ``t_start=time_simulation`` sets the absolute code
        time) and Fi (with ``parameters.begin_time=time_simulation`` set
        while Fi is ``INITIALIZED``, before particles are added). After the
        codes exist, ``escaped`` is ensured on the local stellar set,
        ``all_parts`` is rebuilt, the gas particles are added to Fi, the gas
        channels are created and populated, the code-to-local stellar channel
        receives all PH4 attributes via ``copy_all_attributes``, and
        ``print_stats`` is printed.
        """
        # initialize particles distribution (gas and stars)
        if self.restart:
            
            # Code for restarting from last snap
            print('#-----------------------------',flush=True)
            print('#  Restarting particles ...', flush=True)
            
            # gas and stars files
            snap_s_nums = [int(name[6:]) for name in os.listdir(self.path) 
                         if name.startswith('stars_') and name[6:].isdigit()]
            assert snap_s_nums, f'No stars_* snapshots found in {self.path}'

            snap_g_nums = [int(name[4:]) for name in os.listdir(self.path) 
                        if name.startswith('gas_') and name[4:].isdigit()]
            assert snap_g_nums, f'No gas_* snapshots found in {self.path}'
            
            self.last_snap = min(max(snap_s_nums), max(snap_g_nums))
            stars_last = f'stars_{self.last_snap}'
            gas_last = f'gas_{self.last_snap}'
            
            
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
            self.status = 'Restarted'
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
            print('#  Particles initialized.', flush=True)
        
        # initialize codes
        self.initialize_codes(mode_nbody = mode_nbody, n_workers_nbody = n_workers_nbody,
                              gas_tstep_param = gas_tstep_param)
        
        if not hasattr(self.stars_code.nbody_particles, 'escaped'):
            self.stars_code.nbody_particles.escaped = False
        self.all_parts = particles.ParticlesSuperset([self.gas_particles, self.particles])
        
        print('#  Codes initialized.', flush=True)
        
        # add particles and create channels
        self.gas_code.gas_particles.add_particles(self.gas_particles) 
        self.channel_from_sph_to_gas=self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph=self.gas_particles.new_channel_to(self.gas_code.gas_particles)
        self.channel_from_sph_to_gas.copy_attributes(['x', 'y', 'z', 'vx', 'vy', 'vz', 'mass', 'h_smooth','density','pressure','du_dt', 'rho'])

        self.stars_code.channel_code_to_local.copy_all_attributes()
        print('#  Channels done!', flush=True)
        print('#', flush=True)
        print('#-----------------------------', flush=True)
        
        # Print of properties
        self.print_stats()
    
    def initialize_codes(self, mode_nbody = 'cpu', n_workers_nbody = 1, gas_tstep_param = 0):
        """Create both codes and apply the Fi parameter configuration.

        Parameters
        ----------
        mode_nbody : str, optional
            PH4 mode (``'cpu'`` or ``'gpu'``).
        n_workers_nbody : int, optional
            Number of PH4 workers in CPU mode.
        gas_tstep_param : int, optional
            Exponent applied in ``new_code_sph`` to divide the initial Fi
            timestep by ``2**gas_tstep_param``.

        Notes
        -----
        Calls ``new_code_gravity``, ``new_code_sph`` and then
        ``set_parameters_sph``. The Fi parameters are applied while the code
        is still in ``INITIALIZED``; the later ``add_particles`` call commits
        them and triggers ``muse_init``, which applies ``begin_time``.
        """
        self.new_code_gravity(mode = mode_nbody, n_workers = n_workers_nbody)
        self.gas_code = self.new_code_sph(gas_tstep_param = gas_tstep_param)
        self.set_parameters_sph()
        return
    
    def new_code_gravity(self, mode = 'cpu', n_workers = 1):
        """Create PH4, configure it and wrap it in ``Gravity``.

        Parameters
        ----------
        mode : str, optional
            PH4 mode (``'cpu'`` or ``'gpu'``). Defaults to ``'cpu'``.
        n_workers : int, optional
            Number of PH4 workers in CPU mode (forced to 1 on GPU).

        Notes
        -----
        Parameters are set after ``initialize_code()``. ``Gravity`` adds and
        commits the current star particles, then applies the absolute epoch
        with ``code.set_time(self.time_simulation)``. ``n_workers_nbody`` is
        stored and the initial particle reference is released.
        """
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

        self.stars_code = Gravity(gravity_code=nbody_code, bodies=self.particles, 
                                  t_start=self.time_simulation, path=self.path)
        self._initial_particles = None
        self.n_workers_nbody = n_workers
        
    def new_code_sph(self, gas_tstep_param = 0):
        """Create Fi and set its initial (absolute) time.

        Parameters
        ----------
        gas_tstep_param : int, optional
            If positive, the initial Fi timestep is divided by
            ``2**gas_tstep_param``. Defaults to 0 (Fi default timestep).

        Returns
        -------
        Fi
            Initialized AMUSE Fi instance.

        Notes
        -----
        ``parameters.begin_time`` is set immediately after
        ``initialize_code()`` while Fi is still in ``INITIALIZED`` and before
        any particles are added; ``add_particles``/``commit_parameters`` then
        invokes ``muse_init`` which applies this time. ``dt_ini_gas`` stores
        the resulting initial timestep.
        """
        code_sph = Fi(self.converter,mode='openmp',redirection='none')
        code_sph.initialize_code()
        # Global time of simulation must be set while the code is INITIALIZED, before add_particles.
        code_sph.parameters.begin_time = self.time_simulation
        if gas_tstep_param > 0:
            code_sph.parameters.timestep=code_sph.parameters.timestep/(2.**gas_tstep_param)
        self.dt_ini_gas = code_sph.parameters.timestep
        self.n_workers_sph = 1
        return code_sph
        
    
    def set_parameters_sph(self):
        """Apply the Fi physics and numerical parameters.

        Sets self-gravity, SPH smoothing epsilon flag, hydrodynamics,
        radiation/entropy/isothermal/star-formation flags, the adiabatic
        index ``gamma`` and the Fi data directory. The Fi ``timestep`` is not
        modified here (it is set by ``new_code_sph``/``calculate_dt``).
        """
        #--- Gravitational parameters
        #self.gas_code.parameters.set_eps2(self.eps_nb**2)       # smoothing parameter for gravity calculations
        #self.gas_code.parameters.set_sqrttstp(True)             # Square-root-timestep flag. True means: use sqrt(eps/acc) timestep criterion
        self.gas_code.parameters.self_gravity_flag = self.gas_self_gravity # Self-gravity flag. False means: self-gravity is not used, only external potentials
        #self.gas_code.parameters.set_adaptive_eps(True)         # Adaptive-smoothing flag. True means: use of adaptive gravity smoothing for all particles
        self.gas_code.parameters.eps_is_h_flag = True            # Eps-is-h flag. True means: set gas particles gravitational epsilon to h (SPH smoothing length)
        #self.gas_code.parameters.set_tstepcrit(0.025)           # Square-root-timestep criterion constant (unitless,standard=1.)
        #self.gas_code.parameters.set_max_tbin(1048576)          # The maximum time bin (dtime*2**-max_tbin=minimum time step)
        #self.gas_code.parameters.set_targetnn(32)               # The target number of neighbour particles for variable gravitational eps
        #self.gas_code.parameters.set_epsgas(0.01 | nbody_system.length) # The gas gravitational smoothing epsilon
        
        #--- SPH parameters
        self.gas_code.parameters.radiation_flag = False           # Radiation flag
        self.gas_code.parameters.use_hydro_flag = True            # Hydrodynamics flag. True means: SPH hydro included
        #self.gas_code.parameters.set_usequad(False)              # Quadrupole-moments flag. True means: calculate and use quadrupole cell moments
        #self.gas_code.parameters.set_gdgop(True)                 # Gadget-cell-opening flag. True means: use of Gadget cell opening criterion
        #self.gas_code.parameters.set_consph(True)                # Conservative-SPH flag. True means: use Springel & Hernquist conservative SPH form (currently the only option)
        self.gas_code.parameters.integrate_entropy_flag = False   # Integrate-entropy flag. True means: integrate entropy, else: internal energy
        self.gas_code.parameters.isothermal_flag = self.isothermal_flag # Isothermal flag. True means: isothermal gas (requires integrate_entropy_flag == False)
        #self.gas_code.parameters.set_nsmooth(50)                 # The target number of SPH neighbours
        #self.gas_code.parameters.set_bh_tol(0.5)                 # Opening angle, theta, for building the tree: between 0 and 1 (unitless, 0.5)
        #self.gas_code.parameters.set_gdgtol(0.005)               # Gadget-cell-openings criterion parameter  (unitless, .01)
        #self.gas_code.parameters.set_nn_tol(0.1)                 # The fractional tolerance in nn_target (0.1)
        self.gas_code.parameters.gamma = self.gamma               # gas polytropic index (1.6666667)
        #self.gas_code.parameters.set_alpha(0.5)                  # SPH artificial viscosity alpha parameter (0.5)
        #self.gas_code.parameters.set_beta(1.0)                   # SPH artificial viscosity beta parameter (2*alpha=1.0)
        #self.gas_code.parameters.set_epssph(0.01)                # SPH artificial viscosity safety against divergence (0.01)
        #self.gas_code.parameters.set_courant(0.3)                # SPH courant condition parameter (0.3)
        #self.gas_code.parameters.set_nsmtol(0.1)                 # fractional tolerance in number of SPH neighbours
        ####self.gas_code.set_directsum(True)
        
        #--- Other parameters
        self.gas_code.parameters.star_formation_flag = False      # Star-formation flag
        #self.gas_code.parameters.set_smoothinput(False)          # Smooth-input flag. True means: smooth input SPH properties
        self.gas_code.set_fi_data_directory(self.path)            # Name of the Fi data directory
        
        return
    
    def print_parameters_sph(self):
        """Append a dump of the Fi parameters to ``parameters_codes.txt``.

        Notes
        -----
        Iterates over ``parameters.__dir__()``, writing ``name: value`` when
        readable and only the name otherwise. The file is appended, so each
        call adds a new dump without a timestamp.
        """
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
    
    def print_parameters_nbody(self):
        """Append a dump of the PH4 parameters to ``parameters_codes.txt``.

        Notes
        -----
        Uses the same ``name: value`` format and append behaviour as
        ``print_parameters_sph``; no timestamp is written.
        """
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
        """Print a summary of the initialized gas and star systems."""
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
    
    def sync_codes(self):
        """Resynchronize Fi and PH4 when one code is behind the other.

        Returns
        -------
        bool
            ``True`` if the codes still differ by more than the tolerance and
            the caller should ``restart_codes``; ``False`` otherwise.

        Notes
        -----
        Called from ``evolve_model`` when ``Bridge.evolve_system`` reports
        ``in_sync=False`` (difference above ``0.25 * dt``). If PH4 is ahead,
        Fi is advanced by the difference with its timestep temporarily
        reduced by powers of two until the substep is at most
        ``min(0.5 * time_dif, 0.01 * dt)`` (capped at 10 halvings), then a
        half-step kick is applied and velocities are copied back through the
        gravity/gas channels. If PH4 is still ahead by more than 1 % of the
        bridge timestep, the method returns ``True`` for reinitialization.
        If Fi is ahead (or became ahead after the first correction), PH4 is
        drifted to the target and, if it was not already kicked in the first
        branch, a half-step kick is applied. Both branches accept a residual
        below 1 % of the bridge timestep; otherwise they return ``True``.
        Fi's ``evolve_model`` lands on the nearest whole timestep, so the
        common synchronized time after the first branch can differ from the
        nominal target by up to half the reduced Fi substep (still within the
        1 % tolerance). Rows are appended to ``synchronization.csv``.
        """
        print('',flush=True)
        print('(Syn) Resynchronizing codes',flush=True)
        reinitialize = False
        
        #---------- First step: Drift the code that is behind
        t_ini_nbody = self.stars_code.model_time
        t_ini_sph = self.gas_code.model_time
        time_dif = abs(self.stars_code.model_time - self.gas_code.model_time) # The time difference between the codes
        final_kick = True
        dt_sph=self.gas_code.parameters.timestep

        # Case 1: SPH code behind Nbody code
        if self.stars_code.model_time > self.gas_code.model_time:

            print('(Syn) The SPH code is behind the Nbody code!  T_SPH : ', self.gas_code.model_time.in_(units.yr), 
                  ' | T_Nbody', self.stars_code.model_time.in_(units.yr), flush=True)
            
            count=0
            while dt_sph*(2.**(-count)) > min(0.5*time_dif, dt_sph*0.01) and count<10:count+=1
            self.gas_code.parameters.timestep=dt_sph*(2.**(-count))   # modification of the sph timestep      
            self.gas_code.evolve_model(self.gas_code.model_time+max(time_dif, dt_sph*(2.**(-count))))  # Drift for one step
            self.gas_code.parameters.timestep=dt_sph
            self.channel_from_sph_to_gas.copy()
            
            #  Do the final kick for a half-step
            Bridge.kick_particles(self.gas_particles,self.particles,
                                  self.eps_nb, 0.5*dt_sph,self.converter,
                                  'both', mode=self.mode);final_kick = False

            self.stars_code.channel_local_to_code.copy_attributes(['vx','vy','vz'])
            self.channel_from_gas_to_sph.copy_attributes(['vx','vy','vz'])
            
            time_dif = abs(self.stars_code.model_time - self.gas_code.model_time)

            if (self.stars_code.model_time-self.gas_code.model_time > 0*dt_sph) and (time_dif>0.01*dt_sph): 
                print('(Syn) CODES were not Synchronized!',flush=True)
                self.synchronization.write(','.join(map(str, [self.last_snap,
                                                              self.time_simulation.value_in(units.yr),
                                                              t_ini_nbody.value_in(units.yr),
                                                              t_ini_sph.value_in(units.yr),
                                                              self.stars_code.model_time.value_in(units.yr),
                                                              self.gas_code.model_time.value_in(units.yr),
                                                              False])) + '\n');self.synchronization.flush()
                reinitialize = True
                return reinitialize

        # Case 2: Nbody code behind sph code
        if self.stars_code.model_time < self.gas_code.model_time:
            print('(Syn) The Nbody code is behind the SPH code!  T_sph : ', self.gas_code.model_time.in_(units.yr), 
                  ' | T_nbody', self.stars_code.model_time.in_(units.yr), flush=True)

            self.stars_code.evolve_model(self.stars_code.model_time + time_dif)
            self.stars_code.channel_code_to_local.copy()
            
            # Do the final kick for a half-step
            if final_kick:
                Bridge.kick_particles(self.gas_particles,self.particles,
                                      self.eps_nb, 0.5*dt_sph,self.converter,
                                      'both',mode=self.mode)
                
                self.stars_code.channel_local_to_code.copy_attributes(['vx','vy','vz'])
                self.channel_from_gas_to_sph.copy_attributes(['vx','vy','vz'])

            if abs(self.stars_code.model_time-self.gas_code.model_time) > 0.01*dt_sph:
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
        
        print('(Syn) CODES were Synchronized!  T_SPH : ', (self.gas_code.model_time).in_(units.yr), ' | T_Nbody',
              (self.stars_code.model_time).in_(units.yr), flush=True)
        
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
        """Rebuild both codes at the current absolute time without checkpoints.

        Parameters
        ----------
        t_now : Quantity
            Absolute simulation time [yr]; stored in ``time_simulation`` and
            used to initialize the new Fi/PH4 instances.

        Notes
        -----
        Copies the Fi code particles to ``gas_particles`` and the
        ``Gravity`` code particles to ``local_bodies``, stops both codes, and
        calls ``initialize_codes`` with ``gas_tstep_param=0``. The new Fi
        receives ``begin_time=t_now`` and the new PH4 receives
        ``set_time(t_now)`` through ``Gravity``. The previous gas timestep is
        restored, stellar attributes are copied to the local set with
        ``copy_all_attributes``, and the gas channels are recreated and
        initially populated. No restart snapshot files are written; file
        restart uses the last ``gas_<N>``/``stars_<N>`` snapshots.
        """
        ### Stopping the codes
        print('(Rs) Stopping codes...', flush = True)
        
        mode_nbody = self.stars_code.code._options['mode']
        n_workers_nbody = self.n_workers_nbody
        time_step_gas = self.gas_code.parameters.timestep

        # Synchronize before stopping codes
        self.channel_from_sph_to_gas.copy()
        self.stars_code.channel_code_to_local.copy()
        
        self.gas_code.stop()
        self.stars_code.stop()
        
        ### Initializing code
        self.time_simulation = t_now
        print('(Rs) Initializing codes and adding particles, channels...', flush = True)
        self.initialize_codes(mode_nbody = mode_nbody, n_workers_nbody = n_workers_nbody,
                              gas_tstep_param = 0)
        self.stars_code.channel_code_to_local.copy_all_attributes()
        self.gas_code.parameters.timestep = time_step_gas
        
        # add particles and create channels
        self.gas_code.gas_particles.add_particles(self.gas_particles) 
        self.channel_from_sph_to_gas=self.gas_code.gas_particles.new_channel_to(self.gas_particles)
        self.channel_from_gas_to_sph=self.gas_particles.new_channel_to(self.gas_code.gas_particles)
        self.all_parts = particles.ParticlesSuperset([self.gas_particles, self.particles])

        print('(Rs) System reinitialized. Time simulation: ', t_now.in_(units.yr), flush = True)
        print('', flush = True)
        return
        
    def check_escaping(self, conserve_escaped = True):
        """Flag or delete stars satisfying the bridge escape criteria.

        Parameters
        ----------
        conserve_escaped : bool, optional
            If True (default), escaped stars remain in both codes and are
            marked ``escaped=True``. If False, they are removed from the star
            particle set and synchronized to ``local_bodies``/PH4.

        Returns
        -------
        bool
            True if at least one particle was flagged as escaped.

        Notes
        -----
        Operates on the ``escaped == False`` subset (returns False for three
        or fewer stars). Updates ``out_of_box_distance`` to the maximum of
        10 times the current bounded virial radius and its previous value.
        The core position/velocity comes from
        ``core_center_corevel(bounded, k=min(7, len(bounded) - 1))``
        (density-weighted, so distant stars cannot drag the core; clamping
        ``k`` avoids infinite k-th neighbour distances for small sets).

        A star outside the box is a candidate if its total specific energy is
        positive relative to the core velocity:
        ``0.5*|v - v_core|**2 > |potent|``, where ``potent`` is the gas-only
        potential stored by ``Bridge.kick_particles`` plus the stellar
        ``potential_in_code`` added here, and if it moves outward
        (``(r - r_core) . (v - v_core) > 0``). For each candidate the nearest
        neighbour is found over the full local ``self.particles`` set; the
        pair potential energy with the PH4 softening ``smoothing_eps2`` is
        compared with the pair internal kinetic energy in the pair
        centre-of-mass frame. The star is marked escaped if
        ``|Epot / Ekin| <= 0.01`` (N-body6xx-like criterion; an ejected
        binary neighbour is not retried with the next neighbour).

        The CSV row stores ``i.potent`` (gas + stellar specific potential) and
        ``0.5*|v - v_core|**2`` as ``Epot``/``Ek``, with absolute model time.
        Escaped flags are never cleared (no re-entry handling).
        """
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
        core_cent, cm_velocity = core_center_corevel(bounded, k = min(7, len(bounded) - 1))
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
                Epot_nneighbour = two_particles.potential_energy(self.stars_code.smoothing_eps2)
                V2 = ((two_particles.velocity - two_particles.center_of_mass_velocity()).lengths() ** 2)
                Ekin = ((V2/2)*two_particles.mass).sum()

                # Mark as escaped if has not near perturbers
                # Factor of 1%
                factor = abs(Epot_nneighbour / Ekin)
                if factor <= 0.01:
                    count_escaped += 1
                    i.escaped = True
                    ek_core_i = 0.5 * ((i.velocity - cm_velocity).lengths() ** 2)
                    self.escaping_info.write(','.join(map(str, [self.last_snap,
                                                                self.stars_code.model_time.value_in(units.yr),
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
                                                                i.potent.value_in(units.m ** 2 * units.s ** -2),
                                                                ek_core_i.value_in(units.m ** 2 * units.s ** -2)])) + '\n')
            
            if count_escaped == 0:
                escaped = False
                return escaped

            self.escaping_info.flush()

            if conserve_escaped:
                print('(Esc) Escaping stars: ', count_escaped, flush=True)

            if not conserve_escaped:
                self.particles.remove_particles(escaping[escaping.escaped == True])
                self.particles.synchronize_to(self.stars_code.code.particles)

                #-- Check number of particles
                assert (len(self.stars_code.code.particles) == len(self.particles))
                print('(Esc) Escaping and deleted stars: ', count_escaped, flush=True)
            
            print('(Esc) Escaping distance:', self.out_of_box_distance.in_(units.pc), flush=True)
            return escaped
    
    def calculate_dt(self, dt_ini = 0.1 | nbody_system.time, dt_min = None):
        """Update the bridge (Fi) timestep from free-fall and coupling times.

        Parameters
        ----------
        dt_ini : Quantity, optional
            Reference (n-body) timestep used as the upper quantized step.
        dt_min : Quantity, optional
            If given, lower bound applied to the new timestep.

        Returns
        -------
        bool
            True if the timestep was modified, False otherwise.

        Notes
        -----
        Three timescales are compared:

        - ``tff = sqrt(3*pi / (32*G*rho_max))``: minimum free-fall time of
          the gas;
        - ``dt_coup_g = min(sqrt(2*h_smooth / a_gas))``: Courant-like time
          for gas to move its smoothing length under the gas-star
          acceleration stored by ``Bridge.kick_particles``;
        - ``dt_coup_s = min(sqrt(eps_nb / a_stars))``: Courant-like time for a
          star to move ``eps_nb`` under its gas-star acceleration.

        Both coupling times are scaled by ``f_coup`` (smaller values enforce
        finer temporal resolution). ``alpha = min(tff, dt_coup_g)`` is then
        compared with the current ``dt_gas``: above ``2*dt_gas`` the step is
        at most doubled up to ``dt_ini``; below ``dt_gas`` it is quantized
        with ``adjust_timestep``; otherwise it is kept. The decision is
        appended to ``adaptive_tstep.csv`` (before the optional ``dt_min``
        clamp) and written to ``gas_code.parameters.timestep``.

        On the first call before any kick has run, ``acx/acy/acz`` do not yet
        exist on the particle sets; the broad ``except`` catches that
        ``AttributeError``, prints a warning and falls back to ``tff``. On
        later calls the attributes exist and the Courant terms are used.
        """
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
                     compression_level = 7, max_iter = 200, conserve_escaped = True, 
                     dt_bridge = 1 | nbody_system.time, save_snapshots = True):
        """Run the coupled bridge simulation until ``t_end``.

        Parameters
        ----------
        t_end : Quantity, optional
            Absolute end time (converted with ``converter.to_si``). Default
            ``1e4 | units.yr``.
        dt_snapshot : Quantity, optional
            Snapshot cadence (nbody time by default). Converted to ``yr``.
        compression_level : int, optional
            HDF5 compression level for snapshots (default 7).
        max_iter : int, optional
            Maximum number of KDK loops before ``restart_codes`` is called
            (default 200).
        conserve_escaped : bool, optional
            Passed to ``check_escaping``; if False, escaped stars are deleted.
        dt_bridge : Quantity, optional
            Maximum bridge timestep; converted to ``yr`` and used by
            ``calculate_dt``.
        save_snapshots : bool, optional
            If True (default), write the HDF5 snapshots ``gas_<N>`` and
            ``stars_<N>`` at each snapshot event. If False, ``last_snap``
            and the ``snapshot_info.csv`` row are still updated but the HDF5
            files are skipped; the initial ``gas_0``/``stars_0`` written by
            ``setup`` are not affected.

        Notes
        -----
        Prints the initial configuration and parameter dumps, converts the
        time inputs, sets ``t_now`` to the absolute ``time_simulation``,
        ``t_evolve = time_simulation + dt_snapshot``, computes the relaxation
        timescale ``t_relax`` from ``n_stars``/``total_mass``, and calls
        ``calculate_dt`` once (before the first kick). On a restart run it
        also estimates an initial coupling timestep with ``Bridge.calc_accels``
        from the loaded particle state. For fresh runs, because the gas starts
        from rest and can accelerate strongly, the early-relaxation phase in
        the loop caps the timestep (``dt_ini = dt_bridge / 2**4``,
        ``dt_min = dt_bridge / 2**6``, a floor of about 1.6 % of the n-body
        crossing time), letting it grow as the physics allows.

        The main loop runs while ``t_now < t_end``:
        restart codes when ``iterations >= max_iter`` (absolute time kept);
        stop on a ``STOP`` file in the working directory;
        ``Bridge.evolve_system`` performs kick-drift-kick using the star
        channels ``chan_nb_stars``/``chan_stars_nb`` and gas channels
        ``channel_from_sph_to_gas``/``channel_from_gas_to_sph``;
        append ``kdk_info.csv`` (end-of-step time ``t_now``) and copy the gas
        channel; set ``t_now = min(gas_time, stars_time)``; if ``not in_sync``
        call ``sync_codes`` and refresh ``t_now`` from the synchronized models,
        restarting on ``reinitialize``; when
        ``t_now >= t_relax*t_rel_factor`` check escaping stars; when
        ``max(model_time) >= t_evolve`` update ``last_snap``, write a
        ``snapshot_info.csv`` row and (if ``save_snapshots`` is True)
        ``gas_<N>``/``stars_<N>``; update ``time_simulation``; print
        energies/timings; and call ``calculate_dt`` to adjust the bridge
        timestep. At the end both codes are stopped; no final snapshot is
        forced.
        """
        # #-# Print some important info before began the simulation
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
        t_end = self.converter.to_si(t_end).in_(units.yr)
        min_dt_bridge = dt_bridge_in_si/(2**6)
        self.calculate_dt(dt_ini = dt_bridge_in_si)
        initial_time = time.time() # used for checking time after each loop
        t_now = self.time_simulation # actual simulation time (usefully if system is restarted)
        t_evolve = self.time_simulation + dt_snapshot # Time for the next snapshot
        m_sph_ini = self.gas_particles.mass.mean() # mass of sph particles

        # --- Some other parameters
        iterations = 0  # Variable for checking restart, by comparing with max_iter.
        t_rel_factor = 20  # Checking escapers began at t_relax*t_rel_factor

        # --- Relaxation timescale
        # First, we check relaxation timescale for ligated stars
        R_cluster = self.r_scale*2
        t_cross = (R_cluster ** 3 / (constants.G * self.total_mass)).sqrt()
        t_relax = 0.1 * self.n_stars * t_cross / np.log(self.n_stars)

        # If simulation time is lower than t_relax, do nothing
        if t_now <= t_relax * t_rel_factor:
            first_check_escapers = True
            print(f'|-| Initial relaxation timescale: {t_relax.value_in(units.yr):.2f} yr', flush=True)
        # If simulation time is bigger than t_relax, use last out of box distance
        else:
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
        while t_now < t_end:
            actions = 'Actions during loop:'

            # ---- Check if iterations reach max iterations.
            if iterations >= max_iter:
                actions += ' codes rest |'
                self.restart_codes(t_now = t_now)
                iterations = 0
            t_loop = time.time() # Time for a whole loop
            
            if os.path.exists('STOP'):
                print('Manual stop of the simulation...', flush = True);break      
      
            
            # ---- evolve the model for 1 step----------------------------(after every KDK step, check ejections, then perform accretion)
            in_sync, kdk_times = Bridge.evolve_system(starcode=self.stars_code, gascode=self.gas_code, 
                                                      stars=self.particles,gas=self.gas_particles,
                                                      chan_nb_stars=self.chan_nb_stars,chan_stars_nb=self.chan_stars_nb,
                                                      chan_sph_gas=self.channel_from_sph_to_gas,chan_gas_sph=self.channel_from_gas_to_sph,
                                                      eps=self.eps_nb, conv=self.converter, dt=self.gas_code.parameters.timestep, 
                                                      tnow=t_now, tend=t_now + self.gas_code.parameters.timestep,
                                                      gamma=self.gamma, meanmwt=self.mean_mwt, do_accretion=False, 
                                                      m_ini_sph=m_sph_ini, Cf_coup=self.f_coup, mode=self.mode)
            
            t_now = min(self.gas_code.model_time, self.stars_code.model_time)
            self.time_simulation = t_now
            self.kdk_info.write(','.join(map(str, [self.last_snap,kdk_times[0],kdk_times[1],kdk_times[2],kdk_times[3],
                                                   in_sync,t_now.value_in(units.yr)])) + '\n');self.kdk_info.flush()

            self.channel_from_sph_to_gas.copy()
            

            # ---- Check if codes are synchronized. If not, we need to synchronize the codes.....
            time_sync = 0
            if not in_sync:
                
                time_sync = time.time()

                # First, we resync the codes
                restart = self.sync_codes();actions+=' codes sync |'
                t_now = min(self.gas_code.model_time, self.stars_code.model_time)
                
                # Restart if necessary
                if restart:
                    actions += ' codes rest |'
                    self.restart_codes(t_now=t_now)
                    iterations = 0
                
                time_sync = time.time() - time_sync
            
            # ---- Check escaping stars
            t_check_esc = 0
            if t_now >= t_relax * t_rel_factor:
                # If first escape, let escape just a few stars
                if first_check_escapers:
                    first_check_escapers = False
                    self.out_of_box_distance = self.particles.virial_radius()*10
                    print(f'#-# First out of box distance: {self.out_of_box_distance.in_(units.pc)}')

                t_check_esc = time.time()
                if self.check_escaping(conserve_escaped=conserve_escaped): actions += ' stars esc |'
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
                self.snapshot_info.write(','.join(map(str, [self.last_snap, 
                                         self.gas_code.model_time.value_in(units.yr),
                                         self.stars_code.model_time.value_in(units.yr),
                                         self.gas_particles.density.max().value_in(units.g/units.cm**3)])) + '\n');self.snapshot_info.flush()
                
                # Write HDF5 snapshots only if requested; the metadata row and
                # snapshot counter above are always updated.
                if save_snapshots:
                    write_set_to_file(self.gas_particles, self.path + 'gas_' + str(self.last_snap), format='hdf5', 
                                      timestamp=self.gas_code.model_time, compression=True, 
                                      compression_opts=compression_level, close_file=True, overwrite_file = True)
                    write_set_to_file(self.particles, self.path + 'stars_' + str(self.last_snap), format='hdf5', 
                                      timestamp=self.stars_code.model_time, compression=True, 
                                      compression_opts=compression_level, close_file=True, overwrite_file = True)
                
                
                # After writing, update last snap
                t_write = time.time()-t_write
                actions+=' writing snap |'
            
            # ---- Print some runtime information after every full bridge+accretion step (KDK)
            t_pot = time.time()
            e_pot=Bridge.potential_energy(self.stars_code,self.gas_code,self.eps_nb,self.converter,mode=self.mode)
            e_th=self.gas_code.thermal_energy
            ek_s=self.stars_code.kinetic_energy
            ek_g=self.gas_code.kinetic_energy
            t_pot = time.time() - t_pot
            
            # ---- Check if is need to modify timestep
            if t_now <= t_relax*t_rel_factor:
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
            
            print("Times Codes  | " + " | ".join([ f"SPH: {self.gas_code.model_time.in_(units.yr)}",
                                                  f"Nbody: {self.stars_code.model_time.in_(units.yr)}"]), flush = True)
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
    """Run a coupled gas + star simulation from parsed parameters.

    Parameters
    ----------
    total_mass : Quantity
        Total mass (gas + stars); sets the converter with ``r_scale``.
    r_scale : Quantity
        Length scale (~virial radius) for the converter.
    gas_fraction : float
        Gas mass fraction used by the initial condition.
    n_gas, n_stars : int
        Numbers of gas and star particles.
    path_write : str
        Output directory prefix; must end with ``/``.
    restart : bool, optional
        Resume from the last ``gas_<N>``/``stars_<N>`` snapshots (default
        True here; CLI default is 0).
    gamma : float, optional
        Adiabatic index (default 6/5; CLI default 5/3).
    eps_nb : Quantity, optional
        Gas-star coupling softening length (default 10 AU; class default 5 AU).
    r_stars : Quantity, optional
        Initial stellar radius (default 4.7 RSun).
    mode : str or int/bool, optional
        Bridge kernel mode; truthy ``'gpu'``/1/True selects GPU, otherwise
        CPU. PH4 mode is controlled separately by ``mode_nbody``.
    f_coup : float, optional
        Coupling timestep scale factor.
    mode_nbody : str, optional
        PH4 mode (``'cpu'`` or ``'gpu'``).
    n_workers_nbody : int, optional
        Number of PH4 CPU workers.
    gas_tstep : int, optional
        Exponent for the initial Fi timestep (``2**gas_tstep`` division).
    t_end : Quantity, optional
        Absolute final time (default 5e5 yr).
    max_iter : int, optional
        KDK iterations before ``restart_codes``.
    seed : int, optional
        Seed for the global NumPy RNG.
    dt_snapshot, dt_bridge : Quantity, optional
        Snapshot cadence and maximum bridge timestep (nbody time).
    conserve_escaped : bool, optional
        Keep escaped stars in the codes (default False here; CLI 0).

    Notes
    -----
    Seeds ``np.random``, constructs ``NewBridgeGasStars``, calls ``setup`` and
    ``evolve_model``.
    """
    print('Random seed: ', seed, flush = True)
    np.random.seed(seed)
    
    if mode in (True, 'gpu', 1):mode='gpu'
    else:mode='cpu'
    
    code = NewBridgeGasStars(total_mass, r_scale, gas_fraction, n_gas, n_stars, path_write, restart = restart, gamma = gamma, eps_nb = eps_nb,
                               self_gravity= True, isothermal = False, r_stars= r_stars, mode = mode, f_coup = f_coup)
    
    code.setup(mode_nbody, n_workers_nbody, gas_tstep)
    
    code.evolve_model(t_end = t_end, compression_level = 7, max_iter = max_iter, dt_snapshot = dt_snapshot, conserve_escaped = conserve_escaped, dt_bridge = dt_bridge)

    
           


def new_option_parser():   
    """Build the AMUSE command-line parser for the bridge simulation.

    Options include output path and restart/conserve-escaped flags (int 0/1),
    bridge and N-body execution modes, worker and restart counts, random
    seed, system mass/scale/softening, snapshot/bridge timesteps, gas and star
    particle counts, gas fraction, stellar radius, gamma and coupling factor.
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
