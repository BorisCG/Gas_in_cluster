"""Python interface for the gas-star bridge kernels and KDK coupling.

Provides wrappers around the compiled cross-gravity kernels (CPU via
``kick_f`` and GPU via ``kick_gpu.so``), gravity kicks, potential energy,
drift of the two AMUSE codes and the kick-drift-kick coupling loop
``evolve_system``.

Notes
-----
- The compiled sources and extensions in ``Codes/Bridge`` are third-party
  code, not part of this repository; only this Python interface is
  documented. ``kick_f`` and ``Accretion_f`` are f2py extensions built for the
  active Python; ``kick_gpu.so`` is loaded with ``ctypes``.
- Quantities are AMUSE ``Quantity``/``Particle`` channels. Conversions to and
  from n-body units use the ``nbody_system`` converter passed by the caller.
- ``evolve_system`` receives the four star/gas code-to-working and
  working-to-code channels as arguments; it does not create them internally.
- ``mode='cpu'`` and ``mode='gpu'`` select the compiled kernel; they are not
  guaranteed to implement identical force kernels (see ``docs/codes/newtiger.md``).
"""

from amuse.units import units, nbody_system
import numpy,threading,time

import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_HERE)

import kick_f
import Accretion
import ctypes
from ctypes import *
import os

# To compile the gpu accelerated libraries use:
# nvcc -Xcompiler -fPIC -shared -o kick_gpu.so kick_gpu.cu

# extract cuda_sum function pointer in the shared object cuda_sum.so
def get_kick_gpu():
    """Load ``kick_gpu.so`` and return the ctypes ``kick_gpu`` symbol.

    Returns
    -------
    ctypes._FuncPtr
        GPU kick routine with its ctypes argument types configured.
    """
    dll = ctypes.CDLL(os.path.join(_HERE, 'kick_gpu.so'), mode=ctypes.RTLD_GLOBAL)
    func = dll.kick_gpu
    func.argtypes = [c_int, c_int, POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), c_double, POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double) ]
    return func

# create __kick_gpu function with get_kick_gpu()
__kick_gpu = get_kick_gpu()

# convenient python wrapper for __kick_gpu
# it does all the job with types conversion
# from python ones to C++ ones
def kick_gpu(nstar, ngas, mstar, xstar, ystar, zstar, eps, mgas, xgas, ygas, zgas, hgas, axstar, aystar, azstar, potstar, axgas, aygas, azgas, potgas):
    """Call the GPU ctypes kernel with ``float64`` numpy arrays.

    Parameters
    ----------
    nstar, ngas : int
        Number of star and gas particles.
    mstar, xstar, ystar, zstar : ndarray
        Star masses and positions (flattened float64 arrays).
    eps : float
        Coupling softening length in the code length unit.
    mgas, xgas, ygas, zgas, hgas : ndarray
        Gas masses, positions and smoothing lengths.
    axstar, aystar, azstar, potstar : ndarray
        Output arrays for stellar accelerations and potential.
    axgas, aygas, azgas, potgas : ndarray
        Output arrays for gas accelerations and potential.
    """
    ms_p = mstar.ctypes.data_as(POINTER(c_double))
    xs_p = xstar.ctypes.data_as(POINTER(c_double))
    ys_p = ystar.ctypes.data_as(POINTER(c_double))
    zs_p = zstar.ctypes.data_as(POINTER(c_double))

    mg_p = mgas.ctypes.data_as(POINTER(c_double))
    xg_p = xgas.ctypes.data_as(POINTER(c_double))
    yg_p = ygas.ctypes.data_as(POINTER(c_double))
    zg_p = zgas.ctypes.data_as(POINTER(c_double))
    hg_p = hgas.ctypes.data_as(POINTER(c_double))

    axs_p = axstar.ctypes.data_as(POINTER(c_double))
    ays_p = aystar.ctypes.data_as(POINTER(c_double))
    azs_p = azstar.ctypes.data_as(POINTER(c_double))
    pts_p = potstar.ctypes.data_as(POINTER(c_double))

    axg_p = axgas.ctypes.data_as(POINTER(c_double))
    ayg_p = aygas.ctypes.data_as(POINTER(c_double))
    azg_p = azgas.ctypes.data_as(POINTER(c_double))
    ptg_p = potgas.ctypes.data_as(POINTER(c_double))


    __kick_gpu(nstar, ngas, ms_p, xs_p, ys_p, zs_p, eps, mg_p, xg_p, yg_p, zg_p, hg_p, axs_p, ays_p, azs_p, pts_p, axg_p, ayg_p, azg_p, ptg_p)


# extract cuda_sum function pointer in the shared object cuda_sum.so
def get_pot_en_gpu():
    """Load ``kick_gpu.so`` and return the ctypes ``pot_en_gpu`` symbol.

    Returns
    -------
    ctypes._FuncPtr
        GPU potential-energy routine with ctypes argument types configured.
    """
    dll = ctypes.CDLL(os.path.join(_HERE, 'kick_gpu.so'), mode=ctypes.RTLD_GLOBAL)
    func = dll.pot_en_gpu
    func.argtypes = [c_int, c_int, POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), c_double, POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double) ]
    return func

# create __pot_en_gpu function with get_pot_en_gpu()
__pot_en_gpu = get_pot_en_gpu()

# convenient python wrapper for __pot_en_gpu
# it does all the job with types conversion
# from python ones to C++ ones
def pot_en_gpu(nstar, ngas, mstar, xstar, ystar, zstar, eps, mgas, xgas, ygas, zgas, hgas, Ep):
    """Call the GPU ctypes interaction-potential routine.

    Parameters
    ----------
    nstar, ngas : int
        Number of star and gas particles.
    mstar, xstar, ystar, zstar : ndarray
        Star masses and positions (float64 arrays in n-body units).
    eps : float
        Coupling softening length in the code length unit.
    mgas, xgas, ygas, zgas, hgas : ndarray
        Gas masses, positions and smoothing lengths.
    Ep : ndarray
        One-element output array receiving the interaction potential.
    """
    ms_p = mstar.ctypes.data_as(POINTER(c_double))
    xs_p = xstar.ctypes.data_as(POINTER(c_double))
    ys_p = ystar.ctypes.data_as(POINTER(c_double))
    zs_p = zstar.ctypes.data_as(POINTER(c_double))

    mg_p = mgas.ctypes.data_as(POINTER(c_double))
    xg_p = xgas.ctypes.data_as(POINTER(c_double))
    yg_p = ygas.ctypes.data_as(POINTER(c_double))
    zg_p = zgas.ctypes.data_as(POINTER(c_double))
    hg_p = hgas.ctypes.data_as(POINTER(c_double))

    Ep_p = Ep.ctypes.data_as(POINTER(c_double))


    __pot_en_gpu(nstar, ngas, ms_p, xs_p, ys_p, zs_p, eps, mg_p, xg_p, yg_p, zg_p, hg_p, Ep_p)


def recalculate_tstep_gas(gas,Cf_coup):
    """Estimate and apply a smaller gas timestep from its smoothing length.

    Parameters
    ----------
    gas : Particles
        Gas particle set with ``h_smooth``, ``ax/ay/az`` and
        ``acx/acy/acz`` channels.
    Cf_coup : float
        Scaling factor applied to the estimated step.

    Returns
    -------
    Particles
        The same set with a ``new_tstep`` channel and updated ``tstep``
        (only entries where ``new_tstep < tstep`` are reduced).
    """
    gas.new_tstep=Cf_coup*numpy.sqrt( 2.*gas.h_smooth.value_in(units.AU)/numpy.sqrt( (gas.ax+gas.acx).value_in(units.AU/units.yr**2)**2 + (gas.ay+gas.acy).value_in(units.AU/units.yr**2)**2 + (gas.az+gas.acz).value_in(units.AU/units.yr**2)**2  )  ) |units.yr
    gas.tstep[gas.tstep>gas.new_tstep]=gas.new_tstep[gas.new_tstep<gas.tstep]
    return gas


def calc_accels(stars,gas,conv,eps,mode='cpu'):
    """Compute star-gas cross accelerations and gravitational potentials.

    Parameters
    ----------
    stars, gas : Particles
        Star and gas working sets. Stars need ``mass`` and ``position``;
        gas also needs ``h_smooth``.
    conv : nbody_system.nbody_to_si
        Converter used to pass array values in n-body units and return SI
        quantities.
    eps : Quantity
        Coupling/softening length.
    mode : str, optional
        Kernel selection: ``'cpu'`` (default, ``kick_f``) or ``'gpu'``
        (``kick_gpu.so``).

    Returns
    -------
    tuple of Quantity
        ``(ax_gas, ay_gas, az_gas, ax_stars, ay_stars, az_stars, pot_gas,
        pot_stars)`` with accelerations in m/s**2 and potentials in m**2/s**2.
    """
    if mode=='gpu':
        ax_stars=numpy.empty(len(stars)).astype('float64')
        ay_stars=numpy.empty(len(stars)).astype('float64')
        az_stars=numpy.empty(len(stars)).astype('float64')
        pot_stars=numpy.empty(len(stars)).astype('float64')

        ax_gas=numpy.empty(len(gas)).astype('float64')
        ay_gas=numpy.empty(len(gas)).astype('float64')
        az_gas=numpy.empty(len(gas)).astype('float64')
        pot_gas=numpy.empty(len(gas)).astype('float64')

        kick_gpu(len(stars), len(gas), conv.to_nbody(stars.mass).value_in(nbody_system.mass).astype('float64'),
                 conv.to_nbody(stars.x).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(stars.y).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(stars.z).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(eps).value_in(nbody_system.length),
                 conv.to_nbody(gas.mass).value_in(nbody_system.mass).astype('float64'),
                 conv.to_nbody(gas.x).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(gas.y).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(gas.z).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(gas.h_smooth).value_in(nbody_system.length).astype('float64'),
                 ax_stars, ay_stars, az_stars, pot_stars, ax_gas, ay_gas, az_gas, pot_gas)

    else:
        ax_gas,ay_gas,az_gas,ax_stars,ay_stars,az_stars,pot_stars,pot_gas=kick_f.new_kick(conv.to_nbody(gas.mass).value_in(nbody_system.mass),
                                                                                          conv.to_nbody(gas.x).value_in(nbody_system.length),
                                                                                          conv.to_nbody(gas.y).value_in(nbody_system.length),
                                                                                          conv.to_nbody(gas.z).value_in(nbody_system.length),
                                                                                          conv.to_nbody(gas.h_smooth).value_in(nbody_system.length),
                                                                                          conv.to_nbody(stars.mass).value_in(nbody_system.mass),
                                                                                          conv.to_nbody(stars.x).value_in(nbody_system.length),
                                                                                          conv.to_nbody(stars.y).value_in(nbody_system.length),
                                                                                          conv.to_nbody(stars.z).value_in(nbody_system.length),
                                                                                          conv.to_nbody(eps).value_in(nbody_system.length))

    ax_gas=conv.to_si(ax_gas|nbody_system.length/nbody_system.time**2)
    ay_gas=conv.to_si(ay_gas|nbody_system.length/nbody_system.time**2)
    az_gas=conv.to_si(az_gas|nbody_system.length/nbody_system.time**2)
    ax_stars=conv.to_si(ax_stars|nbody_system.length/nbody_system.time**2)
    ay_stars=conv.to_si(ay_stars|nbody_system.length/nbody_system.time**2)
    az_stars=conv.to_si(az_stars|nbody_system.length/nbody_system.time**2)
    pot_stars=conv.to_si(pot_stars|nbody_system.length**2/nbody_system.time**2)
    pot_gas=conv.to_si(pot_gas|nbody_system.length**2/nbody_system.time**2)
    return ax_gas,ay_gas,az_gas,ax_stars,ay_stars,az_stars,pot_gas,pot_stars



def kick_particles(gas,stars,eps,dt,conv,target_code='both',mode='cpu', retacc = False):
    """Apply a gravitational kick to gas and/or star particles in place.

    Parameters
    ----------
    gas, stars : Particles
        Working gas and star sets. Modified in place: ``vx, vy, vz`` receive
        ``a * dt``, and the channels ``acx, acy, acz, potent`` are written
        with the cross accelerations and potentials.
    eps : Quantity
        Coupling softening length.
    dt : Quantity
        Kick time interval (usually half the bridge step).
    conv : nbody_system.nbody_to_si
        Unit converter.
    target_code : str, optional
        ``'both'`` (default), ``'nbody'`` or ``'sph'``.
    mode : str, optional
        Kernel mode, ``'cpu'`` (default) or ``'gpu'``.
    retacc : bool, optional
        If True, return the acceleration/potential arrays instead of None.

    Returns
    -------
    None or tuple
        When ``retacc`` is True:
        ``(ax_gas, ay_gas, az_gas, ax_stars, ay_stars, az_stars, pot_stars,
        pot_gas)``.
    """
    do_stars=True
    do_gas=True
    if target_code=='nbody':
        do_gas=False
    elif target_code=='sph':
        do_stars=False

    ax_gas,ay_gas,az_gas,ax_stars,ay_stars,az_stars,pot_gas,pot_stars = calc_accels(stars = stars, gas = gas, conv = conv, eps = eps, mode = mode)

    #------Now kick the velocities.... --------------
    #First, for sph particles
    if do_gas:
        gas.vx=gas.vx + ax_gas*dt
        gas.vy=gas.vy + ay_gas*dt
        gas.vz=gas.vz + az_gas*dt

        gas.acx=ax_gas
        gas.acy=ay_gas
        gas.acz=az_gas
        gas.potent=pot_gas

    #Next, for nbody particles
    if do_stars:
        stars.vx=stars.vx + ax_stars*dt
        stars.vy=stars.vy + ay_stars*dt
        stars.vz=stars.vz + az_stars*dt

        stars.acx=ax_stars
        stars.acy=ay_stars
        stars.acz=az_stars
        stars.potent=pot_stars
    #Choose if returning the accelerations of particles
    if retacc:
        return ax_gas,ay_gas,az_gas,ax_stars,ay_stars,az_stars,pot_stars,pot_gas
    return

def potential_energy(starcode,gascode,eps_nb,conv,mode='cpu'):
    """Total gravitational potential energy of the coupled system.

    Parameters
    ----------
    starcode : Gravity
        Wrapped star code (provides ``particles`` and ``potential_energy``).
    gascode : Fi
        Gas code (provides ``gas_particles`` and ``potential_energy``).
    eps_nb : Quantity
        Coupling softening length.
    conv : nbody_system.nbody_to_si
        Unit converter.
    mode : str, optional
        Kernel mode for the star-gas interaction, ``'cpu'`` or ``'gpu'``.

    Returns
    -------
    Quantity
        Total potential energy [J]: stellar self-energy from the star code,
        gas self-energy from Fi, plus the star-gas interaction term.
    """
    stars=starcode.particles.copy()
    gas=gascode.gas_particles.copy()  

    if mode=='gpu':
      E_p=numpy.zeros(1).astype('float64')

      pot_en_gpu(len(stars), len(gas), conv.to_nbody(stars.mass).value_in(nbody_system.mass).astype('float64'),
                 conv.to_nbody(stars.x).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(stars.y).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(stars.z).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(eps_nb).value_in(nbody_system.length), conv.to_nbody(gas.mass).value_in(nbody_system.mass).astype('float64'),
                 conv.to_nbody(gas.x).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(gas.y).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(gas.z).value_in(nbody_system.length).astype('float64'),
                 conv.to_nbody(gas.h_smooth).value_in(nbody_system.length).astype('float64'), E_p)

      Ep_inter=E_p[0]
      

    else:
      Ep_inter=kick_f.pot_spline(conv.to_nbody(gas.mass).value_in(nbody_system.mass),
                                 conv.to_nbody(gas.x).value_in(nbody_system.length),
                                 conv.to_nbody(gas.y).value_in(nbody_system.length),
                                 conv.to_nbody(gas.z).value_in(nbody_system.length),
                                 conv.to_nbody(gas.h_smooth).value_in(nbody_system.length), conv.to_nbody(stars.mass).value_in(nbody_system.mass),
                                 conv.to_nbody(stars.x).value_in(nbody_system.length),
                                 conv.to_nbody(stars.y).value_in(nbody_system.length),
                                 conv.to_nbody(stars.z).value_in(nbody_system.length),
                                 conv.to_nbody(eps_nb).value_in(nbody_system.length))

    Ep=starcode.potential_energy+gascode.potential_energy+conv.to_si(Ep_inter|nbody_system.length**2 *nbody_system.mass/nbody_system.time**2)

    return Ep


def drift_codes(codes,tend,use_threading=False):
    """Advance each code independently to the absolute target ``tend``.

    Parameters
    ----------
    codes : sequence
        Code wrappers exposing ``evolve_model(t_end)``.
    tend : Quantity
        Absolute target time.
    use_threading : bool, optional
        If True run one Python thread per code concurrently; otherwise call
        each code sequentially. Defaults to False.

    Returns
    -------
    None
    """
    threads=[]
    for x in codes:
        offset=0.|units.s
        threads.append(threading.Thread(target=x.evolve_model, args=(tend-offset,)) )

    if use_threading:
        for x in threads:
            x.start()

        for x in threads:
            x.join()
    else:
        for x in threads:
            x.run()

    return


def evolve_system(starcode,gascode,stars,gas,chan_nb_stars,chan_stars_nb,chan_sph_gas,chan_gas_sph,
                  eps,conv,dt,tnow,tend,gamma,meanmwt,do_accretion,m_ini_sph,Cf_coup,mode):
    """Advance the coupled system by one kick-drift-kick bridge step.

    Parameters
    ----------
    starcode, gascode : Gravity, Fi
        Wrapped star and gas codes.
    stars, gas : Particles
        Working particle sets passed to the kicks and drift channels.
    chan_nb_stars : Channel
        Channel copying particle attributes from the star code particle set
        into the working ``stars`` set (for ``Gravity``,
        ``channel_code_to_local``). Used after the drift.
    chan_stars_nb : Channel
        Channel copying particle attributes from the working ``stars`` set
        into the star code particle set (for ``Gravity``,
        ``channel_local_to_code``). Used after kicks and accretion updates.
    chan_sph_gas : Channel
        Channel copying particle attributes from ``gascode.gas_particles``
        into the working ``gas`` set (for ``NewTiger``,
        ``channel_from_sph_to_gas``). Used after the drift.
    chan_gas_sph : Channel
        Channel copying particle attributes from the working ``gas`` set
        into ``gascode.gas_particles`` (for ``NewTiger``,
        ``channel_from_gas_to_sph``). Used after kicks and accretion updates.
    eps : Quantity
        Coupling softening length.
    conv : nbody_system.nbody_to_si
        Unit converter.
    dt : Quantity
        Bridge timestep.
    tnow, tend : Quantity
        Absolute start and end times of the step (``tend = tnow + dt``).
    gamma : float
        Adiabatic index for the optional accretion feedback.
    meanmwt : Quantity
        Mean molecular weight for the optional feedback.
    do_accretion : bool
        Enable the optional accretion modules (``NewTiger`` passes False).
    m_ini_sph : Quantity
        Initial mean gas particle mass used by accretion.
    Cf_coup : float
        Coupling factor passed to the gas timestep recalculation.
    mode : str
        Bridge kernel mode, ``'cpu'`` or ``'gpu'``.

    Returns
    -------
    tuple
        ``(in_sync, [t_kick_s, t_drift_s, t_copy_s, t_total_s])``. The codes
        perform a half kick, a drift to ``tend`` (both codes), and a final
        half kick; the loop breaks early with ``in_sync=False`` when the two
        code times differ by at least ``0.25*dt`` after a drift.

    Notes
    -----
    The four channels are supplied by the caller and define the copy
    directions: ``chan_nb_stars`` and ``chan_sph_gas`` read the code state
    into the working sets after the drift, while ``chan_stars_nb`` and
    ``chan_gas_sph`` write the kicked working velocities (and accretion
    updates) back into the codes. The working sets are mutated in place.
    In the collision branch a temporary channel is still built to copy
    merged-particle attributes from ``starcode.nbody_particles`` to ``stars``.
    """
    t_tot=time.time()
    tkick=0
    tdrift=0
    tcopy=0

    first=True
    in_sync=True

    while tnow<tend:
        if first:
            t1=time.time()
            kick_particles(gas,stars,eps,0.5*dt,conv,mode=mode)
            tkick+=time.time()-t1

            first=False
            #### Also do here the angular momentum feedback....
            if do_accretion:
                stars,gas=Accretion.ang_mom_feed(stars,gas,gascode.model_time+0.5*dt, gamma_ad=gamma,meanmwt=meanmwt)

        else:
            t1=time.time()
            kick_particles(gas,stars,eps,dt,conv,mode=mode)
            tkick+=time.time()-t1

            #### Also do here the angular momentum feedback....
            if do_accretion:
                stars,gas=Accretion.ang_mom_feed(stars,gas,gascode.model_time+dt, gamma_ad=gamma,meanmwt=meanmwt)

        #Before the Drift, perform a full accretion-step....
        #------------Perform the accretion step.....................................................................................................
        if do_accretion:
            t1=time.time()
            try:
                gas=recalculate_tstep_gas(gas,Cf_coup)
            except:
                chan_sph_gas.copy_attributes(['tstep'])

            stars,gas,accreted=Accretion.protostellar_accretion(stars,gas,gascode.model_time+dt,gamma_ad=gamma,meanmwt=meanmwt, mini_sph=m_ini_sph, M_neigh=50*m_ini_sph, m_int_cte=True)
            chan_gas_sph.copy_attributes(['vx','vy','vz','mass'])
            chan_stars_nb.copy_attributes(['x','y','z','vx','vy','vz','mass','radius'])
            gas_to_remove=gas[gas.mass<=(0.0|units.MSun)]
            gas_removed=len(gas_to_remove)
            if len(gas_to_remove)>0:
                gas.remove_particles(gas_to_remove)
                gas.synchronize_to(gascode.gas_particles)
                print('Mgas=',gas.mass.sum().in_(units.MSun),
                      'Mstars=',stars.mass.sum().in_(units.MSun),
                      'total=',gas.mass.sum().in_(units.MSun)+stars.mass.sum().in_(units.MSun))
                print('Accretion finished after',time.time()-t1,'s, accreted mass=',accreted,
                      ' / ',gas_removed,'sph particles removed / mass in stars=',stars.mass.sum().in_(units.MSun),
                      '/ sph particles in the simulation=',len(gas),'/ particles in sph=',len(gascode.gas_particles),
                      ' / proto_stars in sim and code=',len(stars),'/',len(starcode.particles),'/ mass in stars=',
                      stars.mass.sum().in_(units.MSun),'M_tot=',(gas.mass.sum()+stars.mass.sum()).in_(units.MSun))
                if len(gascode.gas_particles)!=len(gas):
                    print('Problema con número de partículas código y set...')
                    os.system('touch STOP')
        else:
            t1=time.time()
            chan_stars_nb.copy_attributes(['vx','vy','vz'])
            chan_gas_sph.copy_attributes(['vx','vy','vz'])
            tcopy+=time.time()-t1

        t1=time.time()
        drift_codes([starcode,gascode],tnow+dt,use_threading=False)
        tnow+=dt

        #Now synchronize the codes...
        for x in [starcode,gascode]:
            if hasattr(x,"synchronize_model"):
                x.synchronize_model()

        tdrift+=time.time()-t1

        t1=time.time()
        chan_nb_stars.copy_attributes(['x','y','z','vx','vy','vz'])
        chan_sph_gas.copy_attributes(['x','y','z','vx','vy','vz','u','mass','h_smooth','density', 'du_dt'])
        tcopy+=time.time()-t1

        if abs(starcode.model_time-gascode.model_time)>=0.25*dt: #Check if codes are synchronized....
            in_sync=False
            break

    if not first and in_sync: #We only do the final kick if the codes are synchronized....
        if len(stars)>len(starcode.nbody_particles): #In case a collision occurred.... synchronize the particle sets.....
            starcode.nbody_particles.synchronize_to(stars)
            chan_to_strs=starcode.nbody_particles.new_channel_to(stars)
            #chan_to_strs.copy_attributes(['x','y','z','vx','vy','vz','mass','radius','stage','track','Lx','Ly','Lz', 'r_interact','accretion_rate','mdot_crit','stage','track','index','lowacc_time','tkh','dt_acc'])
            chan_to_strs.copy_attributes(['x','y','z','vx','vy','vz','mass','radius','index'])

        #Now kick for a half-step
        t1=time.time()
        kick_particles(gas,stars,eps,0.5*dt,conv,mode=mode)
        tkick+=time.time()-t1

        #### Also do here the angular momentum feedback....
        if do_accretion:
            stars,gas=Accretion.ang_mom_feed(stars,gas,gascode.model_time+0.5*dt, gamma_ad=gamma,meanmwt=meanmwt)

            t1=time.time()
            chan_stars_nb.copy_attributes(['vx','vy','vz','Lx','Ly','Lz'])
            chan_gas_sph.copy_attributes(['vx','vy','vz'])
            tcopy+=time.time()-t1
        else:
            t1=time.time()
            chan_stars_nb.copy_attributes(['vx','vy','vz'])
            chan_gas_sph.copy_attributes(['vx','vy','vz'])
            tcopy+=time.time()-t1
    else:
        pass
    t_tot=time.time() - t_tot
    return in_sync, [tkick, tdrift, tcopy, t_tot]
  

