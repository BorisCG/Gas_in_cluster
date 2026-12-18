"""Protostellar accretion and angular-momentum feedback for the bridge.

Python interface to the compiled ``Accretion_f`` extension (third-party
compiled code, not in the repository). Gas particles inside each sink's
interaction sphere transfer mass to the sink; the routine updates gas masses
and the sinks' masses, radii, positions, velocities and angular momentum.
The accretion algorithm follows Hubber, Walch & Whitworth (2013); the
Hosokawa mass-radius relation follows Hosokawa, Omukai & Yorke (2012) and
Hosokawa & Omukai (2009).

Notes
-----
``acceleration`` / ``angular momentum`` feedback and accretion rates are
returned by the compiled kernels with units converted to ``MSun``, ``pc``,
``yr`` and ``K`` before updating the AMUSE particle sets.
"""

from amuse.units import units, constants

import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_HERE)

import Accretion_f


def protostellar_accretion(stars,gas,current_time,m_int_cte=True,M_neigh=50.|units.MSun, gamma_ad=5.0/3.0,meanmwt=1.23|units.amu,MR_relation='Hosokawa',mini_sph=3.e4 /65536 |units.MSun,r_int_min=10.|units.AU,r_int_max=500.|units.AU):
  """Accrete gas onto sink particles for the current time.

  Parameters
  ----------
  stars : Particles
      Sink particles; modified in place with new masses, radii, positions,
      velocities, angular momenta, accretion diagnostics and ``dt_acc``.
  gas : Particles
      Gas particles; their masses are updated in place.
  current_time : Quantity
      Absolute simulation time [yr].
  m_int_cte : bool, optional
      If True, adjust each sink's ``r_interact`` to keep the enclosed gas
      mass close to ``M_neigh``. Defaults to True.
  M_neigh : Quantity, optional
      Target gas mass inside the interaction zone (default 50 MSun).
  gamma_ad : float, optional
      Adiabatic index used to compute gas temperature (default 5/3).
  meanmwt : Quantity, optional
      Mean molecular weight (default 1.23 amu).
  MR_relation : str, optional
      Mass-radius relation; only ``'Hosokawa'`` is available.
  mini_sph : Quantity, optional
      Minimum gas particle mass used by the accretion algorithm.
  r_int_min, r_int_max : Quantity, optional
      Allowed interaction-zone radius interval (default 10 and 500 AU).

  Returns
  -------
  tuple
      ``(stars, gas, accreted)`` where ``accreted`` is the total mass
      gained by the sinks.
  """
  maxiter=50
  #Adjustment of interaction zone radius based on enclosed mass 
  if m_int_cte:adjust_r_interact(stars,gas,M_neigh,r_int_min,r_int_max,maxiter)
     
#--------------------------------------------------------------------------------------------------------

  #Call the fortran routine to do the accretion
  sink_values,newm_star,newmacc_star,newx_star,newy_star,newz_star,newvx_star,newvy_star,newvz_star,newLx_star,newLy_star,newLz_star, newm_gas=Accretion_f.fastest_pre_acretion( gas.x.value_in(units.parsec), gas.y.value_in(units.parsec), gas.z.value_in(units.parsec), gas.vx.value_in(units.parsec/units.yr), gas.vy.value_in(units.parsec/units.yr), gas.vz.value_in(units.parsec/units.yr), stars.x.value_in(units.parsec), stars.y.value_in(units.parsec), stars.z.value_in(units.parsec), stars.vx.value_in(units.parsec/units.yr), stars.vy.value_in(units.parsec/units.yr), stars.vz.value_in(units.parsec/units.yr), stars.Lx.value_in(units.MSun*units.parsec*units.parsec/units.yr), stars.Ly.value_in(units.MSun*units.parsec*units.parsec/units.yr), stars.Lz.value_in(units.MSun*units.parsec*units.parsec/units.yr), gas.density.value_in(units.MSun/(units.parsec*units.parsec*units.parsec)), 2.*gas.h_smooth.value_in(units.parsec), ((gamma_ad-1.0)*meanmwt*gas.u/constants.kB).value_in(units.K), stars.mass.value_in(units.MSun), gas.mass.value_in(units.MSun), gas.tstep.value_in(units.yr), stars.r_interact.value_in(units.parsec), (current_time - stars.dt_acc).value_in(units.yr), gamma_ad, meanmwt.value_in(units.amu), mini_sph.value_in(units.MSun), r_int_min.value_in(units.parsec), M_neigh.value_in(units.MSun))

  #Call the python routine to apply the changes to the sets of particles
  stars,gas,accreted=fastest_accretion(stars,gas,MR_relation,sink_values,newm_star,newm_gas,newmacc_star,newx_star, newy_star,newz_star,newvx_star,newvy_star,newvz_star,newLx_star,newLy_star,newLz_star,current_time) 

  return stars,gas,accreted

#---------------------------------------------------
# The function for when the dm mass accretion is used
def fastest_accretion(stars,gas,MR_relation,sink_values,newm_star,newm_gas,newmacc_star,newx_star,newy_star,newz_star, newvx_star,newvy_star,newvz_star,newLx_star,newLy_star,newLz_star,current_time):
    """Apply accretion kernel outputs to the star and gas particle sets.

    Parameters
    ----------
    stars, gas : Particles
        Sink and gas particle sets modified in place.
    MR_relation : str
        Mass-radius relation (``'Hosokawa'`` updates stellar radii).
    sink_values : ndarray
        Per-sink diagnostic array returned by the compiled accretion kernel.
    newm_star, newm_gas, newmacc_star : ndarray
        New sink masses, gas masses and sink accretion rates.
    newx_star, newy_star, newz_star : ndarray
        New sink positions [pc].
    newvx_star, newvy_star, newvz_star : ndarray
        New sink velocities [pc/yr].
    newLx_star, newLy_star, newLz_star : ndarray
        New sink angular momenta [MSun pc**2 / yr].
    current_time : Quantity
        Absolute time [yr] stored in ``stars.dt_acc``.

    Returns
    -------
    tuple
        ``(stars, gas, accreted)``; ``accreted`` is the total mass gained.
    """

    #Update the properties of the sinks.....
    accreted=((newm_star|units.MSun)-stars.mass).sum()
    stars.accretion_rate=newmacc_star 
    stars.mass=newm_star|units.MSun
    #Positions
    stars.x=newx_star|units.parsec
    stars.y=newy_star|units.parsec
    stars.z=newz_star|units.parsec
    #Velocities
    stars.vx=newvx_star|units.parsec/units.yr
    stars.vy=newvy_star|units.parsec/units.yr
    stars.vz=newvz_star|units.parsec/units.yr
    #Angular momentum
    stars.Lx=newLx_star|units.MSun*units.parsec*units.parsec/units.yr
    stars.Ly=newLy_star|units.MSun*units.parsec*units.parsec/units.yr
    stars.Lz=newLz_star|units.MSun*units.parsec*units.parsec/units.yr
    #Expected properties from the accretion algorithm
    stars.dm_expected=sink_values[:,0]
    stars.current_neighbours=sink_values[:,1]
    stars.real_dm=sink_values[:,2]
    stars.M_int_zone=sink_values[:,3]
    stars.time_rad=sink_values[:,4]
    stars.time_disc=sink_values[:,5]
    stars.time_final=sink_values[:,6]
    stars.f_exponent=sink_values[:,7]
    stars.L_int_zone=sink_values[:,8] |units.MSun*units.parsec**2/units.yr
    stars.Erot=sink_values[:,9]  |units.MSun * units.parsec**2 * units.yr**-2
    stars.Egrav=sink_values[:,10] |units.MSun * units.parsec**2 * units.yr**-2

    #Update the masses of the sph particles...
    gas.mass=newm_gas|units.MSun

    #Now update radii according to the Hosokawa recipee (TO DO: include L. Haemmerle equations as an alternative) 
    if MR_relation=='Hosokawa':
      stars=get_radius2_hosokawa(stars,current_time)

    stars.dt_acc=current_time

    return stars,gas,accreted


##--------------------Function for angular momentum feedback---------------------------------------
def ang_mom_feed(stars,gas,current_time, gamma_ad=5.0/3.0,meanmwt=1.23|units.amu):
  """Apply angular-momentum feedback between sinks and nearby gas.

  Parameters
  ----------
  stars, gas : Particles
    Star (sink) and gas sets; velocities and stellar angular momenta are
    updated in place.
  current_time : Quantity
    Absolute simulation time [yr] used to compute the elapsed time since
    ``stars.dt_acc``.
  gamma_ad : float, optional
    Adiabatic index used for gas temperature (default 5/3).
  meanmwt : Quantity, optional
    Mean molecular weight (default 1.23 amu).

  Returns
  -------
  tuple
    ``(stars, gas)`` with updated velocities (and angular momenta for stars).
  """
  sink_values,newvx_star,newvy_star,newvz_star,newLx_star,newLy_star,newLz_star,newvx_gas, newvy_gas,newvz_gas=Accretion_f.ang_mom_feedback(gas.x.value_in(units.parsec), gas.y.value_in(units.parsec), gas.z.value_in(units.parsec), gas.vx.value_in(units.parsec/units.yr), gas.vy.value_in(units.parsec/units.yr), gas.vz.value_in(units.parsec/units.yr), stars.x.value_in(units.parsec), stars.y.value_in(units.parsec), stars.z.value_in(units.parsec), stars.vx.value_in(units.parsec/units.yr), stars.vy.value_in(units.parsec/units.yr), stars.vz.value_in(units.parsec/units.yr), stars.Lx.value_in(units.MSun*units.parsec**2/units.yr), stars.Ly.value_in(units.MSun*units.parsec**2/units.yr), stars.Lz.value_in(units.MSun*units.parsec**2/units.yr), gas.density.value_in(units.MSun/(units.parsec**3)), ((gamma_ad-1.0)*meanmwt*gas.u/constants.kB).value_in(units.K), stars.mass.value_in(units.MSun), gas.mass.value_in(units.MSun), stars.r_interact.value_in(units.parsec), (current_time - stars.dt_acc).value_in(units.yr), gamma_ad, meanmwt.value_in(units.amu) )

  #update properties of the sinks and sph particles
  #Velocities
  stars.vx=newvx_star|units.parsec/units.yr
  stars.vy=newvy_star|units.parsec/units.yr
  stars.vz=newvz_star|units.parsec/units.yr
  #Angular momentum
  stars.Lx=newLx_star|units.MSun*units.parsec*units.parsec/units.yr
  stars.Ly=newLy_star|units.MSun*units.parsec*units.parsec/units.yr
  stars.Lz=newLz_star|units.MSun*units.parsec*units.parsec/units.yr  

  gas.vx=newvx_gas   |units.parsec/units.yr
  gas.vy=newvy_gas   |units.parsec/units.yr
  gas.vz=newvz_gas   |units.parsec/units.yr

  return stars,gas



#--------Functions-------------------------------------------------------------------------------------------------------------------
def get_radius2_hosokawa(stars,dt):
  """Update sink radii/luminosities using the Hosokawa mass-radius tracks.

  Parameters
  ----------
  stars : Particles
    Sink particles with mass, accretion rate, radius, luminosity and track
    attributes; modified in place.
  dt : Quantity
    Current absolute time [yr] used to update ``lowacc_time``.

  Returns
  -------
  Particles
    The updated sink particle set.
  """

  #The critical accretion rates that divides the different evolution tracks for protostars
  Mcrit_SMS=0.04 #|units.MSun/units.yr
  Mcrit_VMS=1.e-6 #|units.MSun/units.yr
  #Mcrit_NOR=1.e-8 #|units.MSun/units.yr


  for s in stars:  #Go through every particle in the set...... 
    if s.stage==1: #For particles in the "star" stage (Their radius cannot increase again even if high accretion rates are achieved)
      s.radius=0.97*(s.mass.value_in(units.MSun)**(0.57)) |units.RSun
      s.luminosity=3.8e6 * (s.mass/(100.|units.MSun)) |units.LSun
      continue  
      
    #Now we do the following only for particles in the "protostar" stage
    if s.accretion_rate<s.mdot_crit: #If mdot is below mdot_crit, increase the time that the protostar is not maintaining the required mdot.
      s.lowacc_time+=(dt-s.dt_acc)
    else:
      s.lowacc_time=0.0|units.yr
    #if s.accretion_rate==0.0 and s.lowacc_time<s.tkh: #Do not change properties if the accretion rate is zero for less than a KH timescale...
    #  #this is to prevent that extreme variations in the radii of "protostars" in the VMS track.
    #  continue
      

    #------Check if the current mdot makes the star to enter a higher MR track.-----------------------
    if s.accretion_rate>=Mcrit_SMS and s.track in ['NORMAL','VMS']:
      s.track='SMS' 
      s.mdot_crit=Mcrit_SMS   #The critical accretion rate below which it will contract to a different MR track   
    elif s.accretion_rate>=Mcrit_VMS and s.track=='NORMAL':
      s.track='VMS'
      s.mdot_crit=Mcrit_VMS  #The critical accretion rate below which it will contract to the normal MR track

    #-----------------Check if the protostar will enter a lower MR track---------------------------------------------
    if s.lowacc_time >s.tkh: #If the star has not maintained the high mdot for more than a KH timescale, it will contract to a different M-R track
      if s.accretion_rate>=Mcrit_SMS:
        s.track='SMS'
        s.mdot_crit=Mcrit_SMS
      elif s.accretion_rate>=Mcrit_VMS and s.accretion_rate<Mcrit_SMS:
        s.track='VMS'
        s.mdot_crit=Mcrit_VMS
      elif s.accretion_rate<Mcrit_VMS:
        s.track='NORMAL'  


    #Now compute radius, luminosity and t_KH depending on the track in which the star is....
    if s.track=='SMS':
       #s.radius=2600.*(0.01*s.mass.value_in(units.MSun))**(0.5) |units.RSun  #A unique MR relation.....
       if s.mass.value_in(units.MSun)<10.:
         s.luminosity=0.6*(s.mass.value_in(units.MSun))**(5.5) *(s.radius.value_in(units.RSun))**(-0.5) |units.LSun#Luminosity according to adiabatic accretion
         alpha=0.20837
         beta=2.56978
       elif s.mass.value_in(units.MSun)>= 10. and s.mass.value_in(units.MSun)<70.:
         s.luminosity=10.*(s.mass.value_in(units.MSun))**(3.) |units.LSun #Luminosity according to KH contraction
         alpha=0.20837
         beta=2.56978
       elif s.mass.value_in(units.MSun)>=70 and s.mass.value_in(units.MSun)<600.:
         s.luminosity=3.8e6 *(s.mass/(100.|units.MSun)) |units.LSun #Eddington luminosity    
         alpha=0.91080
         beta=1.27372         
       elif s.mass.value_in(units.MSun)>=600.:
         s.luminosity=3.8e6 *(s.mass/(100.|units.MSun)) |units.LSun #Eddington luminosity
         s.stage=2
         alpha=0.5
         beta=2.41497
       s.radius=(10.**beta)*(s.mass.value_in(units.MSun)**alpha)|units.RSun

    if s.track=='VMS' and s.accretion_rate>=Mcrit_VMS:
      m_toff=0.9 * ( (s.accretion_rate/4.2e-8) * ((s.accretion_rate/1.e-3)**(-0.41/2.)) )**(2./9.27) 
      m_toff2=1.2*((s.accretion_rate/4.2e-8) * ((s.accretion_rate/1.e-3)**(-0.41/2.)) )**(2./9.27)
      alpha=26.*(m_toff**(-4.73))* ((s.accretion_rate/1.e-3)**(0.41))
      beta=alpha*(m_toff2**(7.5))
      m_ms=(beta/0.97)**(1./3.07)

      if s.mass.value_in(units.MSun)<m_toff: #Adiabatic accretion phase
        s.radius=26.*((s.mass.value_in(units.MSun))**0.27) * (s.accretion_rate/1.e-3)**(0.41) |units.RSun 
        #s.radius=16.*((s.mass.value_in(units.MSun))**0.2)  |units.RSun  
        s.luminosity=0.6*(s.mass.value_in(units.MSun))**(5.5) *(s.radius.value_in(units.RSun))**(-0.5) |units.LSun
   
      elif s.mass.value_in(units.MSun)>=m_toff and s.mass.value_in(units.MSun)<m_toff2:#Swelling phase
        s.radius=alpha*(s.mass.value_in(units.MSun))**(5.) |units.RSun  
        s.luminosity=0.6*(s.mass.value_in(units.MSun))**(5.5) *(s.radius.value_in(units.RSun))**(-0.5) |units.LSun
      elif s.mass.value_in(units.MSun)>=m_toff2 and s.mass.value_in(units.MSun)<m_ms:#KH contraction phase
        s.radius=beta*(s.mass.value_in(units.MSun))**(-2.5) |units.RSun  
        s.luminosity=10.*(s.mass.value_in(units.MSun))**(3.) |units.LSun
      elif s.mass.value_in(units.MSun)>=m_ms: #MS phase
        #print('Entering here....')
        #print(s.mass.value_in(units.MSun),2.5*10.8*(1.e3*s.accretion_rate)**(2./9.))
        s.stage=1  #It has entered the 'star' stage.... and should be given the L_edd....
        s.radius=0.97*(s.mass.value_in(units.MSun))**(0.57)   |units.RSun
        s.luminosity=3.8e6 * (s.mass/(100.|units.MSun)) |units.LSun


    if s.track=='NORMAL': #and s.accretion_rate<1.e-6:
      if s.mass.value_in(units.MSun)>=0.8:
        s.stage=1
        #s.radius=(s.mass.value_in(units.MSun))**(0.57)   |units.RSun
        s.radius=0.97*(s.mass.value_in(units.MSun)**(0.57)) |units.RSun
        s.luminosity=3.8e6 * (s.mass/(100.|units.MSun)) |units.LSun
      else:
        s.radius=26.*(s.mass.value_in(units.MSun)**(0.27) * (2.5e-7/1.e-3)**(0.41)) |units.RSun
        s.luminosity=0.6*(s.mass.value_in(units.MSun))**(5.5) *(s.radius.value_in(units.RSun))**(-0.5) |units.LSun

    if s.stage==0 and s.track=='SMS':
      s.tkh=100.*constants.G*(s.mass**2)/(s.radius*s.luminosity)
    elif s.stage==2:
      s.tkh=100.*constants.G*(s.mass**2)/(s.radius*s.luminosity)
    else:
      s.tkh=constants.G*(s.mass**2)/(s.radius*s.luminosity)
  return stars


#Function to adjust the radius of the interaction zone for the accreting sinks
def adjust_r_interact(stars,gas,M_neigh,r_int_min,r_int_max,maxiter=50):
    """Adjust each sink's interaction radius to enclose about ``M_neigh``.

    Parameters
    ----------
    stars : Particles
        Sink particles with an ``r_interact`` channel (modified in place).
    gas : Particles
        Gas particles providing the enclosed mass.
    M_neigh : Quantity
        Target enclosed gas mass.
    r_int_min, r_int_max : Quantity
        Allowed range for ``r_interact``.
    maxiter : int, optional
        Maximum adjustment iterations per sink (default 50).

    Returns
    -------
    None
    """
    #print('Adjusting I.Z',flush=True)
    for p in stars:
      i=0
      if p.r_interact<r_int_min:p.r_interact=r_int_min
      if p.r_interact>r_int_max:p.r_interact=r_int_max
      mass_in_zone=(gas.select_array(lambda x,y,z: (gas.x-p.x)**2 + (gas.y-p.y)**2 +(gas.z-p.z)**2 <= p.r_interact**2,['x','y','z'] )).mass.sum()
      
      if mass_in_zone>=0.9*M_neigh and mass_in_zone<=1.1*M_neigh:
        continue
      else:
        while mass_in_zone>1.1*M_neigh and p.r_interact>r_int_min and i<maxiter: #Reducir r_interact
          p.r_interact=max(0.9*p.r_interact,r_int_min)     
          mass_in_zone=(gas.select_array(lambda x,y,z: (gas.x-p.x)**2 + (gas.y-p.y)**2 +(gas.z-p.z)**2 <= p.r_interact**2,['x','y','z'] )).mass.sum()
          i+=1
          if p.r_interact==r_int_min:i=maxiter 
        i=0
        while mass_in_zone<0.9*M_neigh and p.r_interact<r_int_max and i<maxiter: #Aumentar r_interact
          p.r_interact=min(1.1*p.r_interact,r_int_max) 
          mass_in_zone=(gas.select_array(lambda x,y,z: (gas.x-p.x)**2 + (gas.y-p.y)**2 +(gas.z-p.z)**2 <= p.r_interact**2,['x','y','z'] )).mass.sum()
          i+=1
          if p.r_interact==r_int_max:i=maxiter
    return      
             
