from amuse.units import units, constants
import numpy as np
import sys
sys.path.append('/home/bcuevas/Analysis/')
from snapshot.snapshot_reader import SnapshotReader

def velocity_dispersion(stars):
    vx = stars.vx; mean_vx = stars.vx.mean()
    vy = stars.vy; mean_vy = stars.vy.mean()
    vz = stars.vz; mean_vz = stars.vz.mean()
    v2_centered = (vx - mean_vx)**2 + (vy - mean_vy)**2 + (vz - mean_vz)**2
    return v2_centered.mean().sqrt()

def virial_velocity_dispersion(stars):
    R = stars.virial_radius()
    M = stars.total_mass()
    return (constants.G*M/R).sqrt()

def critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction = None, verbose = False):

    # Safronov number and sigma
    A = ((m_stars.value_in(units.MSun))/(r_stars.value_in(units.RSun)))
    B = ((100 | units.km*units.s**-1)/(sigma))**2
    Saf_number = 9.54*A*B
    Sigma_0 = 16*np.sqrt(np.pi)*(r_stars**2)*(1 + Saf_number)

    # Critical mass
    if gas_fraction is not None:
        q = gas_fraction
    else:
        q = 0
    b = (4*np.pi*m_stars)/(3*Sigma_0*t_H*constants.G**(1/2))
    c = (1+q)
    Mcrit = (r_scale.value_in(units.pc)**(7/3)) * (b.value_in(units.MSun**1.5*units.pc**-3.5)**(2/3)) * (c**(-2/3))
    if verbose:
        print(f'Critical mass: {Mcrit} | q parameter: {q}', flush = True)
    return Mcrit | units.MSun


def relaxation_mass(r_scale, m_stars, t_H, sigma, gas_fraction=None, verbose = False):
    if gas_fraction is not None:
        q = gas_fraction
    else:
        q = 0

    N = r_scale*sigma**2/constants.G

    A = t_H * m_stars / (0.1 * ((1 + q) ** 3))
    B = A * np.log(N * (1 + q) ** 2)
    C = (constants.G / r_scale ** 3)
    Mrelax = (B ** 2 * C).in_(units.MSun)
    if verbose:
        print(f'Relaxation mass: {Mrelax} | q parameter: {q}', flush=True)
    return Mrelax

def Mbh_sim(stars):
    return stars[stars.escaped == False].mass.max()

def Mesc_sim(stars):
    return stars[stars.escaped == True].total_mass()


def dict_mass_ebh(models_list, models_names, r_scales, total_mass, t_H):
    Mcrit_model = {}
    Mrelax_model = {}
    M_BH = {}
    M_Esc = {}
    ebh_model = {}
    for model_i, m_name, r_scale_i, total_mass_i in zip(models_list, models_names, r_scales, total_mass):
        print('--------------------------------------------------', flush=True)
        print('', flush=True)
        print(f'Doing model {m_name}...', flush=True)
        print('', flush=True)
        Mcrit_model[m_name] = {}
        Mrelax_model[m_name] = {}
        M_BH[m_name] = {}
        M_Esc[m_name] = {}
        ebh_model[m_name] = {}

        sim_0 = SnapshotReader(model_i['Ph4']['sim_1'], 'stars_', 'stars_', r_scale_i, total_mass_i)
        sim_5 = SnapshotReader(model_i['Bridge']['sim_5'], 'stars_', 'gas_', r_scale_i, total_mass_i)
        sim_10 = SnapshotReader(model_i['Bridge']['sim_10'], 'stars_', 'gas_', r_scale_i, total_mass_i)
        sim_20 = SnapshotReader(model_i['Bridge']['sim_20'], 'stars_', 'gas_', r_scale_i, total_mass_i)

        stars_0 = sim_0.get_stars_snapshot(0); Mtot = stars_0.total_mass().in_(units.MSun)

        r_scale = sim_0.r_scale
        m_stars = stars_0.mass.min()
        r_stars = stars_0.radius.min()
        sigma = (stars_0.vx.std() ** 2 + stars_0.vy.std() ** 2 + stars_0.vz.std() ** 2).sqrt()

        # Snapshot at time
        N_snap_0 = sim_0.get_snap_index_at_time(t_H)
        stars_0 = sim_0.stars_i(N_snap_0)
        N_snap_5 = sim_5.get_snap_index_at_time(t_H)
        stars_5 = sim_5.stars_i(N_snap_5)
        N_snap_10 = sim_10.get_snap_index_at_time(t_H)
        stars_10 = sim_10.stars_i(N_snap_10)
        N_snap_20 = sim_20.get_snap_index_at_time(t_H)
        stars_20 = sim_20.stars_i(N_snap_20)

        # Critical mass
        Mcrit_model[m_name]['Initial_mass'] = Mtot
        Mcrit_model[m_name]['0%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction=None)
        Mcrit_model[m_name]['5%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction=0.05)
        Mcrit_model[m_name]['10%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction=0.1)
        Mcrit_model[m_name]['20%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction=0.2)

        # Relaxation mass
        Mrelax_model[m_name]['0%'] = relaxation_mass(r_scale, m_stars, t_H, sigma, gas_fraction=None)
        Mrelax_model[m_name]['5%'] = relaxation_mass(r_scale, m_stars, t_H, sigma, gas_fraction=0.05)
        Mrelax_model[m_name]['10%'] = relaxation_mass(r_scale, m_stars, t_H, sigma, gas_fraction=0.1)
        Mrelax_model[m_name]['20%'] = relaxation_mass(r_scale, m_stars, t_H, sigma, gas_fraction=0.2)

        # BH mass
        M_BH[m_name]['Mbh_0'] = Mbh_sim(stars_0).in_(units.MSun)
        M_BH[m_name]['Mbh_5'] = Mbh_sim(stars_5).in_(units.MSun)
        M_BH[m_name]['Mbh_10'] = Mbh_sim(stars_10).in_(units.MSun)
        M_BH[m_name]['Mbh_20'] = Mbh_sim(stars_20).in_(units.MSun)

        # Escaped mass
        M_Esc[m_name]['Mesc_0'] = Mesc_sim(stars_0).in_(units.MSun)
        M_Esc[m_name]['Mesc_5'] = Mesc_sim(stars_5).in_(units.MSun)
        M_Esc[m_name]['Mesc_10'] = Mesc_sim(stars_10).in_(units.MSun)
        M_Esc[m_name]['Mesc_20'] = Mesc_sim(stars_20).in_(units.MSun)

        M_NSC_0 = Mcrit_model[m_name]['Initial_mass'] - M_Esc[m_name]['Mesc_0'] - M_BH[m_name]['Mbh_0']
        M_NSC_5 = Mcrit_model[m_name]['Initial_mass'] - M_Esc[m_name]['Mesc_5'] - M_BH[m_name]['Mbh_5']
        M_NSC_10 = Mcrit_model[m_name]['Initial_mass'] - M_Esc[m_name]['Mesc_10'] - M_BH[m_name]['Mbh_10']
        M_NSC_20 = Mcrit_model[m_name]['Initial_mass'] - M_Esc[m_name]['Mesc_20'] - M_BH[m_name]['Mbh_20']

        # BH efficiency
        ebh_0 = 1 / (1 + M_NSC_0 / M_BH[m_name]['Mbh_0'])
        ebh_5 = 1 / (1 + M_NSC_5 / M_BH[m_name]['Mbh_5'])
        ebh_10 = 1 / (1 + M_NSC_10 / M_BH[m_name]['Mbh_10'])
        ebh_20 = 1 / (1 + M_NSC_20 / M_BH[m_name]['Mbh_20'])

        ebh_model[m_name]['0%'] = {'ebh': ebh_0, 'final_time': sim_0.stars_i(N_snap_0).get_timestamp().in_(units.yr)}
        ebh_model[m_name]['5%'] = {'ebh': ebh_5, 'final_time': sim_5.stars_i(N_snap_5).get_timestamp().in_(units.yr)}
        ebh_model[m_name]['10%'] = {'ebh': ebh_10, 'final_time': sim_10.stars_i(N_snap_10).get_timestamp().in_(units.yr)}
        ebh_model[m_name]['20%'] = {'ebh': ebh_20, 'final_time': sim_20.stars_i(N_snap_20).get_timestamp().in_(units.yr)}
        print('done', flush=True)
        print('', flush=True)

    return Mcrit_model, Mrelax_model, ebh_model, M_BH, M_Esc