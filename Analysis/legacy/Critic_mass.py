from amuse.units import units, constants
import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import directories_dict as dd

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

Msun = (1 | units.MSun)
Rsun = (1 | units.RSun)

def critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction = None):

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
    print(f'Critical mass: {Mcrit} | q parameter: {q}', flush = True)
    return Mcrit | units.MSun

def relaxation_mass(r_scale, m_stars, t_H, N, gas_fraction=None, verbose = False):
    if gas_fraction is not None:
        q = gas_fraction
    else:
        q = 0

    A = t_H * m_stars / (0.1 * ((1 + q) ** 3))
    B = A * np.log(N * (1 + q) ** 2)
    C = (constants.G / r_scale ** 3)
    Mrelax = (B ** 2 * C).in_(units.MSun)
    if verbose:
        print(f'Relaxation mass: {Mrelax} | q parameter: {q}', flush=True)
    return Mrelax

def Mbh_sim(stars, t_H):
    return stars[stars.escaped == False].mass.max()

def Mesc_sim(stars, t_H):
    return stars[stars.escaped == True].total_mass()

def dict_critic_mass_ebh(models_list, models_names, r_scales, total_mass, t_H):

    Mcrit_model = {}
    ebh_model = {}
    Mrelax_model = {}
    for model_i, m_name, r_scale_i, total_mass_i in zip(models_list, models_names, r_scales, total_mass):
        print('--------------------------------------------------', flush = True)
        print('', flush = True)
        print(f'Doing model {m_name}...', flush = True)
        print('', flush = True)
        Mcrit_model[m_name] = {}
        Mrelax_model[m_name] = {}
        ebh_model[m_name] = {}

        sim_0 = SnapshotReader(model_i['Ph4']['sim_1'], 'stars_', 'stars_', r_scale_i, total_mass_i)
        sim_5 = SnapshotReader(model_i['Bridge']['sim_5'], 'stars_', 'gas_', r_scale_i, total_mass_i)
        sim_10 = SnapshotReader(model_i['Bridge']['sim_10'], 'stars_', 'gas_', r_scale_i, total_mass_i)
        sim_20 = SnapshotReader(model_i['Bridge']['sim_20'], 'stars_', 'gas_', r_scale_i, total_mass_i)

        stars_0 = sim_0.get_stars_snapshot(0)
        Mtot = stars_0.total_mass().in_(units.MSun)

        r_scale = sim_0.r_scale
        m_stars = stars_0.mass.min()
        r_stars = stars_0.radius.min()
        sigma = (stars_0.vx.std()**2 + stars_0.vy.std()**2 + stars_0.vz.std()**2).sqrt()

        # Snapshot at time
        N_snap_0 = sim_0.get_snapshot_index_at_time(t_H); stars_0 = sim_0.get_stars_snapshot(N_snap_0)
        N_snap_5 = sim_5.get_snapshot_index_at_time(t_H); stars_5 = sim_5.get_stars_snapshot(N_snap_5)
        N_snap_10 = sim_10.get_snapshot_index_at_time(t_H); stars_10 = sim_10.get_stars_snapshot(N_snap_10)
        N_snap_20 = sim_20.get_snapshot_index_at_time(t_H); stars_20 = sim_20.get_stars_snapshot(N_snap_20)

        Mcrit_model[m_name]['Initial_mass'] = sim_0.get_stars_snapshot(0).total_mass().in_(units.MSun)
        Mcrit_model[m_name]['0%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction = None)
        Mcrit_model[m_name]['5%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction = 0.05)
        Mcrit_model[m_name]['10%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction = 0.1)
        Mcrit_model[m_name]['20%'] = critic_mass(r_scale, m_stars, r_stars, sigma, t_H, gas_fraction = 0.2)
        
        Mcrit_model[m_name]['Mbh_0'] = Mbh_sim(stars_0, t_H).in_(units.MSun)
        Mcrit_model[m_name]['Mbh_5'] = Mbh_sim(stars_5, t_H).in_(units.MSun)
        Mcrit_model[m_name]['Mbh_10'] = Mbh_sim(stars_10, t_H).in_(units.MSun)
        Mcrit_model[m_name]['Mbh_20'] = Mbh_sim(stars_20, t_H).in_(units.MSun)

        Mcrit_model[m_name]['Mesc_0'] = Mesc_sim(stars_0, t_H).in_(units.MSun)
        Mcrit_model[m_name]['Mesc_5'] = Mesc_sim(stars_5, t_H).in_(units.MSun)
        Mcrit_model[m_name]['Mesc_10'] = Mesc_sim(stars_10, t_H).in_(units.MSun)
        Mcrit_model[m_name]['Mesc_20'] = Mesc_sim(stars_20, t_H).in_(units.MSun)

        Mrelax_model[m_name]['0%'] = relaxation_mass(r_scale, m_stars, t_H, Mtot / m_stars, gas_fraction=None)
        Mrelax_model[m_name]['5%'] = relaxation_mass(r_scale, m_stars, t_H, Mtot / m_stars, gas_fraction=0.05)
        Mrelax_model[m_name]['10%'] = relaxation_mass(r_scale, m_stars, t_H, Mtot / m_stars, gas_fraction=0.1)
        Mrelax_model[m_name]['20%'] = relaxation_mass(r_scale, m_stars, t_H, Mtot / m_stars, gas_fraction=0.2)

        M_NSC_0 = Mcrit_model[m_name]['Initial_mass'] - Mcrit_model[m_name]['Mesc_0'] - Mcrit_model[m_name]['Mbh_0']
        M_NSC_5 = Mcrit_model[m_name]['Initial_mass'] - Mcrit_model[m_name]['Mesc_5'] - Mcrit_model[m_name]['Mbh_5']
        M_NSC_10 = Mcrit_model[m_name]['Initial_mass'] - Mcrit_model[m_name]['Mesc_10'] - Mcrit_model[m_name]['Mbh_10']
        M_NSC_20 = Mcrit_model[m_name]['Initial_mass'] - Mcrit_model[m_name]['Mesc_20'] - Mcrit_model[m_name]['Mbh_20']

        ebh_0 = 1 / (1 + M_NSC_0 / Mcrit_model[m_name]['Mbh_0'])
        ebh_5 = 1 / (1 + M_NSC_5 / Mcrit_model[m_name]['Mbh_5'])
        ebh_10 = 1 / (1 + M_NSC_10 / Mcrit_model[m_name]['Mbh_10'])
        ebh_20 = 1 / (1 + M_NSC_20 / Mcrit_model[m_name]['Mbh_20'])

        ebh_0 = 1 / (1 + M_NSC_0 / Mcrit_model[m_name]['Mbh_0'])
        ebh_5 = 1 / (1 + M_NSC_5 / Mcrit_model[m_name]['Mbh_5'])
        ebh_10 = 1 / (1 + M_NSC_10 / Mcrit_model[m_name]['Mbh_10'])
        ebh_20 = 1 / (1 + M_NSC_20 / Mcrit_model[m_name]['Mbh_20'])

        ebh_model[m_name]['0%'] = {'ebh': ebh_0, 'final_time': sim_0.get_stars_snapshot(N_snap_0).get_timestamp().in_(units.yr)}
        ebh_model[m_name]['5%'] = {'ebh': ebh_5, 'final_time': sim_5.get_stars_snapshot(N_snap_5).get_timestamp().in_(units.yr)}
        ebh_model[m_name]['10%'] = {'ebh': ebh_10, 'final_time': sim_10.get_stars_snapshot(N_snap_10).get_timestamp().in_(units.yr)}
        ebh_model[m_name]['20%'] = {'ebh': ebh_20, 'final_time': sim_20.get_stars_snapshot(N_snap_20).get_timestamp().in_(units.yr)}

        print('done', flush = True)
        print('', flush = True)

    return Mcrit_model, ebh_model, Mrelax_model

def plot_ebh_mcrit(models_list, models_names, r_scales, total_mass, model_simbols, t_H, savepath = ''):
    # Getting info
    Mcrit_, ebh_, Mrel_ = dict_critic_mass_ebh(models_list, models_names, r_scales, total_mass, t_H)

    # Initial mass, critical mass and BH mass
    M_ini = np.array([Mcrit_[j]['Initial_mass'].value_in(units.MSun) for j in models_names])
    Mcrit_0 = np.array([Mcrit_[j]['0%'].value_in(units.MSun) for j in models_names])
    Mcrit_5 = np.array([Mcrit_[j]['5%'].value_in(units.MSun) for j in models_names])
    Mcrit_10 = np.array([Mcrit_[j]['10%'].value_in(units.MSun) for j in models_names])
    Mcrit_20 = np.array([Mcrit_[j]['20%'].value_in(units.MSun) for j in models_names])

    Mbh_0 = np.array([Mcrit_[j]['Mbh_0'].value_in(units.MSun) for j in models_names])
    Mbh_5 = np.array([Mcrit_[j]['Mbh_5'].value_in(units.MSun) for j in models_names])
    Mbh_10 = np.array([Mcrit_[j]['Mbh_10'].value_in(units.MSun) for j in models_names])
    Mbh_20 = np.array([Mcrit_[j]['Mbh_20'].value_in(units.MSun) for j in models_names])

    # BH efficiency, BH fraction, time simulation
    ebh_0 = np.array([ebh_[i]['0%']['ebh'] for i in models_names]); t_sim_0 = np.array([ebh_[i]['0%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr
    ebh_5 = np.array([ebh_[i]['5%']['ebh'] for i in models_names]); t_sim_5 = np.array([ebh_[i]['5%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr
    ebh_10 = np.array([ebh_[i]['10%']['ebh'] for i in models_names]); t_sim_10 = np.array([ebh_[i]['10%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr
    ebh_20 = np.array([ebh_[i]['20%']['ebh'] for i in models_names]); t_sim_20 = np.array([ebh_[i]['20%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr

    # Crear subplots sin espacio horizontal
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    plt.subplots_adjust(wspace=0)  # Eliminar espacio horizontal entre subplots
    colors = ['blue', 'green', 'red', 'purple']

    mask_0 = t_sim_0 < t_H*0.95; ebh_0[mask_0] = np.nan
    mask_5 = t_sim_5 < t_H*0.95; ebh_5[mask_5] = np.nan
    mask_10 = t_sim_10 < t_H*0.95; ebh_10[mask_10] = np.nan
    mask_20 = t_sim_20 < t_H*0.95; ebh_20[mask_20] = np.nan



    # Primer gráfico
    for i, model in enumerate(models_names):
        M_ini_model_i = np.array([M_ini[i], M_ini[i]*1.05, M_ini[i]*1.1, M_ini[i]*1.2])
        e_bh_i = np.array([ebh_0[i], ebh_5[i], ebh_10[i], ebh_20[i]])
        mask = e_bh_i.argsort()
        axes[0].plot(M_ini_model_i[mask], e_bh_i[mask], ls = '--', color = 'grey', alpha = 0.7)

    axes[0].plot(M_ini[0], ebh_0[0], linestyle='', marker = '.', color = colors[0], label = '0%')
    axes[0].plot(M_ini[0]*1.05, ebh_5[0], linestyle='', marker = '.', color = colors[1], label = '5%')
    axes[0].plot(M_ini[0]*1.1, ebh_10[0], linestyle='', marker = '.', color = colors[2], label = '10%')
    axes[0].plot(M_ini[0]*1.2, ebh_20[0], linestyle='', marker = '.', color = colors[3], label = '20%')
    axes[0].set_xscale('log')  # Escala logarítmica en x

    for i, simbol_i in enumerate(model_simbols):
        axes[0].plot(M_ini[i], ebh_0[i], marker = simbol_i, ls = '', color = colors[0])
        axes[0].plot(M_ini[i]*1.05, ebh_5[i], marker = simbol_i, ls = '', color = colors[1])
        axes[0].plot(M_ini[i]*1.1, ebh_10[i], marker = simbol_i, ls = '', color = colors[2])
        axes[0].plot(M_ini[i]*1.2, ebh_20[i], marker = simbol_i, ls = '', color = colors[3])
        
        axes[1].plot(M_ini[i]/Mcrit_0[i], ebh_0[i], marker = simbol_i, ls = '', color = 'black', label = f'{models_names[i]}')
        axes[1].plot(M_ini[i]/Mcrit_0[i], ebh_0[i], marker = simbol_i, ls = '', color = colors[0])
        axes[1].plot(M_ini[i]*1.05/Mcrit_5[i], ebh_5[i], marker = simbol_i, ls = '', color = colors[1])
        axes[1].plot(M_ini[i]*1.1/Mcrit_10[i], ebh_10[i], marker = simbol_i, ls = '', color = colors[2])
        axes[1].plot(M_ini[i]*1.2/Mcrit_20[i], ebh_20[i], marker = simbol_i, ls = '', color = colors[3])

    axes[0].legend(title='gas %')

    pos_ax1 = axes[1].get_position()
    x_right = pos_ax1.x1  # Borde derecho del gráfico derecho
    y_top = pos_ax1.y1  # Borde superior del gráfico derecho

    axes[1].legend(loc='upper left',
                   bbox_to_anchor=(x_right, y_top),
                   bbox_transform=fig.transFigure,
                   ncol=1,
                   framealpha=0.8,
                   fontsize=8)

    # Ajustar etiquetas para que no se solapen
    axes[0].set_xlabel(r'$M(M_\odot)$')
    
    axes[1].set_xscale('log')  # Escala logarítmica en x
    axes[1].set_xlabel(r'$M / M_{crit}$')

    axes[0].set_ylabel(r'$\epsilon_{BH}$')
    
    plt.savefig(savepath + 'Mcrit_ebh.png', dpi = 300)
    
    plt.show()
    return

def plot_ebh_fgas(models_list, models_names, r_scales, total_mass, model_simbols, t_H, savepath = ''):
    # Getting info
    Mcrit_, ebh_, Mrel_ = dict_critic_mass_ebh(models_list, models_names, r_scales, total_mass, t_H)

    # Initial mass, critical mass and BH mass
    M_ini = np.array([Mcrit_[j]['Initial_mass'].value_in(units.MSun) for j in models_names])
    f_gas = np.array([0., 0.05, 0.1, 0.2])

    Mbh_0 = np.array([Mcrit_[j]['Mbh_0'].value_in(units.MSun) for j in models_names])
    Mbh_5 = np.array([Mcrit_[j]['Mbh_5'].value_in(units.MSun) for j in models_names])
    Mbh_10 = np.array([Mcrit_[j]['Mbh_10'].value_in(units.MSun) for j in models_names])
    Mbh_20 = np.array([Mcrit_[j]['Mbh_20'].value_in(units.MSun) for j in models_names])

    # BH efficiency, BH fraction
    ebh_0 = np.array([ebh_[i]['0%']['ebh'] for i in models_names])
    ebh_5 = np.array([ebh_[i]['5%']['ebh'] for i in models_names])
    ebh_10 = np.array([ebh_[i]['10%']['ebh'] for i in models_names])
    ebh_20 = np.array([ebh_[i]['20%']['ebh'] for i in models_names])

    # Crear subplots sin espacio horizontal
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    plt.subplots_adjust(wspace=0)  # Eliminar espacio horizontal entre subplots
    colors = ['blue', 'green', 'red', 'purple']

    # Primer gráfico
    for i, model in enumerate(models_names):
        M_ini_model_i = np.array([M_ini[i], M_ini[i], M_ini[i], M_ini[i]])
        Mbh_i = np.array([Mbh_0[i], Mbh_5[i], Mbh_10[i], Mbh_20[i]])/M_ini[i]
        axes[0].plot(M_ini_model_i, Mbh_i, ls = '--', color = 'grey', alpha = 0.7)
    axes[0].plot(M_ini, Mbh_0/M_ini, ls = '--', color = colors[0], label = '0%')
    axes[0].plot(M_ini, Mbh_5/M_ini, ls = '--', color = colors[1], label = '5%')
    axes[0].plot(M_ini, Mbh_10/M_ini, ls = '--', color = colors[2], label = '10%')
    axes[0].plot(M_ini, Mbh_20/M_ini, ls = '--', color = colors[3], label = '20%')
    axes[0].set_xscale('log')  # Escala logarítmica en x

    # Segundo gráfico
    for i, simbol_i in enumerate(model_simbols):
        axes[0].plot(M_ini[i], Mbh_0[i]/M_ini[i], marker = simbol_i, ls = '', color = colors[0])
        axes[0].plot(M_ini[i], Mbh_5[i]/M_ini[i], marker = simbol_i, ls = '', color = colors[1])
        axes[0].plot(M_ini[i], Mbh_10[i]/M_ini[i], marker = simbol_i, ls = '', color = colors[2])
        axes[0].plot(M_ini[i], Mbh_20[i]/M_ini[i], marker = simbol_i, ls = '', color = colors[3])

        axes[1].plot(f_gas[:4], np.array([ebh_0[i], ebh_5[i], ebh_10[i], ebh_20[i]]), ls = '--', color = 'grey')
        axes[1].plot(f_gas[0], ebh_0[i], marker = simbol_i, ls = '', color = 'black', label = f'{models_names[i]}')
        axes[1].plot(f_gas[0], ebh_0[i], marker = simbol_i, ls = '', color = colors[0])
        axes[1].plot(f_gas[1], ebh_5[i], marker = simbol_i, ls = '', color = colors[1])
        axes[1].plot(f_gas[2], ebh_10[i], marker = simbol_i, ls = '', color = colors[2])
        axes[1].plot(f_gas[3], ebh_20[i], marker = simbol_i, ls = '', color = colors[3])

    axes[0].legend(title='gas %')

    pos_ax1 = axes[1].get_position()
    x_right = pos_ax1.x1  # Borde derecho del gráfico derecho
    y_top = pos_ax1.y1  # Borde superior del gráfico derecho

    axes[1].legend(loc='upper left',
                   bbox_to_anchor=(x_right, y_top),
                   bbox_transform=fig.transFigure,
                   ncol=1,
                   framealpha=0.8,
                   fontsize=8)

    # Ajustar etiquetas para que no se solapen
    axes[0].set_xlabel(r'$M(M_\odot)$')
    axes[1].set_xlabel(r'$f_{gas}$')
    axes[0].set_title(r'$M_{BH}/M(M_\odot)$')
    axes[1].set_title(r'$e_{BH}$')
    plt.savefig(savepath + 'fgas_ebh.png', dpi = 300)
    plt.show()
    return


def plot_ebh_diff_mcrit(models_list, models_names, r_scales, total_mass, model_simbols, t_H, savepath=''):
    # Getting info
    Mcrit_, ebh_, Mrel_ = dict_critic_mass_ebh(models_list, models_names, r_scales, total_mass, t_H)

    # Initial mass, critical mass and BH mass
    M_ini = np.array([Mcrit_[j]['Initial_mass'].value_in(units.MSun) for j in models_names])
    Mcrit_0 = np.array([Mcrit_[j]['0%'].value_in(units.MSun) for j in models_names])
    Mcrit_5 = np.array([Mcrit_[j]['5%'].value_in(units.MSun) for j in models_names])
    Mcrit_10 = np.array([Mcrit_[j]['10%'].value_in(units.MSun) for j in models_names])
    Mcrit_20 = np.array([Mcrit_[j]['20%'].value_in(units.MSun) for j in models_names])

    # BH efficiency, BH fraction
    ebh_0 = np.array([ebh_[i]['0%']['ebh'] for i in models_names])
    ebh_5 = np.array([ebh_[i]['5%']['ebh'] for i in models_names])
    ebh_10 = np.array([ebh_[i]['10%']['ebh'] for i in models_names])
    ebh_20 = np.array([ebh_[i]['20%']['ebh'] for i in models_names])

    # Crear subplots sin espacio horizontal
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    plt.subplots_adjust(wspace=0)  # Eliminar espacio horizontal entre subplots
    colors = ['blue', 'green', 'red', 'purple']


    axes[0].plot(M_ini[0], ebh_0[0], linestyle='', marker='.', color=colors[0], label='0%')
    axes[0].plot(M_ini[0] * 1.05, ebh_5[0], linestyle='', marker='.', color=colors[1], label='5%')
    axes[0].plot(M_ini[0] * 1.1, ebh_10[0], linestyle='', marker='.', color=colors[2], label='10%')
    axes[0].plot(M_ini[0] * 1.2, ebh_20[0], linestyle='', marker='.', color=colors[3], label='20%')

    axes[0].set_xscale('log')  # Escala logarítmica en x
    axes[1].set_xscale('log')  # Escala logarítmica en x


    for i, simbol_i in enumerate(model_simbols):

        dif_i = M_ini[i] - Mcrit_0[i]

        if dif_i >= 0:
            ind_plot = 1
        else:
            ind_plot = 0

        axes[ind_plot].plot(M_ini[i] / Mcrit_0[i], ebh_0[i], marker=simbol_i, ls='', color='black', label=f'{models_names[i]}')
        axes[ind_plot].plot(M_ini[i] / Mcrit_0[i], ebh_0[i], marker=simbol_i, ls='', color=colors[0])
        axes[ind_plot].plot(M_ini[i] * 1.05 / Mcrit_5[i], ebh_5[i], marker=simbol_i, ls='', color=colors[1])
        axes[ind_plot].plot(M_ini[i] * 1.1 / Mcrit_10[i], ebh_10[i], marker=simbol_i, ls='', color=colors[2])
        axes[ind_plot].plot(M_ini[i] * 1.2 / Mcrit_20[i], ebh_20[i], marker=simbol_i, ls='', color=colors[3])


    axes[0].legend(title='gas %')
    axes[1].legend(title='Model')

    # Ajustar etiquetas para que no se solapen
    axes[0].set_xlabel(r'$M_{crit})/ M_{crit}$')
    axes[1].set_xlabel(r'$(M_{crit})/ M_{crit}$')

    axes[0].set_ylabel(r'$\epsilon_{BH}$')

    plt.savefig(savepath + 'Mcrit_ebh_diff.png', dpi=300)

    plt.show()
    return


def plot_vs_mcrit(models_list, models_names, r_scales, total_mass, model_simbols, t_H, savepath='', quantity_toplot='ebh', do_mass_coef = False):

    # Getting info
    Mcrit_, ebh_, Mrel_ = dict_critic_mass_ebh(models_list, models_names, r_scales, total_mass, t_H)

    # Initial mass, critical mass and BH mass
    M_ini = np.array([Mcrit_[j]['Initial_mass'].value_in(units.MSun) for j in models_names])

    Mcrit_0 = np.array([Mcrit_[j]['0%'].value_in(units.MSun) for j in models_names])
    Mcrit_5 = np.array([Mcrit_[j]['5%'].value_in(units.MSun) for j in models_names])
    Mcrit_10 = np.array([Mcrit_[j]['10%'].value_in(units.MSun) for j in models_names])
    Mcrit_20 = np.array([Mcrit_[j]['20%'].value_in(units.MSun) for j in models_names])

    Mrelax_0 = np.array([Mrel_[j]['0%'].value_in(units.MSun) for j in models_names])
    Mrelax_5 = np.array([Mrel_[j]['5%'].value_in(units.MSun) for j in models_names])
    Mrelax_10 = np.array([Mrel_[j]['10%'].value_in(units.MSun) for j in models_names])
    Mrelax_20 = np.array([Mrel_[j]['20%'].value_in(units.MSun) for j in models_names])

    # Simulation times
    t_sim_0 = np.array([ebh_[i]['0%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr
    t_sim_5 = np.array([ebh_[i]['5%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr
    t_sim_10 = np.array([ebh_[i]['10%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr
    t_sim_20 = np.array([ebh_[i]['20%']['final_time'].value_in(units.yr) for i in models_names]) | units.yr

    # quantity to plot
    if quantity_toplot=='ebh':
        y_0 = np.array([ebh_[i]['0%']['ebh'] for i in models_names])
        y_5 = np.array([ebh_[i]['5%']['ebh'] for i in models_names])
        y_10 = np.array([ebh_[i]['10%']['ebh'] for i in models_names])
        y_20 = np.array([ebh_[i]['20%']['ebh'] for i in models_names])

    elif quantity_toplot=='Mbh':
        y_0 = np.array([Mcrit_[j]['Mbh_0']/Mcrit_[j]['Initial_mass'] for j in models_names])
        y_5 = np.array([Mcrit_[j]['Mbh_5']/Mcrit_[j]['Initial_mass'] for j in models_names])
        y_10 = np.array([Mcrit_[j]['Mbh_10']/Mcrit_[j]['Initial_mass'] for j in models_names])
        y_20 = np.array([Mcrit_[j]['Mbh_20']/Mcrit_[j]['Initial_mass'] for j in models_names])

    elif quantity_toplot=='Mesc':
        y_0 = np.array([Mcrit_[j]['Mesc_0'] / Mcrit_[j]['Initial_mass'] for j in models_names])
        y_5 = np.array([Mcrit_[j]['Mesc_5'] / Mcrit_[j]['Initial_mass'] for j in models_names])
        y_10 = np.array([Mcrit_[j]['Mesc_10'] / Mcrit_[j]['Initial_mass'] for j in models_names])
        y_20 = np.array([Mcrit_[j]['Mesc_20'] / Mcrit_[j]['Initial_mass'] for j in models_names])

    else:
        raise ValueError('quantity_toplot must be either "ebh", "Mbh" or "Mesc"')

    # Filter only finished similations
    mask_0 = t_sim_0 < t_H * 0.95; y_0[mask_0] = np.nan
    mask_5 = t_sim_5 < t_H * 0.95; y_5[mask_5] = np.nan
    mask_10 = t_sim_10 < t_H * 0.95; y_10[mask_10] = np.nan
    mask_20 = t_sim_20 < t_H * 0.95; y_20[mask_20] = np.nan

    # subplots
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    plt.subplots_adjust(wspace=0)

    colors = ['blue', 'green', 'red', 'purple']
    porcentajes = ['0%', '5%', '10%', '20%']

    # Diccionarios para guardar los elementos de las leyendas
    legend_elements_izq = []
    legend_elements_der = []

    # Graficar todos los puntos
    for i, simbol_i in enumerate(model_simbols):
        dif_i = M_ini[i] - Mcrit_0[i]

        if dif_i >= 0:
            ind_plot = 1
        else:
            ind_plot = 0


        if do_mass_coef:
            # Graficar cada porcentaje con su color
            axes[ind_plot].plot(np.sqrt(Mrelax_0[i]/Mcrit_0[i]), y_0[i],
                                marker=simbol_i, ls='', color=colors[0], markersize=8)
            axes[ind_plot].plot(np.sqrt(Mrelax_5[i]/Mcrit_5[i]), y_5[i],
                                marker=simbol_i, ls='', color=colors[1], markersize=8)
            axes[ind_plot].plot(np.sqrt(Mrelax_10[i]/Mcrit_10[i]), y_10[i],
                                marker=simbol_i, ls='', color=colors[2], markersize=8)
            axes[ind_plot].plot(np.sqrt(Mrelax_20[i]/Mcrit_20[i]), y_20[i],
                                marker=simbol_i, ls='', color=colors[3], markersize=8)

        else:
            # Graficar cada porcentaje con su color
            axes[ind_plot].plot(M_ini[i] / Mcrit_0[i], y_0[i],
                                marker=simbol_i, ls='', color=colors[0], markersize=8)
            axes[ind_plot].plot(M_ini[i] * 1.05 / Mcrit_0[i], y_5[i],
                                marker=simbol_i, ls='', color=colors[1], markersize=8)
            axes[ind_plot].plot(M_ini[i] * 1.1 / Mcrit_0[i], y_10[i],
                                marker=simbol_i, ls='', color=colors[2], markersize=8)
            axes[ind_plot].plot(M_ini[i] * 1.2 / Mcrit_0[i], y_20[i],
                                marker=simbol_i, ls='', color=colors[3], markersize=8)

        # Crear elemento para leyenda de modelos
        legend_element = Line2D([0], [0], marker=simbol_i, color='w',
                                markerfacecolor='black', label=models_names[i],
                                markersize=8)

        # Agregar a la leyenda correspondiente
        if ind_plot == 0:
            legend_elements_izq.append(legend_element)
        else:
            legend_elements_der.append(legend_element)

    # Colors legend
    legend_elements_color = [Line2D([0], [0], marker='o', color='w',
                                    markerfacecolor=colors[j], label=porcentajes[j])
                             for j in range(4)]

    # Crear la leyenda de colores en axes[0]
    legend_color = axes[0].legend(handles=legend_elements_color, title='gas %',
                                  loc='upper right', framealpha=0.8, fontsize=9)

    # ETIQUETAS DE MODELOS COMO FILA ÚNICA SOBRE CADA GRÁFICO
    if legend_elements_izq:
        legend1 = axes[0].legend(handles=legend_elements_izq, title=r'$M_{ini}<M_{crit}$',
                                 loc='upper center', bbox_to_anchor=(0.5, 1.12),
                                 ncol=6, framealpha=0.8, fontsize=8, title_fontsize=9)
        axes[0].add_artist(legend_color)  # Volver a agregar la leyenda de colores

    if legend_elements_der:
        axes[1].legend(handles=legend_elements_der, title=r'$M_{ini}>M_{crit}$',
                       loc='upper center', bbox_to_anchor=(0.5, 1.12),
                       ncol=6, framealpha=0.8, fontsize=8, title_fontsize=9)

    # Configurar escalas
    axes[0].set_xscale('log')
    axes[1].set_xscale('log')

    # Etiquetas
    if do_mass_coef:
        axes[0].set_xlabel(r'$\sqrt{M_{relax}/M_{crit}}$')
        axes[1].set_xlabel(r'$\sqrt{M_{relax}/M_{crit}}$')
    else:
        axes[0].set_xlabel(r'$M_{ini}/M_{crit}$')
        axes[1].set_xlabel(r'$M_{ini}/M_{crit}$')

    if quantity_toplot=='ebh':
        axes[0].set_ylabel(r'$\epsilon_{BH}$')

    if quantity_toplot == 'Mbh':
        axes[0].set_ylabel(r'$M_{BH}/M_{crit}$')

    if quantity_toplot == 'Mesc':
        axes[0].set_ylabel(r'$M_{Esc}/M_{crit}$')

    xmin = min(axes[0].get_xlim()[0], axes[1].get_xlim()[0])
    xmax = max(axes[0].get_xlim()[1], axes[1].get_xlim()[1])

    axes[0].set_xlim(xmin, xmax)
    axes[1].set_xlim(xmin, xmax)

    plt.tight_layout()
    plt.subplots_adjust(top=0.8)  # Mantener el espacio original para las etiquetas superiores

    if do_mass_coef:
        plt.savefig(savepath + f'Coef_mass_vs_{quantity_toplot}.png', dpi=300)
    else:
        plt.savefig(savepath + f'Mcrit_{quantity_toplot}_diff.png', dpi=300)

    plt.show()
IC = dd.IC

#---------- Configuraciones
Mod_list = [dd.Model_A, dd.Model_B, dd.Model_C, dd.Model_D, dd.Model_F,
            dd.Model_H, dd.Model_I, dd.Model_J, dd.Model_K, dd.Model_L, dd.Model_M, dd.Model_N]
Mod_names = ['A', 'B', 'C', 'D', 'F', 'H', 'I', 'J', 'K', 'L', 'M', 'N']

Rsc_list = [IC['A']['rscale'], IC['B']['rscale'], IC['C']['rscale'], IC['D']['rscale'], IC['F']['rscale'], IC['H']['rscale'],
            IC['I']['rscale'], IC['J']['rscale'], IC['K']['rscale'], IC['L']['rscale'], IC['M']['rscale'], IC['N']['rscale']]

Mtot_list = [IC['A']['Mass'], IC['B']['Mass'], IC['C']['Mass'], IC['D']['Mass'], IC['F']['Mass'], IC['H']['Mass'],
             IC['I']['Mass'], IC['J']['Mass'], IC['K']['Mass'], IC['L']['Mass'], IC['M']['Mass'], IC['N']['Mass']]

simbols_list = ['v', 'D', 'o', 'p', 'h', 'H', 'd', '<','>','*', 'P', 'X']

plot_vs_mcrit(models_list = Mod_list,
              models_names = Mod_names,
              r_scales = Rsc_list,
              total_mass = Mtot_list,
              model_simbols = simbols_list,
              t_H = 5e6 | units.yr,
              savepath = '/home/bcuevas/Analysis/output/',
              quantity_toplot='ebh',
              do_mass_coef = False)

#plot_vs_mcrit(models_list = Mod_list,
#              models_names = Mod_names,
#              r_scales = Rsc_list,
#              total_mass = Mtot_list,
#              model_simbols = simbols_list,
#              t_H = 5e6 | units.yr,
#              savepath = '/home/bcuevas/Analysis/output/',
#              quantity_toplot='ebh',
#              do_mass_coef = False)

#plot_vs_mcrit(models_list = Mod_list,
#               models_names = Mod_names,
#               r_scales = Rsc_list,
#               total_mass = Mtot_list,
#               model_simbols = simbols_list,
#               t_H = 5e6 | units.yr,
#               savepath = '/home/bcuevas/Analysis/Plots/',
#               quantity_toplot='ebh')

#plot_ebh_fgas(models_list = Mod_list,
#              models_names = Mod_names,
#              r_scales = Rsc_list,
#              total_mass = Mtot_list,
#              model_simbols = simbols_list,
#              t_H = 5e6 | units.yr,
#              savepath = '/home/bcuevas/Analysis/Plots/')

#plot_ebh_mcrit(models_list = Mod_list,
#               models_names = Mod_names,
#               r_scales = Rsc_list,
#               total_mass = Mtot_list,
#               model_simbols = simbols_list,
#               t_H = 5e6 | units.yr,
#               savepath = '/home/bcuevas/Analysis/Plots/')
