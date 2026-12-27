from Analysis.legacy.correct_escaped import *

# Uso modificado:
stars_sample = 'stars_'
gas_sample = 'gas_'
r_scale = 0.005 | units.pc
total_mass = 10000 | units.MSun
r_esc_0 = 0.01 | units.pc

# Uso:
time_correct = time.time()
path1 = '/home/bcuevas/Simulations/Bridge/Model_C/sim_1_5/'
path2 = '/home/bcuevas/Simulations/Bridge/Model_C/sim_1_10/'
path3 = '/home/bcuevas/Simulations/Bridge/Model_C/sim_1_20/'

#Snp = snap(path1, stars_sample, gas_sample, r_scale, total_mass)
#correct_snapshots(Snp, n_cores=10, chunk_size=100, gas = True, ind_ini = 880)
#print(f'Path {Snp.path} done!')
#print('Time passed: ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - time_correct)), flush=True)
#print('')
#print('')
#print('----------------------------------------------')

#Snp = snap(path2, stars_sample, gas_sample, r_scale, total_mass)
#correct_snapshots(Snp, n_cores=10, chunk_size=100, gas = True, ind_ini = 2800)
#print(f'Path {Snp.path} done!')
#print('Time passed: ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - time_correct)), flush=True)
#print('')
#print('')
#print('----------------------------------------------')


Snp = snap(path3, stars_sample, gas_sample, r_scale, total_mass)
correct_snapshots(Snp, n_cores=10, chunk_size=100, gas = True, ind_ini = 2800)
print(f'Path {Snp.path} done!')
print('Time passed: ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - time_correct)), flush=True)
print('')
print('')
print('----------------------------------------------')

