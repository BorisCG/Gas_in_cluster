# Script to model protostars embedded in gas cloud with a plummer density profile (for both gas and protostars).
# Collisions are treated using the sticky sphere approximation, with mass and linear momentum conservation.
# Ejections are included by comparing potential and kinetic energy once a star is beyond 20 times the initial virial radius of the cloud.

###--- Libraries to be used ---###
from Ph4_Gravity import Ph4Gravity, main, new_option_parser
from Gravity import Gravity
from amuse.units import units, nbody_system
from amuse.community.petar.interface import Petar
import numpy as np

###############################################################################################################################
######################################################### Super Class #########################################################
#_____________________________________________________________________________________________________________________________#

class PetarGravity(Ph4Gravity):

    def initialize_code(self, mode_nbody = 'cpu', n_workers_nbody = 8):

        # --- Creating code
        nbody_code = Petar(self.converter, mode = mode_nbody, number_of_workers=n_workers_nbody,redirection='none', verbose=False)

        # --- Code setup
        nbody_code.initialize_code()
        nbody_code.parameters.epsilon_squared = (1 | units.RSun) ** 2

        self.stars_code = Gravity(gravity_code = nbody_code, bodies = self.particles, t_start=self.time_simulation, path = self.path)
        self.n_workers_nbody = n_workers_nbody
        return

    def write_snap_info(self, t_start = 0 | units.yr, initialize = False):
        if initialize:
            if self.snapshot_info.tell() == 0:
                self.snapshot_info.write('N_Snap,Time_nbody_yr,code_tstep_yr,r_bin_Rsun,r_out_Rsun,r_search_min_Rsun,ratio_r_cut'+ '\n')
                self.snapshot_info.flush()
            return

        self.snapshot_info.write(','.join(map(str, [self.last_snap,
                                                    (self.stars_code.model_time + t_start).value_in(units.yr),
                                                    self.stars_code.parameters.timestep.value_in(units.yr),
                                                    self.stars_code.parameters.r_bin.value_in(units.RSun),
                                                    self.stars_code.parameters.r_out.value_in(units.RSun),
                                                    self.stars_code.parameters.r_search_min.value_in(units.RSun),
                                                    self.stars_code.parameters.ratio_r_cut])) + '\n')
        self.snapshot_info.flush()

    def print_stats(self):

        print('|Amuse| #####################################', flush=True)

        #######################',flush=True)
        print('|Amuse| # --- System initialized ---', flush=True)
        print('|Amuse| #', flush=True)
        print('|Amuse| # Model status:', self.status, flush=True)

        # System properties
        print('|Amuse| # Path writing: ', self.path, flush=True)

        # Stars system
        print('|Amuse| #', flush=True)
        print('|Amuse| # ###------   Stars system   ------###', flush=True)
        print('|Amuse| # Total mass: ', self.stars_code.particles.total_mass().in_(units.MSun), flush=True)
        print('|Amuse| # Particles masses: ', np.unique(self.stars_code.particles.mass.value_in(units.MSun)), ' [MSun]',
              flush=True)
        print('|Amuse| # Particles radius:', np.unique(self.stars_code.particles.radius.value_in(units.RSun)), ' [RSun]',
              flush=True)
        print('|Amuse| # Nstars: ', len(self.stars_code.particles), flush=True)
        print('|Amuse| # Virial radius: ', self.stars_code.particles.virial_radius().in_(units.pc), flush=True)
        print('|Amuse| #', flush=True)
        print('|Amuse| # Code name: ', self.stars_code.code.model_name, flush=True)
        print('|Amuse| # Code mode: ', self.stars_code.code._options['mode'], flush=True)
        print('|Amuse| # Number of workers', self.n_workers_nbody, flush=True)
        print('|Amuse| # Epsilon squared: ', self.stars_code.code.parameters.epsilon_squared.in_(units.RSun ** 2), flush=True)
        print('|Amuse| # Sim time=', self.time_simulation.in_(units.yr), flush=True)
        print('|Amuse| #', flush=True)
        print('|Amuse| #####################################', flush=True)

        return
        

###############################################################################################################################

def main(total_mass, r_scale, n_stars, path_write, restart=True, r_stars=4.7 | units.RSun, mode_nbody='cpu',
         n_workers_nbody=8, t_end=5e5 | units.yr, dt_output=1 | nbody_system.time, max_iter=200, seed=2025, d_esc=10 | units.pc):

    print('|Amuse| Random seed: ', seed, flush=True)
    np.random.seed(seed)

    code = PetarGravity(total_mass, r_scale, n_stars, path_write, restart=restart,
                        r_stars=r_stars, d_esc=d_esc)

    code.setup(mode_nbody, n_workers_nbody)

    code.evolve_model(t_end=t_end, dt_output=dt_output, compression_level=7, max_iter=max_iter)

if __name__ == "__main__":
    print('|Amuse| #########  STARTING AMUSE SIMULATION  ##############')
    o, arguments  = new_option_parser().parse_args()
    main(**o.__dict__)
