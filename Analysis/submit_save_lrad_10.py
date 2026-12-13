#!/bin/bash
#SBATCH --job-name=Lrad
#SBATCH --partition=kurruf_gpu
#SBATCH --output=/home/bcuevas/Analysis/output/0_output.txt
#SBATCH --error=/home/bcuevas/Analysis/output/0_error.txt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=7

#----------------- Modules
module load Python/3.11.4 cuda/12.2 fftw/3.3.10 gcc/12.2.0 gsl/2.7.1 hdf5/1.14.1-2 openmpi/4.1.5
#-----------------


#----------------- Some initial configurations
export OMP_NUM_THREADS=1

export OMPI_MCA_rmaps_base_oversubscribe=yes
export OMPI_MCA_mpi_warn_on_fork=0

# Limpieza y configuración
ulimit -s unlimited
ipcrm -a 2>/dev/null || true

# Configura PMIX/MPI
export PMIX_MCA_gds=hash
export PMIX_MCA_pmix_server_verbose=0
#-----------------


mpirun -n 1 --oversubscribe /home/bcuevas/amuse/amuse.sh /home/bcuevas/Analysis/save_lrad_10.py --model A --n-workers 6 &
mpirun -n 1 --oversubscribe /home/bcuevas/amuse/amuse.sh /home/bcuevas/Analysis/save_lrad_10.py --model C --n-workers 6 &
mpirun -n 1 --oversubscribe /home/bcuevas/amuse/amuse.sh /home/bcuevas/Analysis/save_lrad_10.py --model J --n-workers 6 &
mpirun -n 1 --oversubscribe /home/bcuevas/amuse/amuse.sh /home/bcuevas/Analysis/save_lrad_10.py --model N --n-workers 6
