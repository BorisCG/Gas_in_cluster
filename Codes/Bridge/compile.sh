#!/bin/bash
#SBATCH --job-name=Bridge_compilation
#SBATCH --partition=mapu
#SBATCH --output=/home/bcuevas/Codes/Bridge/compile_out.txt
#SBATCH --error=/home/bcuevas/Codes/Bridge/compile_err.txt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=boris.cuevas@ug.uchile.cl


module load Python/3.11.4 cuda/12.2 fftw/3.3.10 gcc/12.2.0 gsl/2.7.1 hdf5/1.14.1-2 openmpi/4.1.5

. /home/bcuevas/Amuse-env/bin/activate

python3 -m numpy.f2py -c Kick_new_improved.f90 --f90flags="-fopenmp" -m kick_f -lgomp
python3 -m numpy.f2py -c Accretion.f90 -m Accretion_f
nvcc -Xcompiler -fPIC -shared -o kick_gpu.so kick_gpu.cu
