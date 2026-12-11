#!/bin/bash -l
#SBATCH --job-name=offline-search-check
#SBATCH --account=def-jhessels_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=h100:2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/project/6004619/mtrudu/offline_search_validation_20261211/gpu-%j.out
#SBATCH --error=/project/6004619/mtrudu/offline_search_validation_20261211/gpu-%j.err

set -eo pipefail
source /home/mtrudu/opt/pirate/env-fir.sh
export PYTHONPATH=/project/6004619/mtrudu/pirate-offline-search:/project/6004619/mtrudu/simulator_deps/installed_env/lib/python3.11/site-packages
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUPY_CACHE_DIR="$SLURM_TMPDIR/cupy"
export CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH"
cd /project/6004619/mtrudu/pirate-offline-search
python -B -u validation/offline_search_gpu.py \
    --output-dir "/project/6004619/mtrudu/offline_search_validation_20261211/job-${SLURM_JOB_ID}"
