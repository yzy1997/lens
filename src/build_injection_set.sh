#!/bin/bash
#SBATCH --job-name=lens_inject
#SBATCH --account=ituomine
#SBATCH --partition=small
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --output=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_inject_%j.out
#SBATCH --error=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_inject_%j.err

set -e

# Build the paired injection training set: real 43k cutouts as base images, simulated
# arcs added on top.
#
# Why this and not more tuning of the existing simulated set: the 54k search cutouts
# were percentile-scaled to [0,1] and floored upstream, so 32.4% of every one is
# exactly zero after normalization, against 0.8% for the simulated set and 0.5% for
# COWLS. r4's real_sep = 0.9621 was separating those domains, not lenses. Taking the
# search cutouts themselves as base images removes the gap by construction.
#
# The pairing does the second job: positive = base + arc, negative = the same base
# untouched. A bright neighbouring clump is present in both twins and therefore
# carries zero label information, which closes off the shortcut behind the round-clump
# candidates r4 produced.
#
# Throughput measured at 0.87 s per base per core; ~39k bases over 64 cores is ~10 min.
# Roughly 55% of bases pass the centring gate, so expect ~21k pairs.
#
# Segmentation targets are written to injection_set_v1/intermediate_lens_only/ as the
# arc's flux image; train with --mask-kind intermediate_lens_only.

module purge
module load pytorch/2.9
source /projappl/ituomine/yangzeyu/lens/bin/activate

export OMP_NUM_THREADS=1          # the parallelism is across bases, not within numpy
cd /users/yangzeyu/code/lens/src

python3 -u build_real_injection_dataset.py \
  --search-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates \
  --search-pattern '*_4band.npy' \
  --elliptical-id-file /scratch/ituomine/cosmos-web-lens/results_yangzeyu/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --psf-tiles /scratch/ituomine/cosmos-web-lens/mock_lens_pipeline/psf_v5_30mas/tiles \
  --output /scratch/ituomine/cosmos-web-lens/results_yangzeyu/injection_set_v1 \
  --n-pairs 0 \
  --holdout-frac 0.10 \
  --renderer lenstronomy \
  --supersample 3 \
  --workers $SLURM_CPUS_PER_TASK \
  --seed 42

echo "Job finished at: $(date)"
sacct -j $SLURM_JOB_ID --format=JobID,JobName,Elapsed,MaxRSS,State
