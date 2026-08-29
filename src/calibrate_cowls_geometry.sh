#!/bin/bash
#SBATCH --job-name=lens_calib
#SBATCH --account=ituomine
#SBATCH --partition=gputest
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_calib_%j.out
#SBATCH --error=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_calib_%j.err

set -e

# Score the 435 known-real COWLS lenses with r4's weights and write out the same
# geometry columns the 43k search produces.
#
# Why: the r4 candidate list has mean best_elongation 1.84, i.e. the classifier is
# picking round clumps rather than arcs. But we have never measured what this
# pipeline's geometry metrics read on a *confirmed* lens, so every threshold used
# for re-ranking so far has been guessed. This run supplies the reference
# distribution — after it, elongation/tangent/distance cuts are measured, not assumed.
#
# It also answers a second question: does the segmentation head even localise the
# arc in a real lens? real_lens_acc 0.9701 is a classification number and says
# nothing about where the mask landed.
#
# --id-filter-mode none: the COWLS set must not be filtered (the elliptical id list
# covers the 54k search catalog, not these). The default --search-pattern is
# "*_4band.npy"; these files are named "*_4band_stack.npy".

module purge
module load pytorch/2.9
source /projappl/ituomine/yangzeyu/lens/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /users/yangzeyu/code/lens/src

python3 -u jwst_sim_supervised_lens_detector_v3.py \
  --mode infer \
  --weights /scratch/ituomine/cosmos-web-lens/results_yangzeyu/sim_supervised_lens_v3_mahti_r4/best_sim_lens_multitask.pt \
  --search-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses \
  --search-pattern "*_4band_stack.npy" \
  --id-filter-mode none \
  --output /scratch/ituomine/cosmos-web-lens/results_yangzeyu/cowls_geometry_calibration \
  --norm-mode percentile_asinh \
  --input-mode rgb_arc \
  --infer-batch-size 128 \
  --num-workers $SLURM_CPUS_PER_TASK \
  --rank-by geometry \
  --cuda 0 \
  --amp \
  --save-top-k 60

echo "Job finished at: $(date)"
