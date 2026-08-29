#!/bin/bash
#SBATCH --job-name=lens_v3_qt
#SBATCH --account=ituomine
#SBATCH --partition=gputest
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_qt_%j.out
#SBATCH --error=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_qt_%j.err

set -e
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID  node: $SLURM_NODELIST"

module purge
module load pytorch/2.9
source /projappl/ituomine/yangzeyu/lens/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /users/yangzeyu/code/lens/src

# Quick read on item 1 (--norm-mode percentile_asinh). The question is only whether real_sep
# still swings the way it did in r2 (0.93 -> 0.39 -> 0.16 -> 0.92 -> 0.24), so this runs
# --mode train with a reduced sample count to fit several epochs into the gputest limit.
# Absolute values are NOT comparable to r2 (smaller training set); the shape of the
# real_sep curve is what matters. The real lens set (435) is kept whole.

python3 -u jwst_sim_supervised_lens_detector_v3.py \
  --mode train \
  --sim-root /scratch/ituomine/cosmos-web-lens/custom_20251205_221410_date_20251205_221445 \
  --search-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates \
  --elliptical-id-file /scratch/ituomine/cosmos-web-lens/results_yangzeyu/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --hard-negative-list /scratch/ituomine/cosmos-web-lens/results_yangzeyu/hard_negatives_gemini_non_lens.txt \
  --hard-negative-repeat 1 \
  --real-lens-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses \
  --output /scratch/ituomine/cosmos-web-lens/results_yangzeyu/qt_r3_control_asinh \
  --norm-mode percentile_asinh \
  --input-mode rgb_arc \
  --mask-kind intermediate_sources_only \
  --mask-percentile 88 \
  --mask-min-value 0.08 \
  --mask-dilate-iter 0 \
  --include-epochs \
  --max-lens-train 8000 \
  --max-nonlens-train 6000 \
  --epochs 8 \
  --select-metric real_acc \
  --real-acc-weight 0.5 \
  --real-neg-sample 1000 \
  --select-smooth 3 \
  --early-stop-patience 0 \
  --batch-size 64 \
  --num-workers $SLURM_CPUS_PER_TASK \
  --cuda 0 \
  --amp

echo "Job finished at: $(date)"
