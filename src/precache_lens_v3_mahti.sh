#!/bin/bash
#SBATCH --job-name=lens_v3_precache
#SBATCH --account=ituomine
#SBATCH --partition=small
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_precache_%j.out
#SBATCH --error=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_precache_%j.err

set -e

echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $SLURM_NODELIST"

module purge
module load pytorch/2.9
source /projappl/ituomine/yangzeyu/lens/bin/activate

echo "Python: $(python3 --version)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd /users/yangzeyu/code/lens/src

python3 -u jwst_sim_supervised_lens_detector_v3.py \
  --mode precache \
  --sim-root /scratch/ituomine/cosmos-web-lens/custom_20251205_221410_date_20251205_221445 \
  --search-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates \
  --elliptical-id-file /scratch/ituomine/cosmos-web-lens/results_yangzeyu/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --hard-negative-list /scratch/ituomine/cosmos-web-lens/results_yangzeyu/hard_negatives_gemini_non_lens.txt \
  --real-lens-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses \
  --output /scratch/ituomine/cosmos-web-lens/results_yangzeyu/sim_supervised_lens_v3_mahti_r3 \
  --norm-mode bg_sigma \
  --input-mode rgb_arc \
  --mask-kind intermediate_sources_only \
  --mask-percentile 88 \
  --mask-min-value 0.08 \
  --mask-dilate-iter 0 \
  --include-epochs \
  --batch-size 64 \
  --infer-batch-size 128 \
  --num-workers $SLURM_CPUS_PER_TASK

echo "Job finished at: $(date)"
