#!/bin/bash
#SBATCH --job-name=lens_r5
#SBATCH --account=ituomine
#SBATCH --partition=gpusmall
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_r5_%j.out
#SBATCH --error=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_r5_%j.err

set -e

# r5: retrain on the paired injection set instead of the fully synthetic catalog.
#
# What changed from r4 and why
# ----------------------------
# 1. --sim-root is the injection set. Base images are the real 43k search cutouts, so
#    training domain == search domain. r4 trained on raw-flux arrays and searched
#    [0,1]-clipped ones; 32.4% of every search image is exactly zero after
#    normalization against 0.8% for the simulated set, and real_sep = 0.9621 was
#    separating that, not lenses.
#
# 2. --paired-sim-split. cosmos_lens_N and cosmos_nonlens_N are the same cutout with
#    and without an arc; without this they land on opposite sides of the train/val
#    split and the val negative's pixels have already been seen.
#
# 3. --norm-mode sky_floor_asinh subtracts the outer-annulus sky and clips at zero for
#    every input, so COWLS can serve as an honest real-lens metric. Measured fraction
#    of exactly-zero pixels, SIM / COWLS / 43k: 0.008 / 0.005 / 0.326 before,
#    0.384 / 0.461 / 0.482 after. Without this, real_lens_acc is a domain detector
#    again and checkpoint selection is meaningless.
#
# 4. --mask-kind intermediate_lens_only uses the true injected arc mask. r4 derived its
#    segmentation target by thresholding the image, which is why the seg head outlines
#    bright neighbours rather than arcs on real data.
#
# 5. No --hard-negative-list. Those ids are 43k cutouts, which the paired design
#    already includes as negatives; re-adding them would just reweight duplicates.
#
# 6. --rank-by prob. Every geometry term measured against the 435 confirmed COWLS
#    lenses is uninformative or inverted: geometry_score AUC 0.433, geometry_penalty
#    0.364, best_elongation 0.448, tangent 0.519, n_components 0.509, against 0.857 for
#    lens_prob alone. Re-enable only once the seg head demonstrably finds arcs.

module purge
module load pytorch/2.9
source /projappl/ituomine/yangzeyu/lens/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /users/yangzeyu/code/lens/src

python3 -u jwst_sim_supervised_lens_detector_v3.py \
  --mode all \
  --sim-root /scratch/ituomine/cosmos-web-lens/results_yangzeyu/injection_set_v1 \
  --paired-sim-split \
  --search-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates \
  --elliptical-id-file /scratch/ituomine/cosmos-web-lens/results_yangzeyu/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --real-lens-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses \
  --output /scratch/ituomine/cosmos-web-lens/results_yangzeyu/sim_supervised_lens_v3_mahti_r5 \
  --norm-mode sky_floor_asinh \
  --input-mode rgb_arc \
  --mask-kind intermediate_lens_only \
  --mask-percentile 60 \
  --mask-min-value 0.10 \
  --mask-dilate-iter 0 \
  --epochs 25 \
  --select-metric real_acc \
  --real-acc-weight 0.5 \
  --early-stop-patience 8 \
  --early-stop-min-epoch 5 \
  --batch-size 64 \
  --infer-batch-size 128 \
  --num-workers $SLURM_CPUS_PER_TASK \
  --rank-by prob \
  --cuda 0 \
  --amp \
  --save-top-k 500

echo "Job finished at: $(date)"
sacct -j $SLURM_JOB_ID --format=JobID,JobName,Elapsed,MaxRSS,ReqMem,ReqTRES,State
