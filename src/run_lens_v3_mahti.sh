#!/bin/bash
#SBATCH --job-name=lens_v3
#SBATCH --account=ituomine
#SBATCH --partition=gpusmall
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_%j.out
#SBATCH --error=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_%j.err

set -e

echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $SLURM_NODELIST"

module purge
module load pytorch/2.9
source /projappl/ituomine/yangzeyu/lens/bin/activate

echo "Python: $(python3 --version)"
python3 -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd /users/yangzeyu/code/lens/src

# Run r4. Carries only item 4; item 1 was tested and rejected.
#
# Item 1 (--norm-mode bg_sigma) is REVERTED. A matched gputest A/B (jobs 7289809 vs
# 7290026, identical except for --norm-mode) showed it is actively harmful:
#   percentile_asinh: real_sep 0.64 0.73 0.60 0.67 0.93 0.90 0.78 0.92
#   bg_sigma:         real_sep 0.36 0.01 0.14 -0.00 0.00 -0.00 -0.00 -0.00
# Dividing by the annulus noise sigma matched the background statistics but pushed the
# two domains further apart in signal-to-noise: near-noiseless sims have a tiny sigma so
# their faint arcs get amplified, while real cutouts have a large sigma so theirs get
# compressed. The model then only accepts very high-SNR arcs and rejects every real lens
# (real_acc 0.0023, neg_fpr 0.0040 by epoch 4). The bg_sigma code path is kept behind the
# flag but is no longer the default.
#
# Item 4 (kept): checkpoint selection uses each epoch's own score, the trailing mean only
# drives early stopping, and --early-stop-min-epoch is 5. Replaying r2's log under this
# rule picks epoch 10 (real_sep 0.919) instead of epoch 4 (real_sep 0.388).
#
# Items 2 and 3 are still pending and are being tested one at a time.

# --rank-by geometry is disabled below: measured against the 435 confirmed COWLS lenses,
# every geometry term is uninformative or inverted. AUC separating COWLS from the r4
# p>0.9 candidates: geometry_score 0.433, geometry_penalty 0.364, best_elongation 0.448,
# tangent 0.519, n_components 0.509 (0.5 = coin flip; below 0.5 means the term ranks real
# lenses *lower*). lens_prob alone gives 0.857. Confirmed lenses have median
# best_elongation 1.41 vs 3.07 for random cutouts, i.e. the segmentation head does not
# draw arcs on real data and the geometry metrics are reading mask noise.
# Re-enable only after the seg head is trained on real-domain images.

python3 -u jwst_sim_supervised_lens_detector_v3.py \
  --mode all \
  --sim-root /scratch/ituomine/cosmos-web-lens/custom_20251205_221410_date_20251205_221445 \
  --search-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates \
  --elliptical-id-file /scratch/ituomine/cosmos-web-lens/results_yangzeyu/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --hard-negative-list /scratch/ituomine/cosmos-web-lens/results_yangzeyu/hard_negatives_gemini_non_lens.txt \
  --hard-negative-repeat 3 \
  --real-lens-dir /scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses \
  --output /scratch/ituomine/cosmos-web-lens/results_yangzeyu/sim_supervised_lens_v3_mahti_r4 \
  --norm-mode percentile_asinh \
  --input-mode rgb_arc \
  --mask-kind intermediate_sources_only \
  --mask-percentile 88 \
  --mask-min-value 0.08 \
  --mask-dilate-iter 0 \
  --include-epochs \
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
