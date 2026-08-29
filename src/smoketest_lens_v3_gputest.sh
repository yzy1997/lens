#!/bin/bash
#SBATCH --job-name=lens_v3_smoke
#SBATCH --account=ituomine
#SBATCH --partition=gputest
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_smoke_%j.out
#SBATCH --error=/scratch/ituomine/cosmos-web-lens/results_yangzeyu/logs/lens_v3_smoke_%j.err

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

python3 -u jwst_sim_supervised_lens_detector_v3.py \
  --mode all \
  --output /scratch/ituomine/cosmos-web-lens/results_yangzeyu/smoke_test_gpu_r2 \
  --max-lens-train 300 \
  --max-nonlens-train 300 \
  --epochs 5 \
  --select-metric real_acc \
  --real-acc-weight 0.5 \
  --real-neg-sample 200 \
  --select-smooth 3 \
  --early-stop-patience 2 \
  --early-stop-min-epoch 3 \
  --batch-size 32 \
  --infer-batch-size 64 \
  --max-infer 500 \
  --save-top-k 20 \
  --num-workers $SLURM_CPUS_PER_TASK \
  --hard-negative-repeat 1 \
  --cuda 0 \
  --amp

echo "Job finished at: $(date)"
sacct -j $SLURM_JOB_ID --format=JobID,JobName,Elapsed,MaxRSS,ReqMem,ReqTRES,State
