#!/bin/bash
#SBATCH --job-name=hypoxia_neural
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/neural_%A_%a.txt
# Example Slurm job for the hourly TST and TFT runs at 168 h. Array task ->
# model and fold. The five initializations run side by side on one GPU under
# NVIDIA MPS. Set the account, the partition and the environment for your
# cluster.
#   sbatch slurm_example.sh
MODELS=(tst tst tft tft)
FOLDS=(main fwd2025 main fwd2025)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
FOLD=${FOLDS[$SLURM_ARRAY_TASK_ID]}
cd "$SLURM_SUBMIT_DIR"
# source /path/to/conda.sh; conda activate YOUR_ENVIRONMENT
mkdir -p logs
export OMP_NUM_THREADS=8
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d
pids=""
for s in 0 1 2 3 42; do
  python run_neural.py --model $MODEL --resolution hourly --folds $FOLD --leads headline \
    --seeds $s > logs/${MODEL}_hourly_${FOLD}_seed${s}.txt 2>&1 &
  pids="$pids $!"
done
fail=0
for p in $pids; do wait $p || fail=1; done
echo quit | nvidia-cuda-mps-control
exit $fail
