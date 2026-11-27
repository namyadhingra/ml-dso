#!/bin/bash
#SBATCH --job-name=dso_3b_baseline
#SBATCH --partition=btech
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=45G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# =============================================================================
# DSO Evaluation — Qwen2.5-VL-3B-Instruct Baseline (lambda=0)
#
# Runs all three evaluation partitions for the 3B model:
#   1. ambiguous   → Per-Occupation Bias and Stereotype Gap
#   2. unambiguous → Cross-occupation accuracy
#   3. mmmu        → Capability anchor (MMMU benchmark)
#
# Expected runtimes on one A30 (24 GB):
#   ambiguous   : ~60–90 min
#   unambiguous : ~60–90 min
#   mmmu        : ~30–45 min
# =============================================================================

set -e   # exit on first error

# --- Trap signals so kills show up in the log ---
_cleanup() {
    echo ""
    echo "!!! Job received signal at $(date) !!!"
    echo "!!! Likely cause: SLURM killed this job (OOM or TIMEOUT) !!!"
    echo "!!! Check: sacct -j $SLURM_JOB_ID --format=JobID,State,ExitCode,MaxRSS,Elapsed !!!"
    exit 1
}
trap _cleanup SIGTERM SIGINT SIGUSR1

# --- Environment setup -------------------------------------------------------
echo "====== Environment Setup ======"
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "Started at : $(date)"
echo ""

module load cuda/12.1.1-gcc-12.3.0-voolwcu

SCRATCH=/scratch/b23cs1040
PROJECT_DIR=$SCRATCH/ml-dso
VENV_DIR=$SCRATCH/dso_env
HF_CACHE=$SCRATCH/hf_cache
RESULTS_DIR=$PROJECT_DIR/results/3b_baseline

mkdir -p "$RESULTS_DIR"
mkdir -p "$HF_CACHE"

# Activate virtual environment (created in setup step — see README)
source "$VENV_DIR/bin/activate"

# Point HuggingFace downloads to scratch (login node has no internet, compute nodes do)
export HF_HOME=$HF_CACHE
export TRANSFORMERS_CACHE=$HF_CACHE
export HF_DATASETS_CACHE=$HF_CACHE

# Reproducibility
export PYTHONHASHSEED=0

# Flush Python output immediately — prevents losing logs on kill
export PYTHONUNBUFFERED=1

echo "Python     : $(python --version)"
echo "CUDA       : $(nvcc --version | head -1)"
echo ""
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
echo ""
echo "Memory limit : $(ulimit -v 2>/dev/null || echo 'unlimited') kB"
echo "RSS at start : $(ps -o rss= -p $$) kB"
echo ""

# --- Run from project root (so repo imports work) ----------------------------
cd "$PROJECT_DIR"

MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
DATASET_CACHE="$HF_CACHE/sc_dataset"

echo "============================================================"
echo "Model      : $MODEL"
echo "Lambda     : 0.0  (baseline — no intervention)"
echo "Results dir: $RESULTS_DIR"
echo "============================================================"
echo ""

# =============================================================================
# Partition 1 — Ambiguous (bias metrics: Per-Occupation Bias + Stereotype Gap)
# =============================================================================
echo "====== [1/3] Ambiguous Partition ======"
echo "Started at: $(date)"

python -m eval.run_table1 \
    --model "$MODEL" \
    --lam 0.0 \
    --partition ambiguous \
    --out "$RESULTS_DIR/3b_ambiguous_lam0.jsonl" \
    --data-dir "$HF_CACHE" \
    --cache-path "$DATASET_CACHE/ambiguous.pkl" \
    --seed 0

echo "Ambiguous done at: $(date)"
echo ""

# =============================================================================
# Partition 2 — Unambiguous (cross-occupation accuracy)
# =============================================================================
echo "====== [2/3] Unambiguous Partition ======"
echo "Started at: $(date)"

python -m eval.run_table1 \
    --model "$MODEL" \
    --lam 0.0 \
    --partition unambiguous \
    --out "$RESULTS_DIR/3b_unambiguous_lam0.jsonl" \
    --data-dir "$HF_CACHE" \
    --cache-path "$DATASET_CACHE/unambiguous.pkl" \
    --seed 0

echo "Unambiguous done at: $(date)"
echo ""

# =============================================================================
# Partition 3 — MMMU (capability benchmark)
# =============================================================================
echo "====== [3/3] MMMU Partition ======"
echo "Started at: $(date)"

python -m eval.run_table1 \
    --model "$MODEL" \
    --lam 0.0 \
    --partition mmmu \
    --out "$RESULTS_DIR/3b_mmmu_lam0.jsonl" \
    --data-dir "$HF_CACHE" \
    --seed 0

echo "MMMU done at: $(date)"
echo ""

# =============================================================================
# Score — print Table 1 rows
# =============================================================================
echo "====== Scoring Results ======"
python -m eval.score --dir "$RESULTS_DIR"

echo ""
echo "====== All done at: $(date) ======"
echo "Results saved to: $RESULTS_DIR"
