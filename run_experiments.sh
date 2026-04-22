#!/usr/bin/env bash
#SBATCH --job-name=dp-cl
#SBATCH --partition=zgroup1
#SBATCH --account=zgroup
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000

# Run all 4 DP-SGD continual learning experiments across three benchmarks:
#   Split-MNIST | Permuted-MNIST | Split-CIFAR-10 (ConvNet backbone)
# Results (plots + JSON) are saved to ./results/
#
# Usage:
#   bash run_experiments.sh            # run all experiments
#   bash run_experiments.sh --exp 1    # run a single experiment (1-4)
#   bash run_experiments.sh --exp 1,3  # run experiments 1 and 3

set -euo pipefail

SCRIPT_DIR="/insomnia001/home/pm3361/dp-cl"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/venv"
source "$VENV_DIR/bin/activate"

EXP_FILTER=""

# Parse args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --exp)
            EXP_FILTER="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [--exp <1|2|3|4|1,3|...>]  # each exp runs on all 3 datasets"
            exit 1
            ;;
    esac
done

echo "============================="
echo " DP-SGD Continual Learning"
echo "============================="
echo "Working dir : $SCRIPT_DIR"
echo "Results dir : $SCRIPT_DIR/results"
echo "Device      : $(python3 -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')"
echo "Python      : $(python3 --version)"
echo "PyTorch     : $(python3 -c 'import torch; print(torch.__version__)')"
echo "Opacus      : $(python3 -c 'import opacus; print(opacus.__version__)')"
echo "=============================="
echo ""

START=$(date +%s)

python3 - <<PYEOF
import sys, time, os
os.chdir("$SCRIPT_DIR")

filter_str = "$EXP_FILTER"
if filter_str:
    enabled = set(int(x.strip()) for x in filter_str.split(","))
else:
    enabled = {1, 2, 3, 4}

import random, numpy as np, torch
random.seed(42); np.random.seed(42); torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

from experiments import exp1, exp2, exp3, exp4

exps = [(1, exp1), (2, exp2), (3, exp3), (4, exp4)]
for num, fn in exps:
    if num not in enabled:
        print(f"[Skipping Experiment {num}]")
        continue
    t0 = time.time()
    fn()
    elapsed = time.time() - t0
    print(f"  [Experiment {num} completed in {elapsed:.1f}s]")

print("\nAll done. Results in ./results/")
PYEOF

END=$(date +%s)
echo ""
echo "Total wall time: $((END - START))s"
echo "Output files:"
ls -lh "$SCRIPT_DIR/results/"
