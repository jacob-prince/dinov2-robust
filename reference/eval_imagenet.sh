#!/usr/bin/env bash
#SBATCH --job-name=imnet_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=0-10:00:00
# Slurm launcher for the ImageNet evaluation, with the cluster paths replaced by placeholders. Add the partition and
# account of your cluster on the sbatch command line.
# Each backbone and measure writes its own file and is skipped when that file exists, so the job can be requeued.
set -euo pipefail
REPO=/path/to/dinov2-robust
OUT=/path/to/eval-results
RUNS=/path/to/runs                          # fine-tuned state dicts, dinov2_vitb14_reg_at<radius>_s<updates>.pt
INPUTS=/path/to/inputs                      # dinov2 checkout, pretrained backbone and the two official linear heads
IMAGENET=/path/to/imagenet                  # train/ and val/ with class subdirectories
PYTHON=python

run() {  # run <name> <clean|attack> [weights]
  [ -f "$OUT/$1_$2.npz" ] && { echo "skip $1 $2"; return; }
  "$PYTHON" -u "$REPO/eval/imagenet_eval.py" \
    --imagenet-val "$IMAGENET/val" --imagenet-train "$IMAGENET/train" \
    --dinov2-repo "$INPUTS/dinov2" \
    --base-weights "$INPUTS/dinov2_vitb14_reg4_pretrain.pth" \
    --linear-head "$INPUTS/dinov2_vitb14_reg4_linear_head.pth" \
    --linear4-head "$INPUTS/dinov2_vitb14_reg4_linear4_head.pth" \
    --output-dir "$OUT" --name "$1" --measures "$2" ${3:+--weights "$3"}
}

run original clean
run at8_s5000 clean "$RUNS/dinov2_vitb14_reg_at8_s5000.pt"
run original attack
run at8_s5000 attack "$RUNS/dinov2_vitb14_reg_at8_s5000.pt"
for s in 100 200 500 1000 2000 10000 20000 40000; do
  run at8_s$s clean "$RUNS/dinov2_vitb14_reg_at8_s$s.pt"
done
for e in 1 2 4; do
  run at${e}_s5000 clean "$RUNS/dinov2_vitb14_reg_at${e}_s5000.pt"
done
echo done
