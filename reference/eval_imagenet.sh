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
RUNS=/path/to/runs                          # linf/ and l2/ folders of fine-tuned state dicts, as on Hugging Face
INPUTS=/path/to/inputs                      # dinov2 checkout, pretrained backbone and the two official linear heads
IMAGENET=/path/to/imagenet                  # train/ and val/ with class subdirectories
PYTHON=python

run() {  # run <name> <clean|attack|attackl2> [weights]
  [ -f "$OUT/$1_$2.npz" ] && { echo "skip $1 $2"; return; }
  measures=$2; norm=linf
  [ "$2" = attackl2 ] && { measures=attack; norm=l2; }
  "$PYTHON" -u "$REPO/eval/imagenet_eval.py" \
    --imagenet-val "$IMAGENET/val" --imagenet-train "$IMAGENET/train" \
    --dinov2-repo "$INPUTS/dinov2" \
    --base-weights "$INPUTS/dinov2_vitb14_reg4_pretrain.pth" \
    --linear-head "$INPUTS/dinov2_vitb14_reg4_linear_head.pth" \
    --linear4-head "$INPUTS/dinov2_vitb14_reg4_linear4_head.pth" \
    --output-dir "$OUT" --name "$1" --measures "$measures" --attack-norm "$norm" ${3:+--weights "$3"}
}
weights() { echo "$RUNS/${1%%_*}/dinov2_vitb14_reg_$1.pt"; }   # <norm>/dinov2_vitb14_reg_<name>.pt, as on Hugging Face

# The L-infinity all-token fine-tunes: clean measures for every checkpoint of the 8/255 run and for the other radii.
run original clean
for s in 5000 100 200 500 1000 2000 10000 20000 40000; do
  run linf_e8_tokens_s$s clean "$(weights linf_e8_tokens_s$s)"
done
for e in 1 2 4; do
  run linf_e${e}_tokens_s5000 clean "$(weights linf_e${e}_tokens_s5000)"
done

# The L2 fine-tunes: clean measures.
L2="l2_e0p25_cls_s20000 l2_e0p5_cls_s20000 l2_e1_cls_s20000 l2_e1p5_cls_s20000 l2_e3_cls_s20000 l2_e6_cls_s20000
    l2_e9_cls_s20000 l2_e1p5_cls_s50000 l2_e1p5_clsce_s50000 l2_e1p5_ce_s50000"
for name in $L2; do
  run $name clean "$(weights $name)"
done

# Both attacks: the original, six L-infinity fine-tunes, and the L2 fine-tunes.
run original attack
run original attackl2
for name in linf_e8_tokens_s5000 linf_e1_tokens_s5000 linf_e2_tokens_s5000 linf_e4_tokens_s5000 linf_e8_tokens_s40000 $L2; do
  run $name attack "$(weights $name)"
  run $name attackl2 "$(weights $name)"
done
echo done
