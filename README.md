# Adversarial fine-tuning of DINOv2

This repository contains the trainer for `dinov2_vitb14_reg_at8_s5000`, the backbone used in our closed-loop stimulus-synthesis experiments in macaque visual cortex.

We initialized DINOv2 ViT-B/14 with four register tokens from Meta's pretrained weights, then fine-tuned for 5,000 updates using unlabeled ImageNet images and an L∞ radius of 8/255.

**Contents**

- [Pretrained weights](#pretrained-weights)
- [Training objective](#training-objective)
- [Feature accentuation before and after fine-tuning](#feature-accentuation-before-and-after-fine-tuning)
- [ImageNet recognition](#imagenet-recognition)
- [Rerun the 5,000-step fine-tune](#rerun-the-5000-step-fine-tune)
- [Closed-loop results](#closed-loop-results)
- [A second set of fine-tunes: L2 perturbations, class-token and label objectives](#a-second-set-of-fine-tunes-l2-perturbations-class-token-and-label-objectives)
- [Notes on the trainer and figures](#notes-on-the-trainer-and-figures)

## Pretrained weights

The fine-tuned backbones are available at [huggingface.co/jacob-prince/dinov2-robust](https://huggingface.co/jacob-prince/dinov2-robust).

| File | Contents |
| --- | --- |
| `dinov2_vitb14_reg_at<radius>_s<updates>.pt` | PyTorch `state_dict` for `dinov2_vitb14_reg`. The radius is the L-infinity training bound in units of 1/255. |
| `log_at<radius>.pt` | Tensor of training losses with three columns: update, attacked distance before the update, and clean distance after it. |
| `log_at8_from5000.pt` | The same columns for the continuation of the 8/255 run. |
| `SHA256SUMS.txt` | Checksum of every file. |

| Training radius | Saved after these updates |
| --- | --- |
| 8/255 | 100, 200, 500, 1,000, 2,000, 5,000, 10,000, 20,000, 40,000 |
| 4/255 | 100, 200, 500, 1,000, 2,000, 5,000 |
| 2/255 | 100, 200, 500, 1,000, 2,000, 5,000 |
| 1/255 | 100, 200, 500, 1,000, 2,000, 5,000 |

The example needs `torch` and `huggingface_hub`.

```python
import torch
from huggingface_hub import hf_hub_download

model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
path = hf_hub_download("jacob-prince/dinov2-robust", "dinov2_vitb14_reg_at8_s5000.pt")
model.load_state_dict(torch.load(path, map_location="cpu"))
model.eval()
```

The example loads the architecture from the upstream default branch through Torch Hub. For a pinned upstream revision, use `load_backbone` with the checkout described under [Setup](#setup).

## Training objective

The original DINOv2 is a frozen teacher, and the fine-tuned copy is the student.

1. For each clean crop, the teacher supplies the final LayerNorm outputs for the class token, four register tokens, and 256 patch tokens.
2. Seven steps of random-start projected gradient ascent find a perturbation that increases the mean squared error between the student's perturbed-image tokens and the teacher's clean-image tokens.
3. AdamW updates the student to reduce that same error.

This adapts the FARE objective from CLIP embeddings to the entire DINOv2 token sequence. [Schlarmann et al., ICML 2024](https://github.com/chs20/RobustVLM)

![Fine-tuning objective, training losses, adversarial sensitivity, and input gradients](figures/token-objective-and-gradients.png)

- **Loss curves:** training minibatch measurements from the original 8/255 run. [Original training log](results/at8-training-log.csv)
- **Adversarial sensitivity:** at Monkey B channel 250, an 8/255 test attack moved the fitted encoder's prediction across 1.88 times the measured response range for the original backbone and 0.14 times the range after fine-tuning. Held-out natural-image encoding correlations were 0.92 and 0.93 for that analysis.
- **Spectral and gradient panels:** these also measure fitted neural encoders.

## Feature accentuation before and after fine-tuning

Each sweep starts from one seed image and changes it to move a fitted neural encoder's predicted response to a target level. With the original DINOv2, the changes are fine texture. With the fine-tuned backbone, the changes are larger and object-level, and faces appear at high targets.

![Accentuated image sweeps from five seed images with the original and the fine-tuned DINOv2](figures/accentuation-gallery.png)

- **Backbones:** the original DINOv2 and the longest fine-tune, `dinov2_vitb14_reg_at8_s40000` (8/255, 40,000 updates).
- **Encoders:** ridge readouts of frozen features, fitted to Monkey B channel 250. Held-out natural-image encoding correlations were 0.92 for the original and 0.93 for the fine-tune.
- **Sweeps:** 11 target levels per seed, from −1.0 to 4.8 z. The figure shows six evenly spaced levels.
- **Frames:** the response that the generating encoder predicts for the framed image. The original reached every target within 0.06 z. The fine-tune reached the highest target for the first seed and stopped 0.7 to 1.7 z short of it for the other four.
- **Scope:** these sweeps are in-silico. The closed-loop experiments below used the 5,000-update checkpoint.

## ImageNet recognition

Top-1 accuracy for the original backbone and `dinov2_vitb14_reg_at8_s5000`. Clean measures use the 50,000 ImageNet-1k validation images. The attack is a 10-step PGD attack on the classification loss, applied to 5,000 validation images.

| Measure | Original DINOv2 | Fine-tuned, 8/255, 5,000 updates |
| --- | --- | --- |
| Meta linear head, four layers | 84.6% | 65.4% |
| Meta linear head, one layer | 84.4% | 68.2% |
| k-nearest-neighbor | 79.7% | 68.1% |
| New linear probe | 80.6% | 69.0% |
| Under attack, 1/255 | 2.7% | 60.0% |
| Under attack, 4/255 | 0.0% | 37.0% |
| Under attack, 8/255 | 0.0% | 14.1% |

- **Meta's linear heads** were trained on the original features. The original's 84.6% matches Meta's published value.
- **Two measures do not reuse those heads**, and both fell by about 11.6 points: k-nearest-neighbor classification of the class token (k = 20, 200 training images per class), and a new linear probe trained on each backbone's frozen features.
- **Early in training the cost was larger.** After 200 updates, the official four-layer head scored 0.5% and k-nearest-neighbor 23.3%.
- **Accuracy recovered with longer training.** The official four-layer head reached 70.9% after 40,000 updates.
- **Smaller training radii cost less:** 83.9% at 1/255 and 79.0% at 4/255 after 5,000 updates.

[Accuracies with 95% intervals and paired differences](results/imagenet-accuracy.csv)

![Clean accuracy by measure, accuracy under attack, and clean accuracy across fine-tuning updates and training radii](figures/imagenet-accuracy.png)

**Coverage.** The results file covers the original backbone, the nine checkpoints of the 8/255 run, and the 5,000-update checkpoints of the 1/255, 2/255, and 4/255 runs. The earlier checkpoints of the three smaller radii were not evaluated.

**Rerun check.** A rerun of all 15 evaluations on H100 GPUs, from the Hugging Face files and the setup below, matched the results file within 0.04 points for the official heads, k-nearest-neighbor, and attack measures. The linear probe matched within 0.10 points; it is trained anew in each run.

### Rerun the evaluation

1. Create the environment and the `inputs` directory as described under [Setup](#setup).
2. Download the fine-tuned weights and the two official linear heads.
3. Run `eval/imagenet_eval.py` once for each backbone, plus a second run with `--measures attack` for the attack. Omit `--weights` to evaluate the original.
4. Run `eval/summarize.py` for the table and figure.

Point `--imagenet-val` at a validation directory with class subfolders, such as `val/n01440764/`. One A100 ran the full list in [`reference/eval_imagenet.sh`](reference/eval_imagenet.sh), 15 evaluations, in 76 minutes.

```bash
hf download jacob-prince/dinov2-robust dinov2_vitb14_reg_at8_s5000.pt --local-dir runs/at8

for layers in "" 4; do
  curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_linear${layers}_head.pth \
    -o inputs/dinov2_vitb14_reg4_linear${layers}_head.pth
done

python -u eval/imagenet_eval.py \
  --imagenet-val /path/to/imagenet/val --imagenet-train /path/to/imagenet/train \
  --dinov2-repo inputs/dinov2 --base-weights inputs/dinov2_vitb14_reg4_pretrain.pth \
  --linear-head inputs/dinov2_vitb14_reg4_linear_head.pth \
  --linear4-head inputs/dinov2_vitb14_reg4_linear4_head.pth \
  --weights runs/at8/dinov2_vitb14_reg_at8_s5000.pt \
  --name at8_s5000 --output-dir runs/eval

python eval/summarize.py --results-dir runs/eval \
  --output-csv results/imagenet-accuracy.csv --output-figure figures/imagenet-accuracy.png
```

## Rerun the 5,000-step fine-tune

### Setup

Requirements:

- Python 3.12
- PyTorch with CUDA and bfloat16 support
- An ImageNet-1k training directory in torchvision `ImageFolder` format

The original job requested one H100. The commands below use a CUDA 12.6 PyTorch build. Select the build that matches your GPU environment. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install huggingface_hub matplotlib

mkdir -p inputs
git clone https://github.com/facebookresearch/dinov2.git inputs/dinov2
git -C inputs/dinov2 checkout --detach 7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth \
  -o inputs/dinov2_vitb14_reg4_pretrain.pth
```

- **Backbone file:** use the ViT-B/14 **with registers** file. The cached official weights used to verify the trainer have SHA-256 `73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71`. [Official DINOv2 code and weights](https://github.com/facebookresearch/dinov2)
- **Upstream revision:** the historical trainer loaded the upstream default branch through Torch Hub. Its exact upstream revision and CUDA library versions were unrecorded in the local run log. The setup above pins a reproduction revision.
- **Offline training:** all data and weights are loaded from disk during training.

### Train

Point `--imagenet-train` at the directory containing the class folders, such as `train/n01440764/`. Folder labels are used to enumerate the images and are ignored by the loss.

```bash
python -u train.py \
  --imagenet-train /path/to/imagenet/train \
  --dinov2-repo inputs/dinov2 \
  --base-weights inputs/dinov2_vitb14_reg4_pretrain.pth \
  --output-dir runs/at8 --epsilon 8 --steps 5000 \
  --batch-size 128 --workers 16
```

| Setting | Original run |
| --- | --- |
| Input | 224 × 224 random resized crop, scale 0.35–1.0, random horizontal flip |
| Perturbation | Uniform random start in ±8/255, seven signed-gradient steps of 2.5 × (8/255) / 7, clipped pixel values in [0, 1] |
| Loss | Mean squared error over the batch, all 261 tokens, and all 768 feature dimensions |
| Optimizer | AdamW, learning rate 1e-5, weight decay 1e-4, 50-step linear warm-up followed by constant rate |
| Training | 5,000 updates, batch size 128, bfloat16 autocast with float32 token loss, PyTorch seed 0 |
| Checkpoints | 100, 200, 500, 1,000, 2,000, and 5,000 updates |

Outputs:

- `runs/at8/dinov2_vitb14_reg_at8_s5000.pt`: the final weights, a model state dict.
- `log_at8.csv`: attacked loss before the update and clean loss after the update at each logging step. The historical CSV ends near 0.585 attacked and 0.406 clean for step 5,000. The values depend on the sampled minibatch and runtime.

### Smoke test

Use the same command with a fresh `--output-dir runs/smoke --steps 1 --batch-size 1 --workers 0`. A directory with one class subfolder and a few JPEGs is sufficient for this test. Add `--device cpu` to exercise the training path in float32 without a GPU.

### Other radii and the 40,000-update continuation

- **Radius series:** repeat with `--epsilon 1`, `2`, or `4` and a separate output directory for each.
- **Continuation of the 8/255 run:** use the original `runs/at8` directory and change `--steps 5000` to `--resume 5000 --steps 40000`. The continuation loads the student weights, keeps the original teacher, and starts a fresh optimizer and warm-up. It was used for the checkpoint series.

The experiments used the 5,000-step checkpoint.

### Load a backbone

To load a trained or downloaded backbone for analysis, run from the cloned repository:

```python
from pathlib import Path
from train import load_backbone

model = load_backbone(
    Path("inputs/dinov2"),
    Path("runs/at8/dinov2_vitb14_reg_at8_s5000.pt"),
    "cuda",
)
```

## Closed-loop results

Both backbones were fitted to macaque neural responses with ridge readouts of frozen features. These are the snapshots from the first three control sessions.

The first figure shows Monkey R channel 64: example stimulus sweeps, natural-image prediction, and recorded control.

![Monkey R channel 64 stimulus sweeps, held-out natural-image prediction, and measured control](figures/monkey-r-closed-loop.png)

The second figure summarizes the three recording sites. Across those sites, the mean natural-image encoding correlation was 0.71 for the original model and 0.72 after fine-tuning.

| Site | Control slope, original | Control slope, fine-tuned |
| --- | --- | --- |
| Monkey B | 0.04 | 0.14 |
| Monkey P | 0.26 | 0.47 |
| Monkey R | 0.50 | 0.90 |

![Natural-image prediction and measured control across the three experimental sites](figures/closed-loop-summary.png)

The checkpoint-series figure shows the effect of radius and training duration on three things:

- encoder gradient properties,
- held-out encoding accuracy,
- the predicted response of a separate robust ResNet50 encoder to the generated sweeps. This last measurement is an in-silico diagnostic.

![Encoder measurements across perturbation radii and fine-tuning checkpoints](figures/checkpoint-series.png)

## A second set of fine-tunes: L2 perturbations, class-token and label objectives

*Contributed by Binxu Wang.*

These ten checkpoints come from a separate exploration of adversarial fine-tuning on the same backbone, `dinov2_vitb14_reg` initialized from Meta's weights with a frozen copy as teacher. They were trained with a different script, [`adv_finetune_dinov2_imagenet.py`](https://github.com/Animadversio/AdvTrainModel_ImageScore_Study/blob/master/scripts/adv_finetune_dinov2_imagenet.py), and are provided for side-by-side use.

**This is not a controlled comparison.** The two sets differ in several settings at once, so a difference between a checkpoint here and one above cannot be attributed to the norm or to the objective.

| Setting | Fine-tunes above | This set |
| --- | --- | --- |
| Perturbation bound | L∞, 1/255 to 8/255 | L2, 0.25 to 9 in pixel units for inputs in [0, 1] |
| Attack during training | 7 steps | 5 steps, step 2.5 × radius / 5 |
| What is matched to the teacher | all 261 final tokens | the final class token only (`cls`) |
| Labels | none | none for `cls`; ImageNet labels for `clsce` and `ce` |
| Updates | 5,000 (8/255 continued to 40,000) | 20,000 or 50,000 |
| Optimizer | AdamW, 1e-5 constant after a 50-step warm-up | AdamW, peak 2e-5, 2,000-step warm-up, cosine decay to 1e-7, layer-wise rate decay 0.75 |
| Batch size, precision | 128, bfloat16 | 64, float32 |
| Random resized crop scale | 0.35–1.0 | 0.08–1.0 |

### Objectives

- **`cls`** (class-token distillation, no labels): mean squared error between the student's final class token for the perturbed image and the teacher's for the clean image. The attack maximizes the same error. This is the closest analog of the objective above, restricted to one token.
- **`clsce`** (labels + distillation): cross-entropy of Meta's frozen four-layer linear head on the perturbed image, plus the `cls` term with weight 1. The attack maximizes the sum.
- **`ce`** (labels only): the cross-entropy term alone, which is standard adversarial training of the backbone under a frozen head.

### Files

The files are in the `l2/` folder of [huggingface.co/jacob-prince/dinov2-robust](https://huggingface.co/jacob-prince/dinov2-robust), named `dinov2_vitb14_reg_l2e<radius>_<objective>_s<updates>.pt` with `p` as the decimal point. Each is a `state_dict` for `dinov2_vitb14_reg` and loads with the example under [Pretrained weights](#pretrained-weights), using the file name `l2/dinov2_vitb14_reg_l2e3_cls_s20000.pt`.

| Objective | Updates | L2 radius |
| --- | --- | --- |
| `cls` | 20,000 | 0.25, 0.5, 1, 1.5, 3, 6, 9 |
| `cls` | 50,000 | 1.5 |
| `clsce` | 50,000 | 1.5 |
| `ce` | 50,000 | 1.5 |

The seven 20,000-update files share one schedule and differ only in radius. The 50,000-update files share another schedule and differ only in objective.

### ImageNet recognition, same evaluation as above

Top-1 accuracy from `eval/imagenet_eval.py`. Clean measures use the 50,000 validation images. Attacks are 10-step PGD on the classification loss through Meta's four-layer head, on the same 5,000 validation images, with an L∞ bound (`--attack-norm linf`, the default) or an L2 bound (`--attack-norm l2`).

Columns: clean top-1 for Meta's four-layer head, Meta's one-layer head, kNN and a new linear probe; then top-1 under attack at each radius.

| Backbone | Linear head, four layers | Linear head, one layer | kNN | New linear probe | L∞ 1/255 | L∞ 4/255 | L∞ 8/255 | L2 1.5 | L2 3 | L2 6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original DINOv2 | 84.5 | 84.4 | 79.7 | 80.6 | 2.8 | 0.0 | 0.0 | 0.3 | 0.0 | 0.0 |
| **L∞, all tokens (fine-tunes above, rerun)** | | | | | | | | | | |
| L∞ 1/255, all tokens, 5k | 83.9 | 83.8 | 79.4 | 80.0 | 58.2 | 1.9 | 0.0 | 30.1 | 3.4 | 0.0 |
| L∞ 2/255, all tokens, 5k | 82.7 | 82.8 | 78.7 | 78.8 | 69.2 | 14.0 | 0.4 | 49.6 | 16.4 | 0.9 |
| L∞ 4/255, all tokens, 5k | 79.0 | 79.7 | 76.4 | 76.1 | 70.4 | 33.2 | 6.5 | 58.7 | 32.3 | 6.3 |
| L∞ 8/255, all tokens, 5k | 65.4 | 68.2 | 68.1 | 69.0 | 60.0 | 37.0 | 14.1 | 51.6 | 35.1 | 12.3 |
| L∞ 8/255, all tokens, 40k | 70.8 | 72.7 | 71.3 | 71.0 | 66.3 | 46.1 | 21.1 | 58.1 | 42.5 | 17.1 |
| **L2, class token, 20,000 updates** | | | | | | | | | | |
| `l2e0p25_cls_s20000` | 84.4 | 84.1 | 79.7 | 80.4 | 38.0 | 0.0 | 0.0 | 13.7 | 0.4 | 0.0 |
| `l2e0p5_cls_s20000` | 83.9 | 83.7 | 79.5 | 80.0 | 56.4 | 1.5 | 0.0 | 34.7 | 4.6 | 0.0 |
| `l2e1_cls_s20000` | 83.0 | 83.0 | 78.9 | 78.9 | 67.2 | 9.6 | 0.1 | 53.0 | 19.3 | 1.1 |
| `l2e1p5_cls_s20000` | 81.7 | 81.7 | 78.0 | 77.7 | 69.5 | 18.4 | 1.0 | 59.3 | 30.1 | 4.0 |
| `l2e3_cls_s20000` | 77.2 | 77.5 | 74.7 | 74.3 | 68.4 | 32.2 | 6.0 | 62.6 | 42.8 | 13.8 |
| `l2e6_cls_s20000` | 63.0 | 65.2 | 65.1 | 66.2 | 56.8 | 33.9 | 11.6 | 52.9 | 41.3 | 20.3 |
| `l2e9_cls_s20000` | 43.7 | 47.6 | 52.3 | 58.0 | 39.9 | 25.9 | 11.4 | 37.4 | 30.2 | 17.9 |
| **L2 1.5, 50,000 updates, by objective** | | | | | | | | | | |
| `l2e1p5_cls_s50000` | 82.1 | 82.0 | 78.2 | 78.1 | 70.7 | 20.0 | 1.2 | 60.7 | 31.8 | 4.3 |
| `l2e1p5_clsce_s50000` | 81.6 | 81.2 | 77.2 | 77.1 | 73.2 | 33.5 | 3.9 | 66.7 | 43.7 | 10.1 |
| `l2e1p5_ce_s50000` | 81.0 | 80.6 | 76.4 | 76.5 | 73.1 | 35.3 | 4.7 | 66.8 | 45.6 | 12.0 |

[Accuracies with 95% intervals and paired differences](results/imagenet-accuracy-l2-variants.csv)

![Clean accuracy against accuracy under attack for both sets of fine-tunes](figures/imagenet-accuracy-variants.png)

**Figure. Clean accuracy against accuracy under attack, one point per backbone.** (a, b) Clean top-1 of Meta's four-layer linear head on the horizontal axis; (c, d) clean kNN top-1. (a, c) Top-1 under the L∞ 4/255 attack; (b, d) top-1 under the L2 3 attack. Light red circles: the L∞ all-token fine-tunes after 5,000 updates, labeled with the training radius in 1/255. Blue squares: the L2 class-token fine-tunes after 20,000 updates, labeled with the L2 training radius. Orange diamonds: the three 50,000-update fine-tunes at L2 radius 1.5, by objective. Red: the original DINOv2. Bars are 95% Wilson intervals over the 5,000 attacked images.

**Coverage.** The results file holds the ten L2 fine-tunes and, for the figure, a rerun of the original backbone and five of the fine-tunes above. For those six, the 56 values that are also in [`results/imagenet-accuracy.csv`](results/imagenet-accuracy.csv) agree with it within 0.04 points, and the linear probe within 0.07. The L∞ attacks on the 1/255, 2/255, 4/255 and 40,000-update checkpoints and all L2 attacks are new. Clean measures and the attacks on the L2 fine-tunes ran on L4 GPUs; the attacks on the other six ran on an RTX PRO 6000.

**Observations.** These describe the checkpoints. The settings table above lists what differs between the two sets.

- **Each set holds up better under the norm it was trained with.** At similar clean accuracy, `at4_s5000` and `l2e3_cls_s20000` score 33.2% and 32.2% under the L∞ 4/255 attack, and 32.3% and 42.8% under the L2 3 attack. `at8_s5000` and `l2e6_cls_s20000` score 37.0% and 33.9% under L∞ 4/255, and 35.1% and 41.3% under L2 3.
- **Small radii give nearly the same backbone in both sets.** `at1_s5000` and `l2e0p5_cls_s20000` agree within 0.2 points on the four-layer head, kNN and the new probe, and within 2 points under the L∞ attacks.
- **Labels raise accuracy under attack through the linear head.** Among the three 50,000-update fine-tunes at radius 1.5, accuracy under L∞ 4/255 is 20.0% for `cls`, 33.5% for `clsce` and 35.3% for `ce`, with clean accuracy of 82.1%, 81.6% and 81.0%. kNN accuracy falls from 78.2% to 77.2% and 76.4%. The `clsce` and `ce` runs were trained with the attack passing through the same head that this evaluation attacks.
- **The official head understates heavily fine-tuned backbones.** For `l2e9_cls_s20000` the four-layer head scores 43.7% and a newly trained probe 58.0%.
- **Longer training at 8/255 has no counterpart here.** `at8_s40000` scores 70.8% clean, 46.1% under L∞ 4/255 and 42.5% under L2 3. The L2 fine-tunes at radius 3 and above stopped at 20,000 updates.

### Gradient of the fitted neural encoders

The same measures as panels a to c of the checkpoint-series figure under [Closed-loop results](#closed-loop-results), computed with the same script and data for the ten L2 fine-tunes: ridge readouts fitted to 47 sites of one monkey in the 150 to 200 ms window, the layer chosen per site by cross-validation, and the gradient of the predicted response with respect to the image. The spectral slope is minus the slope of log power on log spatial frequency, so a larger value means less high spatial frequency. Values are medians over sites.

| Backbone | Clean top-1, four-layer head | Spectral slope | Gradient norm (z per unit pixel change) | Held-out r |
| --- | --- | --- | --- | --- |
| Original DINOv2 | 84.5 | 0.13 | 2.184 | 0.892 |
| **L∞, all tokens** | | | | |
| 1/255, 5k | 83.9 | 0.75 | 0.159 | 0.897 |
| 2/255, 5k | 82.7 | 0.94 | 0.098 | 0.898 |
| 4/255, 5k | 79.0 | 1.19 | 0.064 | 0.903 |
| 8/255, 5k | 65.4 | 1.46 | 0.045 | 0.908 |
| 8/255, 40k | 70.8 | 1.49 | 0.042 | 0.903 |
| **L2, class token, 20,000 updates** | | | | |
| `l2e0p25_cls_s20000` | 84.4 | 0.73 | 0.280 | 0.897 |
| `l2e0p5_cls_s20000` | 83.9 | 0.91 | 0.167 | 0.899 |
| `l2e1_cls_s20000` | 83.0 | 1.12 | 0.104 | 0.901 |
| `l2e1p5_cls_s20000` | 81.7 | 1.25 | 0.081 | 0.900 |
| `l2e3_cls_s20000` | 77.2 | 1.44 | 0.055 | 0.903 |
| `l2e6_cls_s20000` | 63.0 | 1.69 | 0.037 | 0.901 |
| `l2e9_cls_s20000` | 43.7 | 1.82 | 0.030 | 0.895 |
| **L2 1.5, 50,000 updates, by objective** | | | | |
| `l2e1p5_cls_s50000` | 82.1 | 1.27 | 0.078 | 0.901 |
| `l2e1p5_clsce_s50000` | 81.6 | 1.36 | 0.066 | 0.903 |
| `l2e1p5_ce_s50000` | 81.0 | 1.40 | 0.061 | 0.903 |

[Medians over sites with 95% intervals](results/encoder-gradient-variants.csv)

![Spectral slope, gradient norm and held-out prediction against clean accuracy, and radial gradient power, for both sets of fine-tunes](figures/encoder-gradient-variants.png)

**Figure. Gradient of the fitted neural encoders for both sets of fine-tunes.** Colors and labels as in the figure above; the open circle is the 8/255 fine-tune after 40,000 updates. Points are medians over the 47 sites, against clean top-1 of Meta's four-layer linear head. (a) Spectral slope of the gradient of the predicted response with respect to the image. (b) Norm of that gradient. (c) Correlation between predicted and measured responses to held-out images. (d) Radial power of the gradient, median over sites, for six backbones. Bars are 95% bootstrap intervals from resampling sites. In (c), sites differ from each other by far more than backbones do, so the intervals are computed after subtracting each site's mean over the 16 backbones and are drawn around the median of the raw values. The intervals cover the sites and not the choice of test images, which is the same for every backbone. The results file also gives each backbone's held-out r minus the original's at the same site.

- **Rerun check.** The values for the L∞ fine-tunes are the existing ones. A rerun of the original backbone and of `at8_s5000` on another machine gave the same three medians to the digits shown.
- **Held-out prediction is slightly higher than the original's for every fine-tune in both sets.** The median gain per site is between 0.003 and 0.011 for the L2 fine-tunes and between 0.006 and 0.013 for the L∞ ones, and every interval excludes zero. In the L2 class-token series the gain is largest at radius 3 (0.011, higher at 43 of 47 sites) and smallest at radius 9 (0.003, 33 of 47).
- **The spectral slope rises with the training radius in both sets, and at similar clean accuracy it is larger for the L2 class-token fine-tunes.** `l2e1_cls_s20000` and `at2_s5000` have clean accuracy of 83.0% and 82.7% and slopes of 1.12 and 0.94. `l2e3_cls_s20000` has a slope of 1.44 at 77.2% clean accuracy; `at8_s5000` has 1.46 at 65.4%.
- **The gradient norm falls with the training radius in both sets.** At similar clean accuracy the two sets are close: 0.055 for `l2e3_cls_s20000` and 0.064 for `at4_s5000`.
- **With labels the slope is larger at the same radius:** 1.27 for `cls`, 1.36 for `clsce` and 1.40 for `ce` at radius 1.5 and 50,000 updates.

As for the ImageNet measures, the sets differ in several settings at once, and these values describe the checkpoints. The neural responses and the fitting scripts are not part of this repository.

**What was not done.** The L2 fine-tunes have not been used for accentuation sweeps or in a closed-loop experiment. A controlled comparison, with one trainer, one norm and radius, and only the objective changed, has not been run.

## Notes on the trainer and figures

- [`train.py`](train.py) takes the data, weights, and output paths as arguments. It keeps the objective, optimizer, and default settings of the run that produced `dinov2_vitb14_reg_at8_s5000`.
- The trainer was smoke-tested with the official pretrained backbone on CPU, including a weight update and a checkpoint reload. The full 5,000-step run on a GPU has not been repeated with this portable version.
- A rerun produces backbone weights and training losses. The figures above also required neural responses, fitted readouts, and synthesized stimuli from the experiments, which are not part of this repository.
