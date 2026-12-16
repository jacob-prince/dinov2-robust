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

## Notes on the trainer and figures

- [`train.py`](train.py) takes the data, weights, and output paths as arguments. It keeps the objective, optimizer, and default settings of the run that produced `dinov2_vitb14_reg_at8_s5000`.
- The trainer was smoke-tested with the official pretrained backbone on CPU, including a weight update and a checkpoint reload. The full 5,000-step run on a GPU has not been repeated with this portable version.
- A rerun produces backbone weights and training losses. The figures above also required neural responses, fitted readouts, and synthesized stimuli from the experiments, which are not part of this repository.
