# Adversarial fine-tuning of DINOv2

This repository contains the trainer for `dinov2_vitb14_reg_at8_s5000`, the backbone used in our closed-loop stimulus-synthesis experiments in macaque visual cortex. We initialized DINOv2 ViT-B/14 with four register tokens from Meta's pretrained weights, then fine-tuned for 5,000 updates using unlabeled ImageNet images and an L∞ radius of 8/255.

## Pretrained weights

The fine-tuned backbones are available at [huggingface.co/jacob-prince/dinov2-robust](https://huggingface.co/jacob-prince/dinov2-robust). Each file is a PyTorch `state_dict` for `dinov2_vitb14_reg`, named `dinov2_vitb14_reg_at<radius>_s<updates>.pt`, where the radius is the L-infinity training bound in units of 1/255. The 8/255 run is saved after 100, 200, 500, 1,000, 2,000, 5,000, 10,000, 20,000, and 40,000 updates. The 1/255, 2/255, and 4/255 runs are saved after 100 to 5,000 updates. `SHA256SUMS.txt` lists the checksum of every file. Each `log_at<radius>.pt` file is a tensor of training losses with three columns: update, attacked distance before the update, and clean distance after it. `log_at8_from5000.pt` covers the continuation of the 8/255 run.

The example needs `torch` and `huggingface_hub`. It loads the architecture from the upstream default branch through Torch Hub. For a pinned upstream revision, use `load_backbone` with the checkout described under [Rerun the 5,000-step fine-tune](#rerun-the-5000-step-fine-tune).

```python
import torch
from huggingface_hub import hf_hub_download

model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
path = hf_hub_download("jacob-prince/dinov2-robust", "dinov2_vitb14_reg_at8_s5000.pt")
model.load_state_dict(torch.load(path, map_location="cpu"))
model.eval()
```

## Training objective

The original DINOv2 is a frozen teacher. For each clean crop, it supplies the final LayerNorm outputs for the class token, four register tokens, and 256 patch tokens. Seven steps of random-start projected gradient ascent find a perturbation that increases the mean squared error between the student's perturbed-image tokens and the teacher's clean-image tokens. AdamW then updates the student to reduce that same error. This adapts the FARE objective from CLIP embeddings to the entire DINOv2 token sequence. [Schlarmann et al., ICML 2024](https://github.com/chs20/RobustVLM)

![Fine-tuning objective, training losses, adversarial sensitivity, and input gradients](figures/token-objective-and-gradients.png)

The loss curves are training minibatch measurements from the original 8/255 run. At Monkey B channel 250, an 8/255 test attack moved the fitted encoder's prediction across 1.88 times the measured response range for the original backbone and 0.14 times the range after fine-tuning. Held-out natural-image encoding correlations were 0.92 and 0.93 for that analysis. The spectral and gradient panels also measure fitted neural encoders. [Original training log](results/at8-training-log.csv)

## ImageNet recognition

On the 50,000 ImageNet-1k validation images, fine-tuning lowered top-1 accuracy from 84.6% to 65.4% with Meta's four-layer linear head for this backbone, which was trained on the original features; the original's 84.6% matches Meta's published value. Two measures that do not reuse that head fell by about 11.6 points: k-nearest-neighbor classification of the class token (k = 20, 200 training images per class) from 79.7% to 68.1%, and a new linear probe trained on each backbone's frozen features from 80.6% to 69.0%. Under a 10-step PGD attack on the classification loss, applied to 5,000 validation images, the original kept 2.7% top-1 at radius 1/255 and none at 4/255, while the fine-tuned backbone kept 60.0%, 37.0%, and 14.1% at 1, 4, and 8/255. Early in training the cost was larger: after 200 updates, the official head scored 0.5% and k-nearest-neighbor 23.3%. Accuracy then recovered with longer training, and the official head reached 70.9% after 40,000 updates. Smaller training radii cost less: 83.9% at 1/255 and 79.0% at 4/255 after 5,000 updates. [Accuracies with 95% intervals and paired differences](results/imagenet-accuracy.csv)

![Clean accuracy by measure, accuracy under attack, and clean accuracy across fine-tuning updates and training radii](figures/imagenet-accuracy.png)

The table covers the original backbone, the nine checkpoints of the 8/255 run, and the 5,000-update checkpoints of the 1/255, 2/255, and 4/255 runs. The earlier checkpoints of the three smaller radii were not evaluated. A rerun of all 15 evaluations on H100 GPUs, from the Hugging Face files and the setup below, matched the table within 0.04 points for the official heads, k-nearest-neighbor, and attack measures, and within 0.10 points for the linear probe, which is trained anew in each run.

To rerun the evaluation, first create the environment and the `inputs` directory as described under [Rerun the 5,000-step fine-tune](#rerun-the-5000-step-fine-tune). Then download the fine-tuned weights and the two official linear heads. Next, run `eval/imagenet_eval.py` once for each backbone, plus a second run with `--measures attack` for the attack. Omit `--weights` to evaluate the original. Point `--imagenet-val` at a validation directory with class subfolders, such as `val/n01440764/`. One A100 ran the full list in [`reference/eval_imagenet.sh`](reference/eval_imagenet.sh), 15 evaluations, in 76 minutes.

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

Use Python 3.12, PyTorch with CUDA and bfloat16 support, and an ImageNet-1k training directory in torchvision `ImageFolder` format. The original job requested one H100. The commands below use a CUDA 12.6 PyTorch build. Select the build that matches your GPU environment. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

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

Use the ViT-B/14 **with registers** backbone file. The cached official weights used to verify the trainer have SHA-256 `73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71`. The historical trainer loaded the upstream default branch through Torch Hub. Its exact upstream revision and CUDA library versions were unrecorded in the local run log. The setup above pins a reproduction revision. All data and weights are loaded from disk during training. [Official DINOv2 code and weights](https://github.com/facebookresearch/dinov2)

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

The final weights are `runs/at8/dinov2_vitb14_reg_at8_s5000.pt`, a model state dict. The trainer also writes `log_at8.csv` with attacked loss before the update and clean loss after the update at each logging step. The historical CSV ends near 0.585 attacked and 0.406 clean for step 5,000. The values depend on the sampled minibatch and runtime.

For a quick smoke test, use the same command with a fresh `--output-dir runs/smoke --steps 1 --batch-size 1 --workers 0`. A directory with one class subfolder and a few JPEGs is sufficient for this test. Add `--device cpu` to exercise the training path in float32 without a GPU.

For the radius series, repeat with `--epsilon 1`, `2`, or `4` and a separate output directory for each. To reproduce the historical continuation of the 8/255 run, use the original `runs/at8` directory and change `--steps 5000` to `--resume 5000 --steps 40000`. The continuation loads the student weights, keeps the original teacher, and starts a fresh optimizer and warm-up. It was used for the checkpoint series. The experiments used the 5,000-step checkpoint.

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

Both backbones were fitted to macaque neural responses with ridge readouts of frozen features. The top figure shows Monkey R channel 64, including example stimulus sweeps, natural-image prediction, and recorded control. The second summarizes the three recording sites. Across those sites, the mean natural-image encoding correlation was 0.71 for the original model and 0.72 after fine-tuning. The plotted control slopes increased from 0.04 to 0.14 in Monkey B, 0.26 to 0.47 in Monkey P, and 0.50 to 0.90 in Monkey R. These are the snapshots from the first three control sessions.

![Monkey R channel 64 stimulus sweeps, held-out natural-image prediction, and measured control](figures/monkey-r-closed-loop.png)

![Natural-image prediction and measured control across the three experimental sites](figures/closed-loop-summary.png)

The checkpoint-series figure below shows the effect of radius and training duration on encoder gradient properties, held-out encoding accuracy, and the predicted response of a separate robust ResNet50 encoder to the generated sweeps. The last measurement is an in-silico diagnostic.

![Encoder measurements across perturbation radii and fine-tuning checkpoints](figures/checkpoint-series.png)

## Notes on the trainer and figures

[`train.py`](train.py) takes the data, weights, and output paths as arguments and keeps the objective, optimizer, and default settings of the run that produced `dinov2_vitb14_reg_at8_s5000`. It was smoke-tested with the official pretrained backbone on CPU, including a weight update and a checkpoint reload. The full 5,000-step run on a GPU has not been repeated with this portable version.

A rerun produces backbone weights and training losses. The figures above also required neural responses, fitted readouts, and synthesized stimuli from the experiments, which are not part of this repository.
