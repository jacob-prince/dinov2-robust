"""ImageNet-1k recognition of a DINOv2 ViT-B/14 register backbone, original or fine-tuned.

--measures clean: top-1 and top-5 of Meta's official linear heads (one-layer and four-layer) on the 50,000 validation
images, DINO k-nearest-neighbor classification of the last-layer class token against a class-balanced training subset,
and a linear probe trained on the same frozen training-subset features. Writes <output-dir>/<name>_clean.npz.
--measures attack: top-1 of backbone plus official four-layer head under L-infinity PGD on the cross-entropy loss, on a
fixed random subset of validation images. Writes <output-dir>/<name>_attack.npz.
--measures attack --attack-norm l2: the same attack with an L2 bound on the perturbation, in pixel units for inputs in
[0, 1]. Writes <output-dir>/<name>_attackl2.npz.

Per-image correctness is saved so that summarize.py can compute intervals and paired differences between backbones.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import ImageFolder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import load_backbone  # noqa: E402

EMBED = 768
SEED = 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imagenet-val", type=Path, required=True, help="ImageNet validation directory with class subdirectories")
    parser.add_argument("--imagenet-train", type=Path, help="ImageNet train directory with class subdirectories (clean measures)")
    parser.add_argument("--dinov2-repo", type=Path, required=True, help="Local checkout of facebookresearch/dinov2")
    parser.add_argument("--base-weights", type=Path, required=True, help="Original ViT-B/14 register checkpoint")
    parser.add_argument("--weights", type=Path, help="Fine-tuned state dict; omit to evaluate the original backbone")
    parser.add_argument("--linear-head", type=Path, required=True, help="dinov2_vitb14_reg4_linear_head.pth")
    parser.add_argument("--linear4-head", type=Path, required=True, help="dinov2_vitb14_reg4_linear4_head.pth")
    parser.add_argument("--name", required=True, help="Label for the output files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--measures", choices=("clean", "attack"), default="clean")
    parser.add_argument("--train-per-class", type=int, default=200, help="Training images per class for kNN and the probe")
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--knn-temperature", type=float, default=0.07)
    parser.add_argument("--probe-epochs", type=int, default=20)
    parser.add_argument("--attack-images", type=int, default=5000)
    parser.add_argument("--attack-norm", choices=("linf", "l2"), default="linf")
    parser.add_argument("--attack-radii", type=float, nargs="+",
                        help="L-infinity radii in units of 1/255 (default 1 4 8), or L2 radii in pixel units (default 1.5 3 6)")
    parser.add_argument("--attack-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--attack-batch-size", type=int, default=50, help="Smaller batches fit the PGD gradients in memory")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    args = parser.parse_args()
    if args.attack_radii is None:
        args.attack_radii = [1, 4, 8] if args.attack_norm == "linf" else [1.5, 3, 6]
    if args.measures == "clean" and args.imagenet_train is None:
        parser.error("--imagenet-train is required for the clean measures")
    return args


class Classifier(torch.nn.Module):
    """Pixels in [0, 1] -> official linear-head inputs, as in dinov2/hub/classifiers.py."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def features(self, pixels):
        """Class tokens of the last four layers, then the mean last-layer patch token (5 x 768).

        The four-layer head reads all five; the one-layer head reads the last two (class token and mean patch token
        of the last layer); kNN reads the last-layer class token."""
        layers = self.backbone.get_intermediate_layers((pixels - self.mean) / self.std, n=4, return_class_token=True)
        return torch.cat([layers[0][1], layers[1][1], layers[2][1], layers[3][1], layers[3][0].mean(dim=1)], dim=1)


def load_head(path, layers):
    head = torch.nn.Linear((1 + layers) * EMBED, 1000)
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return head


def eval_transform():
    """DINOv2 classification evaluation transform without normalization (applied inside Classifier)."""
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])


def balanced_subset(data, per_class):
    """Same images for every backbone: a seeded draw of per_class images from each class."""
    rng = np.random.default_rng(SEED)
    targets = np.asarray(data.targets)
    chosen = [rng.choice(np.flatnonzero(targets == c), per_class, replace=False) for c in range(len(data.classes))]
    return np.sort(np.concatenate(chosen))


@torch.no_grad()
def extract(model, data, indices, args, device):
    subset = torch.utils.data.Subset(data, indices.tolist()) if indices is not None else data
    loader = torch.utils.data.DataLoader(subset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    features, labels, started = [], [], time.monotonic()
    for i, (pixels, y) in enumerate(loader):
        features.append(model.features(pixels.to(device, non_blocking=True)).half().cpu())
        labels.append(y)
        if i % 50 == 0:
            print(f"  {(i + 1) * args.batch_size:7d}/{len(subset)} | {time.monotonic() - started:.0f}s", flush=True)
    return torch.cat(features), torch.cat(labels)


def topk_correct(logits, labels, k=5):
    top = logits.topk(k, dim=1).indices
    hit = top == labels[:, None]
    return hit[:, 0].numpy(), hit.any(dim=1).numpy()


@torch.no_grad()
def apply_head(head, features, device):
    out = [head(chunk.to(device).float()).cpu() for chunk in features.split(4096)]
    return torch.cat(out)


@torch.no_grad()
def knn(train_x, train_y, val_x, k, temperature, device):
    """DINO weighted kNN: cosine similarity, top-k neighbors, votes weighted by exp(similarity / temperature)."""
    train_x = F.normalize(train_x.to(device).float(), dim=1)
    train_y = train_y.to(device)
    scores = []
    for chunk in val_x.split(1000):
        sim, idx = (F.normalize(chunk.to(device).float(), dim=1) @ train_x.T).topk(k, dim=1)
        votes = torch.zeros(len(chunk), 1000, device=device)
        votes.scatter_add_(1, train_y[idx], (sim / temperature).exp())
        scores.append(votes.cpu())
    return torch.cat(scores)


def train_probe(train_x, train_y, epochs, device):
    """Linear probe on standardized frozen features: AdamW, cosine schedule, fixed settings for every backbone."""
    x = train_x.to(device).float()
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / std
    y = train_y.to(device)
    head = torch.nn.Linear(x.shape[1], 1000).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    batches = math.ceil(len(x) / 1024)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * batches)
    generator = torch.Generator(device=device).manual_seed(SEED)
    for epoch in range(epochs):
        order = torch.randperm(len(x), device=device, generator=generator)
        for b in range(batches):
            idx = order[b * 1024:(b + 1) * 1024]
            loss = F.cross_entropy(head(x[idx]), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        print(f"  probe epoch {epoch + 1} | loss {loss.item():.3f}", flush=True)
    head.eval()
    return lambda features: head((features.to(device).float() - mean) / std)


def clean(args, model, device):
    path = args.output_dir / f"{args.name}_clean.npz"
    val = ImageFolder(args.imagenet_val, eval_transform())
    print(f"validation features: {len(val)} images", flush=True)
    val_x, val_y = extract(model, val, None, args, device)
    results = {"labels": val_y.numpy()}
    for name, path_, layers, cols in (("head1", args.linear_head, 1, slice(3 * EMBED, None)),
                                      ("head4", args.linear4_head, 4, slice(None))):
        logits = apply_head(load_head(path_, layers).to(device), val_x[:, cols], device)
        results[f"{name}_top1"], results[f"{name}_top5"] = topk_correct(logits, val_y)
        print(f"{name}: top-1 {results[f'{name}_top1'].mean():.4f} top-5 {results[f'{name}_top5'].mean():.4f}", flush=True)

    train = ImageFolder(args.imagenet_train, eval_transform())
    indices = balanced_subset(train, args.train_per_class)
    print(f"training-subset features: {len(indices)} of {len(train)} images", flush=True)
    train_x, train_y = extract(model, train, indices, args, device)
    cls = slice(3 * EMBED, 4 * EMBED)
    scores = knn(train_x[:, cls], train_y, val_x[:, cls], args.knn_k, args.knn_temperature, device)
    results["knn_top1"], results["knn_top5"] = topk_correct(scores, val_y)
    print(f"knn: top-1 {results['knn_top1'].mean():.4f} top-5 {results['knn_top5'].mean():.4f}", flush=True)

    probe = train_probe(train_x, train_y, args.probe_epochs, device)
    with torch.no_grad():
        logits = torch.cat([probe(chunk).cpu() for chunk in val_x.split(4096)])
    results["probe_top1"], results["probe_top5"] = topk_correct(logits, val_y)
    print(f"probe: top-1 {results['probe_top1'].mean():.4f} top-5 {results['probe_top5'].mean():.4f}", flush=True)
    np.savez_compressed(path, train_indices=indices, **results)
    print(f"saved {path}", flush=True)


def l2_norm(x):
    return x.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None, None]


def attack(args, model, device):
    l2 = args.attack_norm == "l2"
    path = args.output_dir / f"{args.name}_{'attackl2' if l2 else 'attack'}.npz"
    val = ImageFolder(args.imagenet_val, eval_transform())
    indices = np.sort(np.random.default_rng(SEED).choice(len(val), args.attack_images, replace=False))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(val, indices.tolist()), batch_size=args.attack_batch_size,
                                         num_workers=args.workers, pin_memory=True)
    head = load_head(args.linear4_head, 4).to(device).requires_grad_(False)
    model.requires_grad_(False)
    torch.manual_seed(SEED)
    correct = {r: [] for r in [0, *args.attack_radii]}
    started = time.monotonic()
    for pixels, y in loader:
        pixels, y = pixels.to(device), y.to(device)
        with torch.no_grad():
            correct[0].append((head(model.features(pixels)).argmax(1) == y).cpu())
        for r in args.attack_radii:
            eps = r if l2 else r / 255
            step = 2.5 * eps / args.attack_steps
            if l2:  # uniform random start in the L2 ball
                delta = torch.randn_like(pixels)
                delta = delta / l2_norm(delta) * eps * torch.rand(len(pixels), 1, 1, 1, device=device) ** (1 / delta[0].numel())
            else:
                delta = (torch.rand_like(pixels) * 2 - 1) * eps
            delta.requires_grad_(True)
            for _ in range(args.attack_steps):
                loss = F.cross_entropy(head(model.features((pixels + delta).clamp(0, 1))), y)
                gradient, = torch.autograd.grad(loss, delta)
                if l2:  # normalized-gradient step, then projection onto the ball
                    delta = delta + step * gradient / l2_norm(gradient)
                    delta = delta * (eps / l2_norm(delta)).clamp(max=1)
                else:
                    delta = (delta + step * gradient.sign()).clamp(-eps, eps)
                delta = delta.detach().requires_grad_(True)
            with torch.no_grad():
                correct[r].append((head(model.features((pixels + delta).clamp(0, 1))).argmax(1) == y).cpu())
        print(f"  {sum(len(c) for c in correct[0]):5d}/{len(indices)} | {time.monotonic() - started:.0f}s", flush=True)
    # radius 0 is the clean accuracy of the attacked subset; L2 radii are written with "p" as the decimal point
    results = {(f"attack_l2e{r:g}_top1".replace(".", "p") if l2 and r else f"attack_r{r:g}_top1"): torch.cat(c).numpy()
               for r, c in correct.items()}
    for key, value in results.items():
        print(f"{key}: {value.mean():.4f}", flush=True)
    np.savez_compressed(path, indices=indices, labels=np.asarray(val.targets)[indices], **results)
    print(f"saved {path}", flush=True)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    backbone = load_backbone(args.dinov2_repo, args.weights or args.base_weights, device)
    model = Classifier(backbone).to(device).eval()
    print(f"{args.name}: {args.weights or args.base_weights}", flush=True)
    (clean if args.measures == "clean" else attack)(args, model, device)


if __name__ == "__main__":
    main()
