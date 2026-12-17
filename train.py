"""Adversarial token distillation for DINOv2 ViT-B/14 with registers.

Teacher: frozen original model on clean images. Student: same weights, trained so that
its tokens for adversarially perturbed images match the teacher's clean-image tokens.
"""

import argparse
import copy
import csv
import math
import os
import time
from pathlib import Path

import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder

MODEL = "dinov2_vitb14_reg"
PGD_STEPS = 7
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
WARMUP = 50
FRESH_CHECKPOINTS = (100, 200, 500, 1000, 2000, 5000)
CONTINUATION_CHECKPOINTS = (10000, 20000, 40000)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet-train", type=Path, required=True, help="ImageNet train directory with class subdirectories")
    parser.add_argument("--dinov2-repo", type=Path, required=True, help="Local checkout of facebookresearch/dinov2")
    parser.add_argument("--base-weights", type=Path, required=True, help="Original ViT-B/14 register checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, default=8, help="L-infinity radius in units of 1/255")
    parser.add_argument("--steps", type=int, help="Total steps, including steps before a continuation")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CPU is intended for smoke tests")
    parser.add_argument("--resume", type=int, default=0, metavar="STEP", help="Continue from this checkpoint in the output directory")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = CONTINUATION_CHECKPOINTS[-1] if args.resume else FRESH_CHECKPOINTS[-1]
    if args.resume < 0 or args.steps <= args.resume:
        parser.error("steps must exceed the nonnegative resume step")
    if not math.isfinite(args.epsilon) or not 0 < args.epsilon <= 255:
        parser.error("epsilon must be in (0, 255]")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch size must be positive and workers nonnegative")
    for path in (args.imagenet_train, args.dinov2_repo / "hubconf.py", args.base_weights):
        if not path.exists():
            parser.error(f"Missing input: {path}")
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("CUDA training requires an NVIDIA GPU with bfloat16 support")
    return args


def load_backbone(dinov2_repo, weights, device):
    """Load the official architecture and a local backbone state dict."""
    model = torch.hub.load(str(dinov2_repo.resolve()), MODEL, source="local", pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def token_outputs(model, pixels, mean, std):
    """Final normalized class, register, and patch tokens in sequence order."""
    features = model.forward_features((pixels - mean) / std)
    return model.norm(features["x_prenorm"]).float()


def train(args):
    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    eps = args.epsilon / 255
    alpha = 2.5 * eps / PGD_STEPS
    run = f"linf_e{args.epsilon:g}_tokens".replace(".", "p")
    prefix = f"{MODEL}_{run}"

    def checkpoint(step):
        return args.output_dir / f"{prefix}_s{step}.pt"

    schedule = CONTINUATION_CHECKPOINTS if args.resume else FRESH_CHECKPOINTS
    save_steps = {s for s in schedule if args.resume < s <= args.steps} | {args.steps}
    suffix = f"_from{args.resume}" if args.resume else ""
    log_path = args.output_dir / f"log_{run}{suffix}.csv"
    for path in [log_path, *(checkpoint(s) for s in sorted(save_steps))]:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    if args.resume and not checkpoint(args.resume).is_file():
        raise FileNotFoundError(f"Missing continuation checkpoint: {checkpoint(args.resume)}")

    torch.manual_seed(args.resume)
    student = load_backbone(args.dinov2_repo, args.base_weights, device)
    teacher = copy.deepcopy(student).requires_grad_(False)
    if args.resume:
        student.load_state_dict(torch.load(checkpoint(args.resume), map_location=device, weights_only=True))
    student.requires_grad_(True)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    data = ImageFolder(args.imagenet_train, transform)
    if len(data) < args.batch_size:
        raise ValueError(f"Need at least {args.batch_size} images for drop_last=True. Found {len(data)}.")
    loader = torch.utils.data.DataLoader(
        data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        drop_last=True, persistent_workers=args.workers > 0,
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    step = args.resume
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"epsilon {args.epsilon:g}/255 | {len(data)} images | batch {args.batch_size}", flush=True)
    with log_path.open("x", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["step", "distance_attacked", "distance_clean", "token_variance", "elapsed_seconds"])
        while step < args.steps:
            for pixels, _ in loader:
                pixels = pixels.to(device, non_blocking=True)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    target = token_outputs(teacher, pixels, mean, std)

                student.eval()
                delta = ((torch.rand_like(pixels) * 2 - 1) * eps).requires_grad_(True)
                for _ in range(PGD_STEPS):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        attacked = (pixels + delta).clamp(0, 1)
                        attack_loss = (token_outputs(student, attacked, mean, std) - target).square().mean()
                    gradient, = torch.autograd.grad(attack_loss, delta)
                    delta = (delta + alpha * gradient.sign()).clamp(-eps, eps).detach().requires_grad_(True)

                student.train()
                attacked = (pixels + delta.detach()).clamp(0, 1)
                for group in optimizer.param_groups:
                    group["lr"] = LEARNING_RATE * min(1.0, (step - args.resume + 1) / WARMUP)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss = (token_outputs(student, attacked, mean, std) - target).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1

                if step == 1 or step % 50 == 0 or step == args.steps:
                    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        clean_loss = (token_outputs(student, pixels, mean, std) - target).square().mean().item()
                    attacked_loss = loss.item()
                    elapsed = time.monotonic() - started
                    writer.writerow([step, attacked_loss, clean_loss, target.var().item(), round(elapsed, 3)])
                    log.flush()
                    print(f"step {step:5d} | attacked {attacked_loss:.4f} | clean {clean_loss:.4f} | {elapsed:.0f}s", flush=True)

                if step in save_steps:
                    destination = checkpoint(step)
                    temporary = destination.with_suffix(".pt.tmp")
                    torch.save(student.state_dict(), temporary)
                    temporary.replace(destination)
                    print(f"saved {destination}", flush=True)
                if step >= args.steps:
                    break


if __name__ == "__main__":
    train(parse_args())
