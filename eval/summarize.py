"""Accuracy table and figure from the per-image results of imagenet_eval.py.

Accuracies get 95% Wilson intervals over images. Differences from the original backbone are paired over the same images
(mean per-image difference with a normal 95% interval).

Result names: "original", or "<norm>_e<radius>_<objective>_s<updates>" for a fine-tune. The norm is linf (radius in
units of 1/255) or l2 (radius in pixel units, "p" as the decimal point). The objective is tokens, cls, clsce, or ce.
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib
import matplotlib.lines
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Z = 1.959964
RED = "#E53935"                       # DINOv2, as in the other figures of this repository
LIGHT = "#F19290"                     # the fine-tuned backbone: a lighter tint of the same red
BLUE = "#1E88E5"                      # the L2 class-token fine-tunes
ORANGE = "#FB8C00"                    # the L2 fine-tunes that use labels
MAIN = "linf_e8_tokens_s5000"
NAME = r"(linf|l2)_e(\d+(?:p\d+)?)_(tokens|cls|clsce|ce)_s(\d+)"
OBJECTIVES = {"cls": "class-token MSE", "clsce": "cross-entropy + class-token MSE", "ce": "cross-entropy"}
CLEAN = ["head4_top1", "head4_top5", "head1_top1", "head1_top5", "knn_top1", "knn_top5", "probe_top1", "probe_top5"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory of <name>_clean.npz and <name>_attack.npz")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-figure", type=Path, required=True)
    parser.add_argument("--output-variants-figure", type=Path, help="Clean vs attacked accuracy for both sets of fine-tunes")
    return parser.parse_args()


def wilson(correct):
    n, p = len(correct), correct.mean()
    center = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return p, center - half, center + half


def paired(a, b):
    d = a.astype(float) - b.astype(float)
    half = Z * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


def load(results_dir):
    results = {}
    for path in sorted(results_dir.glob("*.npz")):
        name, kind = path.stem.rsplit("_", 1)
        data = np.load(path)
        for key in data.files:  # both attack files hold the clean accuracy of the attacked subset; keep the first
            if key.endswith("_top1") or key.endswith("_top5"):
                results.setdefault(name, {}).setdefault(key, data[key])
    return results


def parse(name):
    """(norm, radius, objective, updates) for a fine-tune, or None for the original."""
    match = re.fullmatch(NAME, name)
    if match is None:
        if name != "original":
            raise ValueError(f"Unrecognized result name: {name}")
        return None
    return match[1], float(match[2].replace("p", ".")), match[3], int(match[4])


def describe_l2(name):
    """(radius, objective, updates) for an L2 fine-tune, or None."""
    parsed = parse(name)
    return parsed[1:] if parsed and parsed[0] == "l2" else None


def describe(name):
    if name == "original":
        return "DINOv2", 0, 0
    norm, epsilon, objective, steps = parse(name)
    if norm == "l2":
        return f"DINOv2 fine-tuned, L2 {epsilon:g}, {OBJECTIVES[objective]}, {steps} updates", epsilon, steps
    label = "DINOv2 fine-tuned" if name == MAIN else f"DINOv2 fine-tuned, {epsilon:g}/255, {steps} updates"
    return label, int(epsilon), steps


def table(results):
    rows, base = [], results["original"]
    order = lambda n: (n != "original", n != MAIN, describe_l2(n) is not None, (describe_l2(n) or ("",) * 2)[1], describe(n)[1:])
    for name in sorted(results, key=order):
        label, epsilon, steps = describe(name)
        l2 = describe_l2(name)
        for measure, correct in results[name].items():
            p, lo, hi = wilson(correct)
            row = {"model": name, "label": label, "train_radius_255": "" if l2 else epsilon, "train_updates": steps,
                   "measure": measure, "images": len(correct), "accuracy_pct": 100 * p, "ci_low_pct": 100 * lo,
                   "ci_high_pct": 100 * hi, "train_norm": "" if name == "original" else "l2" if l2 else "linf",
                   "train_radius_l2": f"{l2[0]:g}" if l2 else "",
                   "objective": "" if name == "original" else l2[1] if l2 else "tokens"}
            if name != "original" and measure in base:
                d, dlo, dhi = paired(correct, base[measure])
                row.update(diff_vs_original_pct=100 * d, diff_ci_low_pct=100 * dlo, diff_ci_high_pct=100 * dhi)
            rows.append(row)
    return rows


def write_csv(rows, path):
    fields = ["model", "label", "train_radius_255", "train_updates", "measure", "images", "accuracy_pct", "ci_low_pct",
              "ci_high_pct", "diff_vs_original_pct", "diff_ci_low_pct", "diff_ci_high_pct", "train_norm", "train_radius_l2",
              "objective"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in row.items()})


def point(ax, x, correct, color, marker="o", **kw):
    p, lo, hi = (100 * v for v in wilson(correct))
    ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt=marker, color=color, ms=4, elinewidth=0.8, capsize=1.5, **kw)
    return p


def variants_figure(results, path):
    """Clean accuracy against attacked accuracy, one point per backbone, for an L-infinity and an L2 attack."""
    set_style()
    groups = [
        ("L-infinity, all tokens, 5,000 updates", LIGHT, "o", sorted([n for n in results if re.fullmatch(r"linf_e\d+_tokens_s5000", n)], key=lambda n: describe(n)[1])),
        ("L2, class token, 20,000 updates", BLUE, "s", sorted([n for n in results if (describe_l2(n) or (0, "", 0))[1:] == ("cls", 20000)], key=lambda n: describe(n)[1])),
        ("L2 1.5, 50,000 updates: class token (unmarked), class token + labels, labels", ORANGE, "D", [n for n in ("l2_e1p5_cls_s50000", "l2_e1p5_clsce_s50000", "l2_e1p5_ce_s50000") if n in results]),
    ]
    panels = [(x, y, xl, yl, f"{yt} by {xt}")
              for x, xl, xt in (("head4_top1", "Clean top-1, official linear head (%)", "linear-head accuracy"),
                                ("knn_top1", "Clean top-1, kNN (%)", "kNN accuracy"))
              for y, yl, yt in (("attack_r4_top1", "Top-1 under L-infinity 4/255 (%)", "Accuracy under L-infinity attack"),
                                ("attack_l2e3_top1", "Top-1 under L2 3 (%)", "Accuracy under L2 attack"))]
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 150 / 25.4), gridspec_kw={"wspace": 0.3, "hspace": 0.45})
    for ax, (x, y, xl, yl, title) in zip(axes.ravel(), panels):
        for label, color, marker, names in groups:
            names = [n for n in names if x in results[n] and y in results[n]]
            xs = [100 * results[n][x].mean() for n in names]
            ys = [point(ax, 100 * results[n][x].mean(), results[n][y], color, marker) for n in names]
            ax.plot(xs, ys, color=color, lw=1, ls="-" if marker != "D" else ":", label=label)
            for n, px, py in zip(names, xs, ys):
                tag = {"cls": "", "clsce": "+labels", "ce": "labels"}[describe_l2(n)[1]] if marker == "D" else f"{describe(n)[1]:g}"
                # labels of neighboring points stay apart: L2 class-token labels below left, L-infinity labels of the
                # large radii above left, the rest above right
                below, left = marker == "s", marker == "s" or (marker == "o" and describe(n)[1] >= 4)
                ax.annotate(tag, (px, py), textcoords="offset points", xytext=(-4 if left else 4, -4 if below else 3),
                            fontsize=5, color=color, ha="right" if left else "left", va="top" if below else "bottom")
        if x in results["original"] and y in results["original"]:
            point(ax, 100 * results["original"][x].mean(), results["original"][y], RED, "o", label="DINOv2")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.set_ylim(bottom=-4)
        ax.grid(lw=0.4, color="0.9")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    for letter, ax in zip("abcd", axes.ravel()):
        ax.text(-0.12, 1.08, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")


def set_style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial"],
                         "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "legend.fontsize": 6, "legend.frameon": False})


def figure(results, path):
    set_style()
    models = [("original", "DINOv2", RED), (MAIN, "DINOv2 fine-tuned", LIGHT)]
    series = sorted([n for n in results if n.startswith("linf_e8_tokens_s")], key=lambda n: describe(n)[2])
    radii = sorted([n for n in results if re.fullmatch(r"linf_e\d+_tokens_s5000", n)], key=lambda n: describe(n)[1])
    panels = 4 if len(series) > 1 or len(radii) > 1 else 2
    rows = panels // 2
    fig, axes = plt.subplots(rows, 2, figsize=(180 / 25.4, 62 * rows / 25.4), gridspec_kw={"wspace": 0.3, "hspace": 0.55})
    axes = axes.ravel()

    ax = axes[0]
    measures = [("head4_top1", "Official\nlinear head"), ("knn_top1", "kNN,\nk = 20"), ("probe_top1", "New linear\nprobe")]
    for i, (name, label, color) in enumerate(models):
        for j, (measure, _) in enumerate(measures):
            if measure in results.get(name, {}):
                point(ax, j + (i - 0.5) * 0.25, results[name][measure], color, label=label if j == 0 else None)
    ax.set_xticks(range(len(measures)), [m[1] for m in measures])
    ax.set_xlim(-0.5, len(measures) - 0.5)
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("Clean ImageNet accuracy by measure")
    ax.legend(loc="center")
    ax.grid(axis="y", lw=0.4, color="0.9")

    ax = axes[1]
    for name, label, color in models:
        keys = sorted([k for k in results.get(name, {}) if k.startswith("attack_r")], key=lambda k: float(k[8:-5]))
        if keys:
            xs = [float(k[8:-5]) for k in keys]
            ys = [point(ax, x, results[name][k], color) for x, k in zip(xs, keys)]
            ax.plot(xs, ys, color=color, lw=1, label=label)
    ax.set_xticks([0, 1, 4, 8], ["0", "1", "4", "8"])
    ax.set_xlabel("Attack radius (/255)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("Accuracy under PGD attack")
    ax.legend(loc="upper right")
    ax.grid(axis="y", lw=0.4, color="0.9")

    if panels == 4:
        for ax, names, xof, xlabel, title in (
            (axes[2], series, lambda n: describe(n)[2], "Fine-tuning updates at 8/255", "Clean accuracy across fine-tuning"),
            (axes[3], radii, lambda n: describe(n)[1], "Training radius (/255), 5,000 updates", "Clean accuracy by training radius"),
        ):
            for measure, marker, style in (("head4_top1", "o", "-"), ("knn_top1", "s", "--")):
                xs = [xof(n) for n in names]
                ys = [point(ax, xof(n), results[n][measure], LIGHT, marker) for n in names]
                ax.plot(xs, ys, color=LIGHT, lw=1, ls=style)
                ax.axhline(100 * results["original"][measure].mean(), color=RED, lw=0.8, ls=style)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Top-1 accuracy (%)")
            ax.set_title(title)
            ax.grid(axis="y", lw=0.4, color="0.9")
        axes[2].set_xscale("log")
        axes[2].set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"])
        axes[3].set_xticks([1, 2, 4, 8])
        axes[2].legend(handles=[
            matplotlib.lines.Line2D([], [], color="0.4", marker="o", ms=4, ls="-", lw=1, label="Official linear head"),
            matplotlib.lines.Line2D([], [], color="0.4", marker="s", ms=4, ls="--", lw=1, label="kNN, k = 20"),
        ], loc="lower right")
        axes[3].legend(handles=[
            matplotlib.lines.Line2D([], [], color=RED, lw=1, label="DINOv2"),
            matplotlib.lines.Line2D([], [], color=LIGHT, lw=1, marker="o", ms=4, label="DINOv2 fine-tuned"),
        ], loc="lower left")
    for letter, ax in zip("abcd", axes):
        ax.text(-0.12, 1.08, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")


def main():
    args = parse_args()
    results = load(args.results_dir)
    rows = table(results)
    write_csv(rows, args.output_csv)
    figure(results, args.output_figure)
    if args.output_variants_figure:
        variants_figure(results, args.output_variants_figure)
    for row in rows:
        if row["model"] in ("original", MAIN):
            diff = f" | diff {row['diff_vs_original_pct']:+.2f} [{row['diff_ci_low_pct']:+.2f}, {row['diff_ci_high_pct']:+.2f}]" if "diff_vs_original_pct" in row else ""
            print(f"{row['label']:18s} {row['measure']:16s} {row['accuracy_pct']:6.2f} [{row['ci_low_pct']:.2f}, {row['ci_high_pct']:.2f}]{diff}")


if __name__ == "__main__":
    main()
