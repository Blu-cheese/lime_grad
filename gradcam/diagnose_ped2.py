from __future__ import annotations

"""Diagnostic harness for the Ped2 autoencoder.

Loads a trained checkpoint and, on the test split, answers three questions:

1. Which frame-scoring scheme separates anomalies best (spatial mean vs. max vs.
   top-k pixel error)? This tells us whether the weak frame AUROC is a *scoring*
   problem or a *model* problem.
2. Which test sequences does the model fail on (per-sequence AUROC)?
3. What do the failures look like (per-sequence score-vs-label timelines)?

Run:
    python diagnose_ped2.py \
        --checkpoint ../runs/ped2_main/best_autoencoder.pt \
        --dataset-root ../data \
        --output-dir ../runs/ped2_main/diagnostics
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

try:
    from data.ucsd_ped2 import UCSDPed2ClipDataset
    from models.ped2_autoencoder import Ped2ConvAutoencoder
    from utils.anomaly import binary_auroc, reconstruction_error_map
except ImportError:
    from .data.ucsd_ped2 import UCSDPed2ClipDataset
    from .models.ped2_autoencoder import Ped2ConvAutoencoder
    from .utils.anomaly import binary_auroc, reconstruction_error_map


# ---- frame scoring schemes -------------------------------------------------
# error_map: [batch, time, height, width] -> frame scores [batch, time]

def score_mean(error_map: torch.Tensor) -> torch.Tensor:
    return error_map.mean(dim=(2, 3))


def score_max(error_map: torch.Tensor) -> torch.Tensor:
    return error_map.amax(dim=(2, 3))


def score_topk(error_map: torch.Tensor, ratio: float = 0.02) -> torch.Tensor:
    flat = error_map.flatten(2)  # [b, t, h*w]
    k = max(1, int(round(flat.shape[-1] * ratio)))
    top, _ = torch.topk(flat, k=k, dim=-1)
    return top.mean(dim=-1)


SCHEMES = {
    "mean": score_mean,
    "max": score_max,
    "topk2pct": lambda em: score_topk(em, 0.02),
    "topk10pct": lambda em: score_topk(em, 0.10),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose the Ped2 autoencoder.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default="../data")
    parser.add_argument("--output-dir", default="../runs/ped2_main/diagnostics")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def select_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def per_sequence_minmax(scores: np.ndarray) -> np.ndarray:
    lo, hi = float(scores.min()), float(scores.max())
    if hi > lo:
        return (scores - lo) / (hi - lo)
    return np.zeros_like(scores)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    print(f"Device: {device}")
    print(f"Checkpoint best_val_loss: {ckpt.get('best_val_loss')}")

    test = UCSDPed2ClipDataset(
        root=args.dataset_root,
        split="test",
        clip_length=cfg["clip_length"],
        stride=cfg["stride"],
        image_size=tuple(cfg["image_size"]),
        channels=1,
    )
    loader = DataLoader(
        Subset(test, list(range(len(test)))),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = Ped2ConvAutoencoder(in_channels=1, base_channels=cfg["base_channels"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # sequence -> scheme -> {frame_index: [score_sum, count]}, plus labels per frame
    accum: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(
        lambda: {name: defaultdict(lambda: [0.0, 0.0]) for name in SCHEMES}
    )
    labels: dict[str, dict[int, int]] = defaultdict(dict)

    with torch.no_grad():
        for batch in loader:
            inputs = batch["video"].to(device)
            recon = model(inputs)
            error_map = reconstruction_error_map(inputs, recon)  # [b,t,h,w]

            scheme_scores = {name: fn(error_map).detach().cpu() for name, fn in SCHEMES.items()}
            frame_labels = batch["frame_labels"]
            seqs = batch["sequence_name"]
            starts = batch["start_frame"]

            num_clips, num_frames = scheme_scores["mean"].shape
            for c in range(num_clips):
                seq = seqs[c]
                start = int(starts[c])
                for t in range(num_frames):
                    idx = start + t
                    for name in SCHEMES:
                        e = accum[seq][name][idx]
                        e[0] += float(scheme_scores[name][c, t])
                        e[1] += 1.0
                    lab = int(frame_labels[c, t])
                    labels[seq][idx] = max(labels[seq].get(idx, 0), lab)

    # ---- aggregate to global + per-sequence AUROC per scheme ----
    # We report three views because per-sequence min-max normalization is
    # *harmful* on Ped2: several test clips are entirely anomalous or entirely
    # normal, so min-max fabricates a full 0-1 range with no class contrast.
    #   raw_global      : pool un-normalized scores, single AUROC (most honest/comparable)
    #   norm_global     : pool per-sequence min-max scores (the broken protocol)
    #   mean_per_seq    : mean AUROC over sequences that contain both classes
    print("\n=== Frame AUROC by scoring scheme ===")
    print(f"{'scheme':12s} {'raw_global':>12s} {'norm_global':>12s} {'mean_per_seq':>13s}")
    raw_global_auroc: dict[str, float | None] = {}
    per_seq_rows: dict[str, dict[str, float | None]] = defaultdict(dict)

    for name in SCHEMES:
        raw_scores: list[float] = []
        norm_scores: list[float] = []
        all_labels: list[int] = []
        seq_aurocs: list[float] = []
        for seq in sorted(accum):
            idxs = sorted(accum[seq][name])
            raw = np.array([accum[seq][name][i][0] / accum[seq][name][i][1] for i in idxs], dtype=np.float32)
            norm = per_sequence_minmax(raw)
            lab = [labels[seq][i] for i in idxs]
            raw_scores.extend(raw.tolist())
            norm_scores.extend(norm.tolist())
            all_labels.extend(lab)
            seq_auroc = binary_auroc(raw.tolist(), lab)
            per_seq_rows[seq][name] = seq_auroc
            if seq_auroc is not None:
                seq_aurocs.append(seq_auroc)
        raw_global_auroc[name] = binary_auroc(raw_scores, all_labels)
        norm_global = binary_auroc(norm_scores, all_labels)
        mean_seq = float(np.mean(seq_aurocs)) if seq_aurocs else None
        print(f"{name:12s} {fmt(raw_global_auroc[name]):>12s} {fmt(norm_global):>12s} {fmt(mean_seq):>13s}")

    best_scheme = max(
        (k for k in SCHEMES if raw_global_auroc[k] is not None),
        key=lambda k: raw_global_auroc[k],
    )
    print(f"\nBest scheme (raw_global): {best_scheme}  (AUROC {fmt(raw_global_auroc[best_scheme])})")

    print("\n=== Per-sequence AUROC (best scheme + mean for comparison) ===")
    print(f"{'sequence':10s} {'#anom':>6s} {'#norm':>6s} {'mean':>8s} {best_scheme:>10s}")
    for seq in sorted(accum):
        labs = list(labels[seq].values())
        n_anom = sum(labs)
        n_norm = len(labs) - n_anom
        print(
            f"{seq:10s} {n_anom:6d} {n_norm:6d} "
            f"{fmt(per_seq_rows[seq]['mean']):>8s} {fmt(per_seq_rows[seq][best_scheme]):>10s}"
        )

    plot_timelines(accum, labels, best_scheme, output_dir)
    print(f"\nSaved timeline plot to: {(output_dir / 'score_timelines.png').resolve()}")


def plot_timelines(accum, labels, scheme, output_dir: Path) -> None:
    seqs = sorted(accum)
    cols = 3
    rows = (len(seqs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.4 * rows), squeeze=False)

    for ax_i, seq in enumerate(seqs):
        ax = axes[ax_i // cols][ax_i % cols]
        idxs = sorted(accum[seq][scheme])
        raw = np.array([accum[seq][scheme][i][0] / accum[seq][scheme][i][1] for i in idxs], dtype=np.float32)
        norm = per_sequence_minmax(raw)
        lab = np.array([labels[seq][i] for i in idxs])

        ax.plot(idxs, norm, color="tab:blue", linewidth=1.0)
        # shade anomalous frames
        in_run = False
        run_start = 0
        for j, (i, l) in enumerate(zip(idxs, lab)):
            if l and not in_run:
                in_run, run_start = True, i
            elif not l and in_run:
                ax.axvspan(run_start, idxs[j - 1], color="tab:red", alpha=0.18)
                in_run = False
        if in_run:
            ax.axvspan(run_start, idxs[-1], color="tab:red", alpha=0.18)

        ax.set_title(seq, fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=7)

    for k in range(len(seqs), rows * cols):
        axes[k // cols][k % cols].axis("off")

    fig.suptitle(f"Ped2 per-sequence anomaly score ({scheme}) — red = ground-truth anomaly", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_dir / "score_timelines.png", dpi=130)
    plt.close(fig)


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    main()
