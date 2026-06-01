from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Subset

try:
    from data.ucsd_ped2 import UCSDPed2ClipDataset
    from models.ped2_autoencoder import Ped2ConvAutoencoder
    from utils.anomaly import (
        binary_auroc,
        clip_anomaly_scores,
        frame_anomaly_scores,
        reconstruction_error_map,
        threshold_from_normal_scores,
    )
except ImportError:
    from .data.ucsd_ped2 import UCSDPed2ClipDataset
    from .models.ped2_autoencoder import Ped2ConvAutoencoder
    from .utils.anomaly import (
        binary_auroc,
        clip_anomaly_scores,
        frame_anomaly_scores,
        reconstruction_error_map,
        threshold_from_normal_scores,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a normal-only Ped2 autoencoder baseline for surveillance anomaly detection."
    )
    parser.add_argument("--dataset-root", default="data", help="Path to UCSD Ped2 or its parent.")
    parser.add_argument("--output-dir", default="runs/ped2_autoencoder", help="Directory for checkpoints and metrics.")
    parser.add_argument("--clip-length", type=int, default=8, help="Number of frames per training clip.")
    parser.add_argument("--stride", type=int, default=4, help="Sliding-window stride for train/test clips.")
    parser.add_argument(
        "--image-size",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
        default=(96, 160),
        help="Resize frames before training.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=6, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Adam weight decay.")
    parser.add_argument("--val-sequences", type=int, default=4, help="How many normal train sequences to hold out for validation.")
    parser.add_argument("--base-channels", type=int, default=16, help="Width multiplier for the autoencoder.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--device", default=None, help="Torch device override such as cpu, cuda, or mps.")
    parser.add_argument("--topk-ratio", type=float, default=0.25, help="Top-k frame fraction used for clip scores.")
    parser.add_argument("--limit-train-clips", type=int, default=None, help="Optional cap for quick smoke runs.")
    parser.add_argument("--limit-val-clips", type=int, default=None, help="Optional cap for quick smoke runs.")
    parser.add_argument("--limit-test-clips", type=int, default=None, help="Optional cap for quick smoke runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_size = tuple(args.image_size)
    device = select_device(args.device)

    train_dataset = UCSDPed2ClipDataset(
        root=args.dataset_root,
        split="train",
        clip_length=args.clip_length,
        stride=args.stride,
        image_size=image_size,
        channels=1,
    )
    test_dataset = UCSDPed2ClipDataset(
        root=args.dataset_root,
        split="test",
        clip_length=args.clip_length,
        stride=args.stride,
        image_size=image_size,
        channels=1,
    )

    train_subset, val_subset, train_sequences, val_sequences = split_train_val_subsets(
        dataset=train_dataset,
        val_sequences=args.val_sequences,
        limit_train_clips=args.limit_train_clips,
        limit_val_clips=args.limit_val_clips,
    )
    test_subset = maybe_limit_subset(
        Subset(test_dataset, list(range(len(test_dataset)))),
        limit=args.limit_test_clips,
    )

    train_loader = build_loader(train_subset, args.batch_size, args.num_workers, shuffle=True)
    val_loader = build_loader(val_subset, args.batch_size, args.num_workers, shuffle=False)
    test_loader = build_loader(test_subset, args.batch_size, args.num_workers, shuffle=False)

    model = Ped2ConvAutoencoder(in_channels=1, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_checkpoint_path = output_dir / "best_autoencoder.pt"
    training_start = time.time()

    print(f"Device: {device}")
    print(f"Train sequences: {', '.join(train_sequences)}")
    print(f"Validation sequences: {', '.join(val_sequences)}")
    print(f"Train clips: {len(train_subset)}")
    print(f"Validation clips: {len(val_subset)}")
    print(f"Test clips: {len(test_subset)}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_clip_scores = evaluate_normal_loader(model, val_loader, device, args.topk_ratio)
        threshold = threshold_from_normal_scores(val_clip_scores)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "threshold": threshold,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | threshold={threshold:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=best_checkpoint_path,
                model=model,
                args=args,
                threshold=threshold,
                train_sequences=train_sequences,
                val_sequences=val_sequences,
                best_val_loss=best_val_loss,
            )

    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    eval_metrics = evaluate_test_loader(
        model=model,
        loader=test_loader,
        device=device,
        threshold=float(checkpoint["threshold"]),
        topk_ratio=args.topk_ratio,
    )
    elapsed = time.time() - training_start

    history_path = output_dir / "history.json"
    metrics_path = output_dir / "metrics.json"
    history_path.write_text(json.dumps(history, indent=2))

    full_metrics = {
        "device": str(device),
        "elapsed_seconds": round(elapsed, 2),
        "train_sequences": train_sequences,
        "val_sequences": val_sequences,
        "train_clips": len(train_subset),
        "val_clips": len(val_subset),
        "test_clips": len(test_subset),
        **eval_metrics,
    }
    metrics_path.write_text(json.dumps(full_metrics, indent=2))

    print(f"Best checkpoint: {best_checkpoint_path.resolve()}")
    print(f"History saved to: {history_path.resolve()}")
    print(f"Metrics saved to: {metrics_path.resolve()}")
    print(f"Frame AUROC: {format_metric(eval_metrics['frame_auroc'])}")
    print(f"Clip AUROC: {format_metric(eval_metrics['clip_auroc'])}")
    print(f"Clip accuracy @ threshold: {eval_metrics['clip_accuracy']:.4f}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_train_val_subsets(
    dataset: UCSDPed2ClipDataset,
    val_sequences: int,
    limit_train_clips: int | None,
    limit_val_clips: int | None,
) -> tuple[Subset, Subset, list[str], list[str]]:
    sequence_names = dataset.sequence_names
    if not 0 < val_sequences < len(sequence_names):
        raise ValueError("val_sequences must be between 1 and the number of train sequences - 1.")

    val_sequence_names = sequence_names[-val_sequences:]
    train_sequence_names = sequence_names[:-val_sequences]

    train_indices = [
        index
        for index, record in enumerate(dataset.records)
        if record.sequence_name in train_sequence_names
    ]
    val_indices = [
        index
        for index, record in enumerate(dataset.records)
        if record.sequence_name in val_sequence_names
    ]

    train_subset = maybe_limit_subset(Subset(dataset, train_indices), limit=limit_train_clips)
    val_subset = maybe_limit_subset(Subset(dataset, val_indices), limit=limit_val_clips)
    return train_subset, val_subset, train_sequence_names, val_sequence_names


def maybe_limit_subset(subset: Subset, limit: int | None) -> Subset:
    if limit is None or limit >= len(subset):
        return subset
    return Subset(subset.dataset, list(subset.indices[:limit]))


def build_loader(
    dataset: Subset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def train_one_epoch(
    model: Ped2ConvAutoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        inputs = batch["video"].to(device)
        reconstructions = model(inputs)
        loss = F.mse_loss(reconstructions, inputs)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = int(inputs.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def evaluate_normal_loader(
    model: Ped2ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
    topk_ratio: float,
) -> tuple[float, list[float]]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    clip_scores: list[float] = []

    with torch.no_grad():
        for batch in loader:
            inputs = batch["video"].to(device)
            reconstructions = model(inputs)
            loss = F.mse_loss(reconstructions, inputs)

            error_map = reconstruction_error_map(inputs, reconstructions)
            frame_scores = frame_anomaly_scores(error_map)
            batch_clip_scores = clip_anomaly_scores(frame_scores, topk_ratio=topk_ratio)

            batch_size = int(inputs.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size
            clip_scores.extend(batch_clip_scores.detach().cpu().tolist())

    return total_loss / max(total_examples, 1), clip_scores


def evaluate_test_loader(
    model: Ped2ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    topk_ratio: float,
) -> dict[str, float | None]:
    """Standard UCSD Ped2 protocol: per-frame scores, overlap-averaged, then
    min-max normalized per sequence before pooling for frame-level AUROC."""
    model.eval()

    # sequence -> {absolute_frame_index: [score_sum, count, label]}
    frame_accum: dict[str, dict[int, list[float]]] = defaultdict(dict)
    clip_scores_all: list[float] = []
    clip_labels_all: list[int] = []

    with torch.no_grad():
        for batch in loader:
            inputs = batch["video"].to(device)
            reconstructions = model(inputs)
            error_map = reconstruction_error_map(inputs, reconstructions)
            frame_scores = frame_anomaly_scores(error_map).detach().cpu()
            clip_scores = clip_anomaly_scores(frame_scores, topk_ratio=topk_ratio)

            frame_labels = batch["frame_labels"]
            sequence_names = batch["sequence_name"]
            start_frames = batch["start_frame"]

            num_clips, num_frames = frame_scores.shape
            for clip_idx in range(num_clips):
                sequence = sequence_names[clip_idx]
                start = int(start_frames[clip_idx])
                per_frame = frame_accum[sequence]
                for time_idx in range(num_frames):
                    absolute_index = start + time_idx
                    score = float(frame_scores[clip_idx, time_idx])
                    label = int(frame_labels[clip_idx, time_idx])
                    if absolute_index not in per_frame:
                        per_frame[absolute_index] = [0.0, 0.0, 0.0]
                    entry = per_frame[absolute_index]
                    entry[0] += score
                    entry[1] += 1.0
                    entry[2] = max(entry[2], float(label))

            clip_scores_all.extend(clip_scores.tolist())
            clip_labels_all.extend(batch["label"].tolist())

    frame_scores_norm: list[float] = []
    frame_labels_flat: list[int] = []
    for per_frame in frame_accum.values():
        indices = sorted(per_frame)
        scores = np.array([per_frame[i][0] / per_frame[i][1] for i in indices], dtype=np.float32)
        labels = [int(per_frame[i][2]) for i in indices]
        score_min, score_max = float(scores.min()), float(scores.max())
        if score_max > score_min:
            scores = (scores - score_min) / (score_max - score_min)
        else:
            scores = np.zeros_like(scores)
        frame_scores_norm.extend(scores.tolist())
        frame_labels_flat.extend(labels)

    predictions = [1 if score >= threshold else 0 for score in clip_scores_all]
    correct = sum(int(pred == label) for pred, label in zip(predictions, clip_labels_all))
    clip_accuracy = correct / max(len(clip_labels_all), 1)

    return {
        "threshold": threshold,
        "frame_auroc": binary_auroc(frame_scores_norm, frame_labels_flat),
        "clip_auroc": binary_auroc(clip_scores_all, clip_labels_all),
        "clip_accuracy": clip_accuracy,
    }


def save_checkpoint(
    path: Path,
    model: Ped2ConvAutoencoder,
    args: argparse.Namespace,
    threshold: float,
    train_sequences: list[str],
    val_sequences: list[str],
    best_val_loss: float,
) -> None:
    checkpoint = {
        "model_state": model.state_dict(),
        "threshold": threshold,
        "best_val_loss": best_val_loss,
        "config": {
            "clip_length": args.clip_length,
            "stride": args.stride,
            "image_size": list(args.image_size),
            "base_channels": args.base_channels,
            "dataset_root": args.dataset_root,
            "topk_ratio": args.topk_ratio,
        },
        "train_sequences": train_sequences,
        "val_sequences": val_sequences,
    }
    torch.save(checkpoint, path)


def format_metric(metric: float | None) -> str:
    return "n/a" if metric is None else f"{metric:.4f}"


if __name__ == "__main__":
    main()
