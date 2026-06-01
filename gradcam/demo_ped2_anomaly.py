from __future__ import annotations

import argparse
import os
from math import ceil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_MPL_CACHE_DIR = Path(".cache/matplotlib")
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_MPL_CACHE_DIR.parent.resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR.resolve()))

import matplotlib.pyplot as plt

try:
    from data.ucsd_ped2 import UCSDPed2ClipDataset
    from models.ped2_autoencoder import Ped2ConvAutoencoder
    from utils.anomaly import clip_anomaly_scores, frame_anomaly_scores, reconstruction_error_map
    from utils.visualize import overlay_heatmap
except ImportError:
    from .data.ucsd_ped2 import UCSDPed2ClipDataset
    from .models.ped2_autoencoder import Ped2ConvAutoencoder
    from .utils.anomaly import clip_anomaly_scores, frame_anomaly_scores, reconstruction_error_map
    from .utils.visualize import overlay_heatmap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Ped2 anomaly demo from a trained autoencoder checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--dataset-root", default=None, help="Optional dataset root override.")
    parser.add_argument("--sequence", required=True, help="Ped2 sequence such as Test001.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based frame where the window should start.")
    parser.add_argument("--split", choices=("test", "train"), default="test", help="Which Ped2 split to load.")
    parser.add_argument("--max-frames", type=int, default=6, help="Number of frames shown in the montage.")
    parser.add_argument("--output-dir", default="runs/ped2_demo", help="Directory for saved demo artifacts.")
    parser.add_argument("--device", default=None, help="Torch device override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    dataset_root = args.dataset_root or config["dataset_root"]
    image_size = tuple(config["image_size"])
    device = select_device(args.device)

    dataset = UCSDPed2ClipDataset(
        root=dataset_root,
        split=args.split,
        clip_length=int(config["clip_length"]),
        stride=int(config["stride"]),
        image_size=image_size,
        channels=1,
        sequence_name=args.sequence,
    )
    sample_index = select_clip_index(dataset, args.start_frame)
    sample = dataset[sample_index]

    model = Ped2ConvAutoencoder(in_channels=1, base_channels=int(config["base_channels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    inputs = sample["video"].unsqueeze(0).to(device)
    with torch.no_grad():
        reconstructions = model(inputs)
        error_map = reconstruction_error_map(inputs, reconstructions)
        frame_scores = frame_anomaly_scores(error_map)[0].cpu()
        clip_score = float(
            clip_anomaly_scores(
                frame_scores.unsqueeze(0),
                topk_ratio=float(config.get("topk_ratio", 0.25)),
            )[0].item()
        )

    threshold = float(checkpoint["threshold"])
    predicted_label = int(clip_score >= threshold)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    montage_path = output_dir / f"{args.sequence}_{sample['start_frame']:03d}_{sample['end_frame']:03d}_montage.jpg"
    plot_path = output_dir / f"{args.sequence}_{sample['start_frame']:03d}_{sample['end_frame']:03d}_scores.png"

    montage = render_montage(
        video=sample["video"],
        reconstructions=reconstructions[0].cpu(),
        error_map=error_map[0].cpu(),
        frame_labels=sample["frame_labels"],
        max_frames=args.max_frames,
        title=(
            f"{sample['sequence_name']} | frames {sample['start_frame']:03d}-{sample['end_frame']:03d} "
            f"| score={clip_score:.5f} | threshold={threshold:.5f} | pred={predicted_label}"
        ),
    )
    montage.save(montage_path)
    save_score_plot(
        frame_scores=frame_scores,
        frame_labels=sample["frame_labels"],
        threshold=threshold,
        start_frame=int(sample["start_frame"]),
        output_path=plot_path,
    )

    print(f"Checkpoint: {Path(args.checkpoint).resolve()}")
    print(f"Dataset root: {dataset.root}")
    print(f"Selected sequence: {sample['sequence_name']}")
    print(f"Window: {sample['start_frame']:03d}-{sample['end_frame']:03d}")
    print(f"Clip score: {clip_score:.6f}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Predicted anomaly: {predicted_label}")
    print(f"Ground-truth clip label: {int(sample['label'])}")
    print(f"Saved montage to: {montage_path.resolve()}")
    print(f"Saved score plot to: {plot_path.resolve()}")


def select_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_clip_index(dataset: UCSDPed2ClipDataset, start_frame: int) -> int:
    exact_match = None
    nearest_index = 0
    nearest_distance = float("inf")

    for index, record in enumerate(dataset.records):
        distance = abs(record.start_frame - start_frame)
        if record.start_frame == start_frame:
            exact_match = index
            break
        if distance < nearest_distance:
            nearest_index = index
            nearest_distance = distance

    return exact_match if exact_match is not None else nearest_index


def render_montage(
    video: torch.Tensor,
    reconstructions: torch.Tensor,
    error_map: torch.Tensor,
    frame_labels: torch.Tensor,
    max_frames: int,
    title: str,
) -> Image.Image:
    frame_indices = evenly_spaced_indices(video.shape[1], max_frames=max_frames)
    tiles = []
    for frame_index in frame_indices:
        original = tensor_to_pil(video[:, frame_index])
        reconstruction = tensor_to_pil(reconstructions[:, frame_index])
        heatmap = overlay_heatmap(original, normalize_map(error_map[frame_index]), alpha=0.45, colormap="inferno")

        tile = Image.new("RGB", (original.width * 3, original.height + 24), color=(22, 22, 22))
        draw = ImageDraw.Draw(tile)
        tile.paste(original, (0, 24))
        tile.paste(reconstruction, (original.width, 24))
        tile.paste(heatmap, (original.width * 2, 24))

        label_text = f"Frame {frame_index + 1:03d} | gt={int(frame_labels[frame_index].item())}"
        draw.text((8, 4), label_text, fill=(245, 245, 245))
        draw.text((8, original.height + 6), "Input", fill=(245, 245, 245))
        draw.text((original.width + 8, original.height + 6), "Reconstruction", fill=(245, 245, 245))
        draw.text((original.width * 2 + 8, original.height + 6), "Error heatmap", fill=(245, 245, 245))
        tiles.append(tile)

    width, tile_height = tiles[0].size
    columns = 1
    rows = ceil(len(tiles) / columns)
    title_height = 34
    canvas = Image.new("RGB", (width * columns, title_height + rows * tile_height), color=(14, 14, 14))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), title, fill=(245, 245, 245))

    for position, tile in enumerate(tiles):
        x = 0
        y = title_height + position * tile_height
        canvas.paste(tile, (x, y))

    return canvas


def evenly_spaced_indices(total_frames: int, max_frames: int) -> list[int]:
    if max_frames >= total_frames:
        return list(range(total_frames))
    indices = np.linspace(0, total_frames - 1, num=max_frames)
    return sorted({int(round(index)) for index in indices})


def normalize_map(error_map: torch.Tensor) -> np.ndarray:
    array = error_map.detach().cpu().numpy().astype(np.float32)
    array = array - array.min()
    denominator = array.max()
    if denominator > 0:
        array = array / denominator
    return array


def tensor_to_pil(frame: torch.Tensor) -> Image.Image:
    array = frame.detach().cpu().squeeze(0).numpy().astype(np.float32)
    array = np.clip(array * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(array, mode="L").convert("RGB")


def save_score_plot(
    frame_scores: torch.Tensor,
    frame_labels: torch.Tensor,
    threshold: float,
    start_frame: int,
    output_path: Path,
) -> None:
    indices = np.arange(start_frame, start_frame + len(frame_scores))
    plt.figure(figsize=(9, 4))
    plt.plot(indices, frame_scores.numpy(), marker="o", linewidth=1.8, label="Frame anomaly score")
    plt.axhline(threshold, color="tab:red", linestyle="--", linewidth=1.2, label="Clip threshold")

    anomaly_indices = indices[frame_labels.numpy().astype(bool)]
    if anomaly_indices.size > 0:
        ymin, ymax = plt.ylim()
        plt.vlines(anomaly_indices, ymin=ymin, ymax=ymax, colors="gold", alpha=0.2, linewidth=4)

    plt.title("Ped2 anomaly scores over the selected window")
    plt.xlabel("Frame number")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
