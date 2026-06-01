from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    from data.ucsd_ped2 import UCSDPed2ClipDataset
except ImportError:
    from .data.ucsd_ped2 import UCSDPed2ClipDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview UCSD Ped2 surveillance clips.")
    parser.add_argument(
        "--dataset-root",
        default="data",
        help="Path to UCSD Ped2 or its parent directory.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="test",
        help="Dataset split to inspect.",
    )
    parser.add_argument(
        "--sequence",
        default=None,
        help="Specific sequence such as Test001 or Train001.",
    )
    parser.add_argument(
        "--clip-length",
        type=int,
        default=16,
        help="Number of consecutive frames per clip.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=8,
        help="Sliding-window stride used to build clips.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=1,
        help="1-based start frame for the previewed clip.",
    )
    parser.add_argument(
        "--image-size",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
        default=(160, 240),
        help="Resize frames before building the preview.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
        help="Maximum number of frames to show in the contact sheet.",
    )
    parser.add_argument(
        "--output",
        default="ped2_preview.jpg",
        help="Where to save the montage preview.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_size = tuple(args.image_size)
    dataset = UCSDPed2ClipDataset(
        root=args.dataset_root,
        split=args.split,
        clip_length=args.clip_length,
        stride=args.stride,
        image_size=image_size,
        sequence_name=args.sequence,
    )

    summary = dataset.summary()
    print(f"Dataset root: {dataset.root}")
    print(f"Split: {args.split}")
    print(f"Sequences: {summary['num_sequences']}")
    print(f"Clips: {summary['num_clips']}")
    if args.split == "test":
        print(f"Anomalous clips: {summary['anomalous_clips']}")

    sample_index = select_clip_index(dataset, args.start_frame)
    sample = dataset[sample_index]
    anomalous_frames = torch.nonzero(sample["frame_labels"], as_tuple=False).flatten().tolist()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    montage = render_montage(
        sample["video"],
        sample["masks"],
        max_frames=args.max_frames,
        title=(
            f"{sample['sequence_name']} | frames {sample['start_frame']:03d}-{sample['end_frame']:03d} "
            f"| clip_label={int(sample['label'])}"
        ),
    )
    montage.save(output_path)

    print(f"Selected sequence: {sample['sequence_name']}")
    print(f"Window: {sample['start_frame']:03d}-{sample['end_frame']:03d}")
    print(f"Clip label: {int(sample['label'])}")
    if anomalous_frames:
        frames = ", ".join(str(sample["start_frame"] + offset) for offset in anomalous_frames)
        print(f"Anomalous frames in window: {frames}")
    else:
        print("Anomalous frames in window: none")
    print(f"Saved montage to: {output_path.resolve()}")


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
    masks: torch.Tensor,
    max_frames: int,
    title: str,
) -> Image.Image:
    total_frames = int(video.shape[1])
    frame_indices = evenly_spaced_indices(total_frames, max_frames=max_frames)
    frames = [overlay_mask(video[:, index], masks[index]) for index in frame_indices]

    width, height = frames[0].size
    columns = min(4, len(frames))
    rows = ceil(len(frames) / columns)
    title_height = 34
    canvas = Image.new("RGB", (columns * width, title_height + rows * height), color=(18, 18, 18))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), title, fill=(240, 240, 240))

    for position, (frame_number, frame) in enumerate(zip(frame_indices, frames)):
        row, column = divmod(position, columns)
        x = column * width
        y = title_height + row * height
        canvas.paste(frame, (x, y))
        draw.text((x + 8, y + 8), f"Frame {frame_number + 1:03d}", fill=(255, 255, 255))

    return canvas


def evenly_spaced_indices(total_frames: int, max_frames: int) -> list[int]:
    if max_frames >= total_frames:
        return list(range(total_frames))

    indices = np.linspace(0, total_frames - 1, num=max_frames)
    return sorted({int(round(index)) for index in indices})


def overlay_mask(frame: torch.Tensor, mask: torch.Tensor) -> Image.Image:
    frame_array = frame.detach().cpu().permute(1, 2, 0).numpy()
    frame_array = np.clip(frame_array * 255.0, 0.0, 255.0).astype(np.uint8)
    mask_array = mask.detach().cpu().numpy() > 0

    overlay = frame_array.copy().astype(np.float32)
    overlay[..., 0] = np.where(mask_array, 255.0, overlay[..., 0])
    overlay[..., 1] = np.where(mask_array, overlay[..., 1] * 0.35, overlay[..., 1])
    overlay[..., 2] = np.where(mask_array, overlay[..., 2] * 0.35, overlay[..., 2])
    return Image.fromarray(np.clip(overlay, 0.0, 255.0).astype(np.uint8))


if __name__ == "__main__":
    main()
