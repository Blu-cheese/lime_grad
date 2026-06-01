from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from PIL import Image


_LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


def build_window_starts(num_frames: int, clip_length: int, stride: int) -> list[int]:
    if clip_length <= 0:
        raise ValueError("clip_length must be positive.")
    if stride <= 0:
        raise ValueError("stride must be positive.")
    if num_frames < clip_length:
        raise ValueError(
            f"Need at least {clip_length} frames to form one clip, but received {num_frames}."
        )

    max_start = num_frames - clip_length
    starts = list(range(0, max_start + 1, stride))
    if starts[-1] != max_start:
        starts.append(max_start)
    return starts


def resize_preserving_aspect(image: Image.Image, max_side: int | None) -> Image.Image:
    if max_side is None or max(image.size) <= max_side:
        return image

    width, height = image.size
    if width >= height:
        new_width = max_side
        new_height = int(round(height * max_side / width))
    else:
        new_height = max_side
        new_width = int(round(width * max_side / height))

    return image.resize((new_width, new_height), resample=_LANCZOS)


def read_video_frames(
    video_path: str | Path,
    *,
    frame_step: int = 1,
    max_frames: int | None = None,
    max_side: int | None = 960,
) -> tuple[list[Image.Image], float]:
    if frame_step <= 0:
        raise ValueError("frame_step must be positive.")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    container = av.open(str(path))
    stream = container.streams.video[0]
    if stream.average_rate is not None:
        fps = float(stream.average_rate)
    elif stream.base_rate is not None:
        fps = float(stream.base_rate)
    else:
        fps = 10.0

    frames: list[Image.Image] = []
    kept_index = 0
    for decoded_index, frame in enumerate(container.decode(video=0)):
        if decoded_index % frame_step != 0:
            continue

        image = Image.fromarray(frame.to_ndarray(format="rgb24"))
        frames.append(resize_preserving_aspect(image, max_side=max_side))
        kept_index += 1
        if max_frames is not None and kept_index >= max_frames:
            break

    container.close()
    if not frames:
        raise ValueError(f"No frames were decoded from {path}.")

    return frames, fps / frame_step


def write_video_frames(
    frames: list[np.ndarray],
    output_path: str | Path,
    *,
    fps: float,
) -> Path:
    if not frames:
        raise ValueError("At least one frame is required to write a video.")
    if fps <= 0:
        raise ValueError("fps must be positive.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    first_frame = frames[0]
    if first_frame.ndim != 3 or first_frame.shape[2] != 3:
        raise ValueError("Expected RGB frames with shape [height, width, 3].")

    height, width = int(first_frame.shape[0]), int(first_frame.shape[1])
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=max(1, int(round(fps))))
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"

    for frame_array in frames:
        if frame_array.shape[:2] != (height, width):
            raise ValueError("All frames must share the same resolution.")

        video_frame = av.VideoFrame.from_ndarray(frame_array, format="rgb24")
        for packet in stream.encode(video_frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)

    container.close()
    return path
