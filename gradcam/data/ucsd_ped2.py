from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


Split = Literal["train", "test"]
ImageSize = tuple[int, int] | None

_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
_NEAREST = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST


@dataclass(frozen=True)
class ClipRecord:
    sequence_name: str
    frame_paths: tuple[Path, ...]
    mask_paths: tuple[Path | None, ...] | None
    start_frame: int
    end_frame: int


def frame_index_key(stem: str) -> int:
    """Map a frame/mask filename stem to its integer frame number.

    UCSD Ped2 is inconsistent: frames are '001.tif' while some ground-truth
    masks are '001.bmp' and others 'frame001.bmp'. Matching on the trailing
    digits makes mask lookup robust to that prefix mismatch (the bug that
    silently labeled whole anomalous sequences as normal)."""
    digits = re.findall(r"\d+", stem)
    if not digits:
        raise ValueError(f"Could not parse a frame number from stem {stem!r}.")
    return int(digits[-1])


def resolve_ped2_root(root: str | Path) -> Path:
    root_path = Path(root)
    candidates = (
        root_path,
        root_path / "UCSDped2",
        root_path / "UCSD_Anomaly_Dataset.v1p2" / "UCSDped2",
    )

    for candidate in candidates:
        if (candidate / "Train").is_dir() and (candidate / "Test").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate UCSD Ped2. Expected either a folder containing "
        "'Train'/'Test', 'UCSDped2', or 'UCSD_Anomaly_Dataset.v1p2/UCSDped2'."
    )


class UCSDPed2ClipDataset(Dataset[dict[str, Tensor | int | str]]):
    """Sliding-window clips from the UCSD Ped2 surveillance benchmark."""

    def __init__(
        self,
        root: str | Path,
        split: Split = "train",
        clip_length: int = 16,
        stride: int = 4,
        image_size: ImageSize = (160, 240),
        channels: int = 3,
        sequence_name: str | None = None,
    ) -> None:
        if clip_length <= 0:
            raise ValueError("clip_length must be positive.")
        if stride <= 0:
            raise ValueError("stride must be positive.")
        if channels not in (1, 3):
            raise ValueError("channels must be 1 or 3.")
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'.")

        self.root = resolve_ped2_root(root)
        self.split = split
        self.clip_length = clip_length
        self.stride = stride
        self.image_size = image_size
        self.channels = channels
        self.sequence_name = sequence_name
        self.records = self._build_index()

        if not self.records:
            raise ValueError(
                f"No clips found for split='{split}' in '{self.root}'. "
                f"Check clip_length={clip_length} and sequence_name={sequence_name!r}."
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor | int | str]:
        record = self.records[index]
        video = self._load_frames(record.frame_paths)
        masks = self._load_masks(
            record.mask_paths,
            frame_size=(int(video.shape[-2]), int(video.shape[-1])),
        )
        frame_labels = masks.flatten(1).amax(dim=1).gt(0).to(dtype=torch.long)
        clip_label = int(frame_labels.max().item())

        return {
            "video": video,
            "label": torch.tensor(clip_label, dtype=torch.long),
            "frame_labels": frame_labels,
            "masks": masks,
            "sequence_name": record.sequence_name,
            "start_frame": record.start_frame,
            "end_frame": record.end_frame,
        }

    @property
    def sequence_names(self) -> list[str]:
        return sorted({record.sequence_name for record in self.records})

    def summary(self) -> dict[str, int]:
        total_clips = len(self.records)
        anomalous_clips = 0

        if self.split == "test":
            for record in self.records:
                masks = self._load_masks(record.mask_paths, frame_size=self.frame_size)
                if int(masks.max().item()) > 0:
                    anomalous_clips += 1

        return {
            "num_sequences": len(self.sequence_names),
            "num_clips": total_clips,
            "anomalous_clips": anomalous_clips,
        }

    @property
    def frame_size(self) -> tuple[int, int]:
        if self.image_size is not None:
            return self.image_size

        first_frame = self.records[0].frame_paths[0]
        image = Image.open(first_frame).convert("L")
        return image.height, image.width

    def _build_index(self) -> list[ClipRecord]:
        split_dir = self.root / ("Train" if self.split == "train" else "Test")
        sequence_dirs = [
            path
            for path in sorted(split_dir.iterdir())
            if path.is_dir() and not path.name.endswith("_gt")
        ]

        records: list[ClipRecord] = []
        for sequence_dir in sequence_dirs:
            if self.sequence_name and sequence_dir.name != self.sequence_name:
                continue

            frame_paths = tuple(sorted(sequence_dir.glob("*.tif")))
            if len(frame_paths) < self.clip_length:
                continue

            mask_lookup = self._mask_lookup(split_dir, sequence_dir.name)
            max_start = len(frame_paths) - self.clip_length
            start_offsets = list(range(0, max_start + 1, self.stride))
            if start_offsets[-1] != max_start:
                start_offsets.append(max_start)

            for start_offset in start_offsets:
                clip_frames = frame_paths[start_offset : start_offset + self.clip_length]
                clip_masks = None
                if mask_lookup is not None:
                    clip_masks = tuple(
                        mask_lookup.get(frame_index_key(frame_path.stem)) for frame_path in clip_frames
                    )

                records.append(
                    ClipRecord(
                        sequence_name=sequence_dir.name,
                        frame_paths=clip_frames,
                        mask_paths=clip_masks,
                        start_frame=start_offset + 1,
                        end_frame=start_offset + self.clip_length,
                    )
                )

        return records

    def _mask_lookup(self, split_dir: Path, sequence_name: str) -> dict[int, Path] | None:
        if self.split != "test":
            return None

        mask_dir = split_dir / f"{sequence_name}_gt"
        if not mask_dir.is_dir():
            return None

        return {frame_index_key(path.stem): path for path in sorted(mask_dir.glob("*.bmp"))}

    def _load_frames(self, frame_paths: tuple[Path, ...]) -> Tensor:
        frames = [self._load_frame(frame_path) for frame_path in frame_paths]
        return torch.stack(frames, dim=1)

    def _load_frame(self, frame_path: Path) -> Tensor:
        image = Image.open(frame_path).convert("L")
        if self.image_size is not None:
            height, width = self.image_size
            image = image.resize((width, height), resample=_BILINEAR)

        array = np.asarray(image, dtype=np.float32) / 255.0
        frame = torch.from_numpy(array).unsqueeze(0)
        if self.channels == 3:
            frame = frame.repeat(3, 1, 1)
        return frame

    def _load_masks(
        self,
        mask_paths: tuple[Path | None, ...] | None,
        frame_size: tuple[int, int],
    ) -> Tensor:
        height, width = frame_size
        if mask_paths is None:
            return torch.zeros((self.clip_length, height, width), dtype=torch.float32)

        masks = []
        for mask_path in mask_paths:
            if mask_path is None:
                masks.append(torch.zeros((height, width), dtype=torch.float32))
                continue

            image = Image.open(mask_path).convert("L")
            if self.image_size is not None:
                image = image.resize((width, height), resample=_NEAREST)

            array = np.asarray(image, dtype=np.float32)
            masks.append(torch.from_numpy((array > 0).astype(np.float32)))

        return torch.stack(masks, dim=0)
