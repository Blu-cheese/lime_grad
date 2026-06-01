from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from torch import Tensor


def reconstruction_error_map(inputs: Tensor, reconstructions: Tensor) -> Tensor:
    if inputs.shape != reconstructions.shape:
        raise ValueError("inputs and reconstructions must have the same shape.")
    return (inputs - reconstructions).pow(2).mean(dim=1)


def frame_anomaly_scores(error_map: Tensor) -> Tensor:
    if error_map.ndim != 4:
        raise ValueError("error_map must have shape [batch, time, height, width].")
    return error_map.mean(dim=(2, 3))


def clip_anomaly_scores(frame_scores: Tensor, topk_ratio: float = 0.25) -> Tensor:
    if frame_scores.ndim != 2:
        raise ValueError("frame_scores must have shape [batch, time].")
    if not 0.0 < topk_ratio <= 1.0:
        raise ValueError("topk_ratio must be in (0, 1].")

    num_frames = frame_scores.shape[1]
    topk = max(1, int(round(num_frames * topk_ratio)))
    top_scores, _ = torch.topk(frame_scores, k=topk, dim=1)
    return top_scores.mean(dim=1)


def threshold_from_normal_scores(scores: Iterable[float], num_stds: float = 3.0) -> float:
    array = np.asarray(list(scores), dtype=np.float32)
    if array.size == 0:
        raise ValueError("At least one normal score is required to compute a threshold.")
    mean = float(array.mean())
    std = float(array.std())
    return mean + num_stds * std


def binary_auroc(scores: Iterable[float], labels: Iterable[int]) -> float | None:
    score_array = np.asarray(list(scores), dtype=np.float32)
    label_array = np.asarray(list(labels), dtype=np.int64)
    positives = score_array[label_array == 1]
    negatives = score_array[label_array == 0]

    if positives.size == 0 or negatives.size == 0:
        return None

    comparisons = (positives[:, None] > negatives[None, :]).mean()
    ties = (positives[:, None] == negatives[None, :]).mean()
    return float(comparisons + 0.5 * ties)
