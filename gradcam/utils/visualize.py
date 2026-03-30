from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(image_path: Union[str, Path]) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def preprocess_image(
    image_path: Union[str, Path],
    image_size: int = 224,
) -> tuple[Image.Image, torch.Tensor]:
    image = load_image(image_path)
    resize_size = int(round(image_size * 256 / 224))

    spatial_transform = transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
        ]
    )
    tensor_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    processed_image = spatial_transform(image)
    input_tensor = tensor_transform(processed_image).unsqueeze(0)
    return processed_image, input_tensor


def overlay_heatmap(
    image: Image.Image,
    cam_map: Union[np.ndarray, torch.Tensor],
    alpha: float = 0.4,
    colormap: str = "jet",
) -> Image.Image:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    cam_array = _to_numpy(cam_map)
    if cam_array.ndim != 2:
        raise ValueError("cam_map must be 2D after squeezing.")

    cam_array = np.clip(cam_array, 0.0, 1.0)
    if image.size != (cam_array.shape[1], cam_array.shape[0]):
        cam_array = np.asarray(
            Image.fromarray((cam_array * 255).astype(np.uint8), mode="L").resize(
                image.size,
                resample=Image.BILINEAR,
            ),
            dtype=np.float32,
        ) / 255.0

    heatmap = cm.get_cmap(colormap)(cam_array)[..., :3]
    image_array = np.asarray(image, dtype=np.float32) / 255.0

    overlay = (1.0 - alpha) * image_array + alpha * heatmap
    overlay = np.clip(overlay, 0.0, 1.0)
    return Image.fromarray((overlay * 255).astype(np.uint8))


def save_overlay(
    image: Image.Image,
    cam_map: Union[np.ndarray, torch.Tensor],
    output_path: Union[str, Path],
    alpha: float = 0.4,
    colormap: str = "jet",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_heatmap(image, cam_map, alpha=alpha, colormap=colormap).save(output_path)
    return output_path


def _to_numpy(cam_map: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    if torch.is_tensor(cam_map):
        cam_map = cam_map.detach().cpu().numpy()

    cam_map = np.asarray(cam_map, dtype=np.float32)
    return np.squeeze(cam_map)

