from __future__ import annotations

from typing import Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from core.hooks import ActivationsAndGradients
except ImportError:
    from .hooks import ActivationsAndGradients


TargetClass = Union[int, Sequence[int], Tensor, None]
TargetLayer = Union[str, nn.Module]


def resolve_target_layer(model: nn.Module, target_layer: TargetLayer) -> nn.Module:
    if isinstance(target_layer, nn.Module):
        return target_layer

    modules = dict(model.named_modules())
    if target_layer not in modules:
        available = [name for name in modules.keys() if name]
        preview = ", ".join(available[-10:]) if available else "<root module only>"
        raise ValueError(
            f"Could not find layer '{target_layer}'. "
            f"Example available layers: {preview}"
        )

    return modules[target_layer]


class GradCAM:
    """Paper-faithful Grad-CAM for CNN classifiers.

    Computes:
        alpha_k^c = mean_ij(dy^c / dA_ij^k)
        L_Grad-CAM^c = ReLU(sum_k alpha_k^c * A^k)
    """

    def __init__(self, model: nn.Module, target_layer: TargetLayer) -> None:
        self.model = model
        self.target_layer = resolve_target_layer(model, target_layer)
        self.hooks = ActivationsAndGradients(self.target_layer)

    def __call__(
        self,
        input_tensor: Tensor,
        target_class: TargetClass = None,
        retain_graph: bool = False,
        upsample: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if input_tensor.ndim != 4:
            raise ValueError("input_tensor must have shape [batch, channels, height, width].")

        device = self._model_device()
        input_tensor = input_tensor.to(device)

        self.hooks.clear()
        logits = self.model(input_tensor)
        logits = self._unwrap_output(logits)

        if logits.ndim != 2:
            raise ValueError(
                "Grad-CAM expects the model output to have shape [batch, num_classes]."
            )

        class_indices = self._resolve_target_class(logits, target_class)
        selected_scores = logits.gather(1, class_indices.unsqueeze(1)).sum()

        self.model.zero_grad(set_to_none=True)
        selected_scores.backward(retain_graph=retain_graph)

        activations = self.hooks.activations
        gradients = self.hooks.gradients
        if activations is None or gradients is None:
            raise RuntimeError(
                "Failed to capture activations or gradients. "
                "Make sure the target layer participates in the forward pass "
                "and that gradients are enabled."
            )

        if activations.ndim != 4 or gradients.ndim != 4:
            raise ValueError("Grad-CAM requires a convolutional layer with 4D activations.")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))

        if upsample:
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        cam = self._normalize(cam)
        return cam.squeeze(1).detach(), class_indices.detach(), logits.detach()

    def close(self) -> None:
        self.hooks.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _model_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @staticmethod
    def _unwrap_output(output: Tensor | Sequence[Tensor]) -> Tensor:
        if torch.is_tensor(output):
            return output

        if isinstance(output, (list, tuple)) and len(output) == 1 and torch.is_tensor(output[0]):
            return output[0]

        raise TypeError(
            "Grad-CAM only supports models that return a logits tensor or a "
            "single-element tuple/list containing that tensor."
        )

    @staticmethod
    def _resolve_target_class(logits: Tensor, target_class: TargetClass) -> Tensor:
        batch_size = logits.shape[0]
        device = logits.device

        if target_class is None:
            return logits.argmax(dim=1)

        if isinstance(target_class, int):
            return torch.full((batch_size,), target_class, dtype=torch.long, device=device)

        if torch.is_tensor(target_class):
            target_class = target_class.to(device=device, dtype=torch.long).flatten()
        else:
            target_class = torch.tensor(list(target_class), dtype=torch.long, device=device)

        if target_class.numel() == 1 and batch_size > 1:
            target_class = target_class.repeat(batch_size)

        if target_class.numel() != batch_size:
            raise ValueError(
                f"Expected {batch_size} target classes, but received {target_class.numel()}."
            )

        return target_class

    @staticmethod
    def _normalize(cam: Tensor) -> Tensor:
        original_shape = cam.shape
        batch_size = original_shape[0]
        cam = cam.reshape(batch_size, -1)

        cam_min = cam.min(dim=1, keepdim=True).values
        cam_max = cam.max(dim=1, keepdim=True).values
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.reshape(*original_shape)
