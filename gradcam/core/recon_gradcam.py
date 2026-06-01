from __future__ import annotations

from typing import Callable, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from core.gradcam import resolve_target_layer
    from core.hooks import ActivationsAndGradients
except ImportError:
    from .gradcam import resolve_target_layer
    from .hooks import ActivationsAndGradients


TargetLayer = Union[str, nn.Module]
ScoreFn = Callable[[Tensor, Tensor], Tensor]


class ReconstructionGradCAM:
    """Grad-CAM for reconstruction-based anomaly detectors.

    Applies the standard Grad-CAM formula, but uses a scalar reconstruction
    score instead of a classifier logit as the target:

        score_b = score_fn(inputs, reconstructions)[b]
        alpha_k = mean_over_spatial(d score_b / d A^k)
        L_b = ReLU(sum_k alpha_k * A^k)

    Supports target layers that output 4D [B, C, H, W] or 5D [B, C, T, H, W]
    activations, so the same class works for image and 3D-conv autoencoders.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: TargetLayer,
        score_fn: ScoreFn | None = None,
    ) -> None:
        self.model = model
        self.target_layer = resolve_target_layer(model, target_layer)
        self.hooks = ActivationsAndGradients(self.target_layer)
        self.score_fn = score_fn if score_fn is not None else self._mean_squared_error

    def __call__(
        self,
        input_tensor: Tensor,
        upsample: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if input_tensor.ndim not in (4, 5):
            raise ValueError("input_tensor must be 4D [B,C,H,W] or 5D [B,C,T,H,W].")

        device = self._model_device()
        input_tensor = input_tensor.to(device).detach()

        self.hooks.clear()
        self.model.zero_grad(set_to_none=True)

        reconstructions = self.model(input_tensor)
        scores = self.score_fn(input_tensor, reconstructions)
        if scores.ndim != 1 or scores.shape[0] != input_tensor.shape[0]:
            raise ValueError(
                "score_fn must return a 1D tensor with one scalar per batch item."
            )

        scores.sum().backward()

        activations = self.hooks.activations
        gradients = self.hooks.gradients
        if activations is None or gradients is None:
            raise RuntimeError(
                "Failed to capture activations or gradients. "
                "Make sure the target layer participates in the forward pass."
            )
        if activations.shape != gradients.shape:
            raise RuntimeError(
                "Activation and gradient shapes do not match; "
                "the target layer may not produce a single tensor."
            )

        cam = self._compute_cam(activations, gradients)

        if upsample:
            cam = self._upsample(cam, input_tensor.shape)

        cam = self._normalize(cam.squeeze(1)).detach()
        self.model.zero_grad(set_to_none=True)
        return cam, reconstructions.detach(), scores.detach()

    def close(self) -> None:
        self.hooks.remove()

    def __enter__(self) -> "ReconstructionGradCAM":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    @staticmethod
    def _mean_squared_error(inputs: Tensor, reconstructions: Tensor) -> Tensor:
        if inputs.shape != reconstructions.shape:
            raise ValueError("inputs and reconstructions must have the same shape.")
        error = (inputs - reconstructions).pow(2)
        return error.flatten(start_dim=1).mean(dim=1)

    @staticmethod
    def _compute_cam(activations: Tensor, gradients: Tensor) -> Tensor:
        if activations.ndim == 5:
            weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
        elif activations.ndim == 4:
            weights = gradients.mean(dim=(2, 3), keepdim=True)
        else:
            raise ValueError("Target layer must produce 4D or 5D activations.")
        return torch.relu((weights * activations).sum(dim=1, keepdim=True))

    @staticmethod
    def _upsample(cam: Tensor, input_shape: torch.Size) -> Tensor:
        if cam.ndim == 5:
            return F.interpolate(
                cam,
                size=input_shape[-3:],
                mode="trilinear",
                align_corners=False,
            )
        return F.interpolate(
            cam,
            size=input_shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    @staticmethod
    def _normalize(cam: Tensor) -> Tensor:
        original_shape = cam.shape
        batch_size = original_shape[0]
        flat = cam.reshape(batch_size, -1)
        cam_min = flat.min(dim=1, keepdim=True).values
        cam_max = flat.max(dim=1, keepdim=True).values
        flat = (flat - cam_min) / (cam_max - cam_min + 1e-8)
        return flat.reshape(*original_shape)

    def _model_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")


def clip_topk_score_fn(topk_ratio: float = 0.25) -> ScoreFn:
    """Score each clip by the mean of its top-k per-frame reconstruction errors.

    This matches how the trained Ped2 pipeline scores anomalies, so Grad-CAM
    explains the exact decision driver instead of a blunt overall MSE.
    """
    if not 0.0 < topk_ratio <= 1.0:
        raise ValueError("topk_ratio must be in (0, 1].")

    def score_fn(inputs: Tensor, reconstructions: Tensor) -> Tensor:
        if inputs.ndim != 5 or reconstructions.ndim != 5:
            raise ValueError(
                "clip_topk_score_fn requires 5D tensors [B, C, T, H, W]."
            )
        error = (inputs - reconstructions).pow(2).mean(dim=1)
        frame_scores = error.mean(dim=(2, 3))
        num_frames = frame_scores.shape[1]
        topk = max(1, int(round(num_frames * topk_ratio)))
        top_scores, _ = torch.topk(frame_scores, k=topk, dim=1)
        return top_scores.mean(dim=1)

    return score_fn
