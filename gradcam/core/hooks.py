from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle


@dataclass
class ActivationsAndGradients:
    """Stores the target layer activations and their output gradients."""

    target_layer: nn.Module
    activations: Optional[Tensor] = field(default=None, init=False)
    gradients: Optional[Tensor] = field(default=None, init=False)
    _handles: List[RemovableHandle] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._handles.append(self.target_layer.register_forward_hook(self._forward_hook))

    def _forward_hook(
        self,
        module: nn.Module,
        inputs: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        if not torch.is_tensor(output):
            raise TypeError("Grad-CAM expects the target layer to return a single tensor output.")

        self.activations = output.detach()

        if output.requires_grad:
            output.register_hook(self._gradient_hook)

    def _gradient_hook(self, grad: Tensor) -> None:
        self.gradients = grad.detach()

    def clear(self) -> None:
        self.activations = None
        self.gradients = None

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

