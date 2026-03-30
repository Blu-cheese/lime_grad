from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision import models

try:
    from core.gradcam import GradCAM
    from utils.visualize import preprocess_image, save_overlay
except ImportError:
    from .core.gradcam import GradCAM
    from .utils.visualize import preprocess_image, save_overlay


MODEL_CONFIGS = {
    "alexnet": {
        "builder": "alexnet",
        "weights_enum": "AlexNet_Weights",
        "target_layer": "features.11",
    },
    "resnet50": {
        "builder": "resnet50",
        "weights_enum": "ResNet50_Weights",
        "target_layer": "layer4.2",
    },
    "vgg16": {
        "builder": "vgg16",
        "weights_enum": "VGG16_Weights",
        "target_layer": "features.29",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Grad-CAM on a torchvision classifier.")
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument(
        "--model",
        default="resnet50",
        choices=sorted(MODEL_CONFIGS),
        help="Torchvision model to explain.",
    )
    parser.add_argument(
        "--target-layer",
        default=None,
        help="Dotted module name to hook. Defaults to the model's last conv layer.",
    )
    parser.add_argument(
        "--class-index",
        type=int,
        default=None,
        help="Class index to explain. Defaults to the model's top-1 prediction.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input size used for resizing and center cropping.",
    )
    parser.add_argument(
        "--output",
        default="gradcam_result.jpg",
        help="Where to save the Grad-CAM overlay image.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device string such as cpu, cuda, or mps. Defaults to auto-detect.",
    )
    return parser.parse_args()


def load_model(model_name: str) -> tuple[torch.nn.Module, list[str] | None, str]:
    config = MODEL_CONFIGS[model_name]
    builder = getattr(models, config["builder"])
    weights_enum = getattr(models, config["weights_enum"], None)

    if weights_enum is None:
        try:
            model = builder(pretrained=True)
        except TypeError as exc:
            raise RuntimeError(
                "This torchvision version does not expose weights enums and "
                "does not accept pretrained=True."
            ) from exc
        categories = None
    else:
        weights = weights_enum.DEFAULT
        model = builder(weights=weights)
        categories = weights.meta.get("categories")

    model.eval()
    return model, categories, config["target_layer"]


def select_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)

    if torch.cuda.is_available():
        return torch.device("cuda")

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main() -> None:
    args = parse_args()

    model, categories, default_target_layer = load_model(args.model)
    target_layer = args.target_layer or default_target_layer

    device = select_device(args.device)
    model = model.to(device)

    processed_image, input_tensor = preprocess_image(args.image, image_size=args.image_size)
    input_tensor = input_tensor.to(device)

    with GradCAM(model, target_layer) as gradcam:
        cam_map, class_indices, logits = gradcam(
            input_tensor=input_tensor,
            target_class=args.class_index,
        )

    class_index = int(class_indices.item())
    class_name = categories[class_index] if categories else str(class_index)
    confidence = torch.softmax(logits, dim=1)[0, class_index].item()

    output_path = save_overlay(
        processed_image,
        cam_map[0],
        output_path=Path(args.output),
    )

    print(f"Model: {args.model}")
    print(f"Target layer: {target_layer}")
    print(f"Explained class: {class_name} (index={class_index})")
    print(f"Confidence: {confidence:.4f}")
    print(f"Saved overlay to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
