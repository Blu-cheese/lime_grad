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


def load_model(
    model_name: str,
) -> tuple[torch.nn.Module, list[str] | None, str, dict | None, str | None]:
    config = MODEL_CONFIGS[model_name]
    builder = getattr(models, config["builder"])
    weights_enum = getattr(models, config["weights_enum"], None)
    metrics = None
    weights_name = None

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
        weights_name = getattr(weights, "name", str(weights))
        model = builder(weights=weights)
        categories = weights.meta.get("categories")
        metrics = weights.meta.get("_metrics")

    model.eval()
    return model, categories, config["target_layer"], metrics, weights_name


def format_weight_metrics(metrics: dict | None) -> str | None:
    if not metrics:
        return None

    dataset_name = "ImageNet-1K" if "ImageNet-1K" in metrics else next(iter(metrics))
    dataset_metrics = metrics[dataset_name]

    parts = []
    for key, label in (("acc@1", "top-1"), ("acc@5", "top-5")):
        value = dataset_metrics.get(key)
        if value is not None:
            parts.append(f"{label} {float(value):.3f}%")

    if not parts:
        return None

    return f"Official {dataset_name} accuracy: {', '.join(parts)}"


def get_top_predictions(
    probabilities: torch.Tensor,
    categories: list[str] | None,
    k: int = 5,
) -> list[tuple[int, str, float]]:
    k = min(k, int(probabilities.numel()))
    top_probs, top_indices = torch.topk(probabilities, k=k)

    predictions = []
    for index, probability in zip(top_indices.tolist(), top_probs.tolist()):
        label = categories[index] if categories else str(index)
        predictions.append((index, label, float(probability)))

    return predictions


def combined_label_confidence(
    probabilities: torch.Tensor,
    categories: list[str] | None,
    keywords: tuple[str, ...],
) -> float | None:
    if not categories:
        return None

    lowered_keywords = tuple(keyword.lower() for keyword in keywords)
    total = 0.0

    for index, label in enumerate(categories):
        lowered_label = label.lower()
        if any(keyword in lowered_label for keyword in lowered_keywords):
            total += float(probabilities[index].item())

    return total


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

    model, categories, default_target_layer, metrics, weights_name = load_model(args.model)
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
    probabilities = torch.softmax(logits, dim=1)[0]
    confidence = probabilities[class_index].item()
    top_predictions = get_top_predictions(probabilities, categories, k=5)
    domestic_cat_confidence = combined_label_confidence(
        probabilities,
        categories,
        keywords=("tabby", "cat"),
    )

    output_path = save_overlay(
        processed_image,
        cam_map[0],
        output_path=Path(args.output),
    )

    print(f"Model: {args.model}")
    if weights_name:
        print(f"Weights: {weights_name}")
    metric_summary = format_weight_metrics(metrics)
    if metric_summary:
        print(metric_summary)
    print(f"Target layer: {target_layer}")
    print(f"Explained class: {class_name} (index={class_index})")
    print(f"Confidence: {confidence:.4f}")
    if domestic_cat_confidence is not None and domestic_cat_confidence > 0.0:
        print(f"Combined domestic-cat confidence: {domestic_cat_confidence:.4f}")
    print("Top-5 predictions:")
    for rank, (index, label, probability) in enumerate(top_predictions, start=1):
        print(f"  {rank}. {label} (index={index}) -> {probability:.4f}")
    print(f"Saved overlay to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
