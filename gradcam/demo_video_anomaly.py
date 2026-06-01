from __future__ import annotations

import argparse
import json
import os
from math import ceil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_MPL_CACHE_DIR = Path(".cache/matplotlib")
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_MPL_CACHE_DIR.parent.resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR.resolve()))

import matplotlib.pyplot as plt

try:
    from core.recon_gradcam import ReconstructionGradCAM, clip_topk_score_fn
    from models.ped2_autoencoder import Ped2ConvAutoencoder
    from utils.anomaly import clip_anomaly_scores, frame_anomaly_scores, reconstruction_error_map
    from utils.video import build_window_starts, read_video_frames, write_video_frames
    from utils.visualize import overlay_heatmap
except ImportError:
    from .core.recon_gradcam import ReconstructionGradCAM, clip_topk_score_fn
    from .models.ped2_autoencoder import Ped2ConvAutoencoder
    from .utils.anomaly import clip_anomaly_scores, frame_anomaly_scores, reconstruction_error_map
    from .utils.video import build_window_starts, read_video_frames, write_video_frames
    from .utils.visualize import overlay_heatmap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the trained Ped2 anomaly model on an arbitrary video file and export heatmap-based results."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a trained Ped2 autoencoder checkpoint.")
    parser.add_argument("--video", required=True, help="Path to the input .mp4 or other decodable video file.")
    parser.add_argument("--output-dir", default="runs/video_anomaly", help="Directory for exported artifacts.")
    parser.add_argument("--device", default=None, help="Torch device override such as cpu.")
    parser.add_argument("--batch-size", type=int, default=12, help="How many clip windows to score at once.")
    parser.add_argument("--frame-step", type=int, default=1, help="Use every Nth frame for faster scanning.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap for debugging large videos.")
    parser.add_argument(
        "--max-side",
        type=int,
        default=960,
        help="Resize decoded frames so the largest side is at most this value before exporting.",
    )
    parser.add_argument("--top-frames", type=int, default=8, help="How many top anomalous frames to show in the contact sheet.")
    parser.add_argument("--overlay-alpha", type=float, default=0.45, help="Heatmap overlay alpha for annotated frames.")
    parser.add_argument("--colormap", default="inferno", help="Matplotlib colormap name used for heatmaps.")
    parser.add_argument("--skip-video", action="store_true", help="Skip annotated video export.")
    parser.add_argument("--skip-contact-sheet", action="store_true", help="Skip the top-frames contact sheet.")
    parser.add_argument(
        "--explanation-mode",
        choices=("gradcam", "reconstruction"),
        default="gradcam",
        help="How to build the per-frame heatmap. 'gradcam' applies Grad-CAM to the "
        "autoencoder's reconstruction score; 'reconstruction' uses raw error maps.",
    )
    parser.add_argument(
        "--target-layer",
        default="enc3",
        help="Name of the autoencoder submodule whose activations feed Grad-CAM.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]

    device = select_device(args.device)
    clip_length = int(config["clip_length"])
    stride = int(config["stride"])
    image_size = tuple(int(value) for value in config["image_size"])
    topk_ratio = float(config.get("topk_ratio", 0.25))
    threshold = float(checkpoint["threshold"])

    model = Ped2ConvAutoencoder(
        in_channels=1,
        base_channels=int(config["base_channels"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    frames, fps = read_video_frames(
        args.video,
        frame_step=args.frame_step,
        max_frames=args.max_frames,
        max_side=args.max_side,
    )
    processed_frames = preprocess_frames(frames, image_size=image_size)
    window_starts = build_window_starts(len(frames), clip_length=clip_length, stride=stride)

    aggregated = run_video_inference(
        model=model,
        processed_frames=processed_frames,
        window_starts=window_starts,
        clip_length=clip_length,
        threshold=threshold,
        topk_ratio=topk_ratio,
        batch_size=args.batch_size,
        device=device,
        explanation_mode=args.explanation_mode,
        target_layer=args.target_layer,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_stem = Path(args.video).stem

    summary_path = output_dir / f"{video_stem}_summary.json"
    plot_path = output_dir / f"{video_stem}_scores.png"
    contact_sheet_path = output_dir / f"{video_stem}_top_frames.jpg"
    annotated_video_path = output_dir / f"{video_stem}_annotated.mp4"

    summary = build_summary(
        args=args,
        checkpoint=checkpoint,
        fps=fps,
        num_frames=len(frames),
        threshold=threshold,
        aggregated=aggregated,
        explanation_mode=args.explanation_mode,
        target_layer=args.target_layer,
    )
    summary_path.write_text(json.dumps(summary, indent=2))

    save_video_score_plot(
        frame_scores=aggregated["frame_scores"],
        threshold=threshold,
        flagged_segments=summary["flagged_segments"],
        fps=fps,
        output_path=plot_path,
    )

    if not args.skip_contact_sheet:
        contact_sheet = render_top_frames(
            frames=frames,
            heatmaps=aggregated["normalized_heatmaps"],
            frame_scores=aggregated["frame_scores"],
            frame_flags=aggregated["frame_flags"],
            fps=fps,
            top_frames=args.top_frames,
            colormap=args.colormap,
            overlay_alpha=args.overlay_alpha,
        )
        contact_sheet.save(contact_sheet_path)

    if not args.skip_video:
        annotated_frames = render_annotated_video_frames(
            frames=frames,
            heatmaps=aggregated["normalized_heatmaps"],
            frame_scores=aggregated["frame_scores"],
            frame_flags=aggregated["frame_flags"],
            threshold=threshold,
            fps=fps,
            colormap=args.colormap,
            overlay_alpha=args.overlay_alpha,
        )
        write_video_frames(annotated_frames, annotated_video_path, fps=fps)

    print(f"Checkpoint: {Path(args.checkpoint).resolve()}")
    print(f"Video: {Path(args.video).resolve()}")
    print(f"Frames analyzed: {len(frames)}")
    print(f"Effective fps: {fps:.3f}")
    print(f"Clip length: {clip_length}")
    print(f"Stride: {stride}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Explanation mode: {args.explanation_mode}")
    if args.explanation_mode == "gradcam":
        print(f"Grad-CAM target layer: {args.target_layer}")
    print(f"Flagged windows: {summary['num_flagged_windows']}/{summary['num_windows']}")
    print(f"Flagged segments: {len(summary['flagged_segments'])}")
    print(f"Summary saved to: {summary_path.resolve()}")
    print(f"Score plot saved to: {plot_path.resolve()}")
    if not args.skip_contact_sheet:
        print(f"Top-frame contact sheet saved to: {contact_sheet_path.resolve()}")
    if not args.skip_video:
        print(f"Annotated video saved to: {annotated_video_path.resolve()}")


def select_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_frames(frames: list[Image.Image], image_size: tuple[int, int]) -> torch.Tensor:
    height, width = image_size
    processed = []
    for frame in frames:
        grayscale = frame.convert("L").resize((width, height), resample=Image.BILINEAR)
        array = np.asarray(grayscale, dtype=np.float32) / 255.0
        processed.append(torch.from_numpy(array).unsqueeze(0))
    return torch.stack(processed, dim=0)


def run_video_inference(
    *,
    model: Ped2ConvAutoencoder,
    processed_frames: torch.Tensor,
    window_starts: list[int],
    clip_length: int,
    threshold: float,
    topk_ratio: float,
    batch_size: int,
    device: torch.device,
    explanation_mode: str,
    target_layer: str,
) -> dict[str, np.ndarray | list[dict[str, float | int | bool]]]:
    num_frames = int(processed_frames.shape[0])
    heatmap_sum = torch.zeros(
        (num_frames, processed_frames.shape[-2], processed_frames.shape[-1]),
        dtype=torch.float32,
    )
    score_sum = np.zeros(num_frames, dtype=np.float32)
    score_count = np.zeros(num_frames, dtype=np.int32)
    frame_flags = np.zeros(num_frames, dtype=bool)
    windows: list[dict[str, float | int | bool]] = []

    gradcam = None
    if explanation_mode == "gradcam":
        gradcam = ReconstructionGradCAM(
            model=model,
            target_layer=target_layer,
            score_fn=clip_topk_score_fn(topk_ratio=topk_ratio),
        )

    try:
        for batch_start in range(0, len(window_starts), batch_size):
            batch_window_starts = window_starts[batch_start : batch_start + batch_size]
            clips = []
            for start in batch_window_starts:
                clip = processed_frames[start : start + clip_length].permute(1, 0, 2, 3)
                clips.append(clip)
            inputs = torch.stack(clips, dim=0).to(device)

            if gradcam is not None:
                cam, reconstructions, _ = gradcam(inputs, upsample=True)
                batch_heatmaps = cam.cpu()
            else:
                with torch.no_grad():
                    reconstructions = model(inputs)
                batch_heatmaps = None

            error_map = reconstruction_error_map(inputs.detach(), reconstructions.detach())
            frame_scores = frame_anomaly_scores(error_map)
            clip_scores = clip_anomaly_scores(frame_scores, topk_ratio=topk_ratio)

            for row, start in enumerate(batch_window_starts):
                clip_score = float(clip_scores[row].item())
                end = start + clip_length
                is_flagged = clip_score >= threshold
                windows.append(
                    {
                        "start_frame": start + 1,
                        "end_frame": end,
                        "clip_score": clip_score,
                        "predicted_anomaly": is_flagged,
                    }
                )
                if is_flagged:
                    frame_flags[start:end] = True

                if batch_heatmaps is not None:
                    row_heatmap = batch_heatmaps[row]
                else:
                    row_heatmap = error_map[row].cpu()
                row_frame_scores = frame_scores[row].cpu().numpy()
                for offset in range(clip_length):
                    index = start + offset
                    heatmap_sum[index] += row_heatmap[offset]
                    score_sum[index] += float(row_frame_scores[offset])
                    score_count[index] += 1
    finally:
        if gradcam is not None:
            gradcam.close()

    frame_scores = score_sum / np.maximum(score_count, 1)
    heatmaps = heatmap_sum / torch.from_numpy(np.maximum(score_count, 1)).view(-1, 1, 1)
    normalized_heatmaps = normalize_heatmaps(heatmaps.numpy())

    return {
        "windows": windows,
        "frame_scores": frame_scores,
        "frame_flags": frame_flags,
        "normalized_heatmaps": normalized_heatmaps,
    }


def normalize_heatmaps(heatmaps: np.ndarray) -> np.ndarray:
    if heatmaps.ndim != 3:
        raise ValueError("heatmaps must have shape [frames, height, width].")

    scale = float(np.percentile(heatmaps, 99.5))
    if scale <= 0.0:
        scale = float(np.max(heatmaps))
    if scale <= 0.0:
        return np.zeros_like(heatmaps, dtype=np.float32)

    return np.clip(heatmaps / scale, 0.0, 1.0).astype(np.float32)


def build_summary(
    *,
    args: argparse.Namespace,
    checkpoint: dict,
    fps: float,
    num_frames: int,
    threshold: float,
    aggregated: dict[str, np.ndarray | list[dict[str, float | int | bool]]],
    explanation_mode: str,
    target_layer: str,
) -> dict[str, object]:
    windows = aggregated["windows"]
    frame_scores = aggregated["frame_scores"]
    frame_flags = aggregated["frame_flags"]
    flagged_windows = [window for window in windows if window["predicted_anomaly"]]
    flagged_segments = frame_flags_to_segments(frame_flags, frame_scores, fps=fps)

    top_indices = np.argsort(frame_scores)[::-1][: min(10, len(frame_scores))]
    top_frames = [
        {
            "frame": int(index + 1),
            "time_seconds": round(float(index / fps), 3),
            "score": round(float(frame_scores[index]), 6),
            "inside_flagged_window": bool(frame_flags[index]),
        }
        for index in top_indices
    ]

    explanation_type = (
        f"gradcam_on_{target_layer}"
        if explanation_mode == "gradcam"
        else "reconstruction_error_heatmap"
    )
    return {
        "video_path": str(Path(args.video).resolve()),
        "checkpoint_path": str(Path(args.checkpoint).resolve()),
        "explanation_type": explanation_type,
        "effective_fps": fps,
        "num_frames": num_frames,
        "frame_step": args.frame_step,
        "clip_length": int(checkpoint["config"]["clip_length"]),
        "stride": int(checkpoint["config"]["stride"]),
        "threshold": threshold,
        "num_windows": len(windows),
        "num_flagged_windows": len(flagged_windows),
        "flagged_windows": add_window_times(flagged_windows, fps=fps),
        "flagged_segments": flagged_segments,
        "top_anomalous_frames": top_frames,
        "mean_frame_score": float(np.mean(frame_scores)),
        "max_frame_score": float(np.max(frame_scores)),
    }


def add_window_times(
    windows: list[dict[str, float | int | bool]],
    *,
    fps: float,
) -> list[dict[str, float | int | bool]]:
    enriched = []
    for window in windows:
        start_index = int(window["start_frame"]) - 1
        end_index = int(window["end_frame"]) - 1
        enriched.append(
            {
                **window,
                "start_time_seconds": round(start_index / fps, 3),
                "end_time_seconds": round(end_index / fps, 3),
            }
        )
    return enriched


def frame_flags_to_segments(
    frame_flags: np.ndarray,
    frame_scores: np.ndarray,
    *,
    fps: float,
) -> list[dict[str, float | int]]:
    segments: list[dict[str, float | int]] = []
    start = None
    for index, flag in enumerate(frame_flags):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            end = index - 1
            scores = frame_scores[start : end + 1]
            segments.append(
                {
                    "start_frame": start + 1,
                    "end_frame": end + 1,
                    "start_time_seconds": round(start / fps, 3),
                    "end_time_seconds": round(end / fps, 3),
                    "max_frame_score": round(float(scores.max()), 6),
                    "mean_frame_score": round(float(scores.mean()), 6),
                }
            )
            start = None

    if start is not None:
        end = len(frame_flags) - 1
        scores = frame_scores[start : end + 1]
        segments.append(
            {
                "start_frame": start + 1,
                "end_frame": end + 1,
                "start_time_seconds": round(start / fps, 3),
                "end_time_seconds": round(end / fps, 3),
                "max_frame_score": round(float(scores.max()), 6),
                "mean_frame_score": round(float(scores.mean()), 6),
            }
        )

    return segments


def save_video_score_plot(
    *,
    frame_scores: np.ndarray,
    threshold: float,
    flagged_segments: list[dict[str, float | int]],
    fps: float,
    output_path: Path,
) -> None:
    times = np.arange(len(frame_scores), dtype=np.float32) / fps
    plt.figure(figsize=(11, 4.5))
    plt.plot(times, frame_scores, linewidth=1.6, color="tab:blue", label="Frame anomaly score")
    plt.axhline(threshold, color="tab:red", linestyle="--", linewidth=1.2, label="Clip threshold")

    for segment in flagged_segments:
        start = float(segment["start_time_seconds"])
        end = float(segment["end_time_seconds"])
        plt.axvspan(start, end, color="gold", alpha=0.16)

    plt.title("Video anomaly scores over time")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def render_top_frames(
    *,
    frames: list[Image.Image],
    heatmaps: np.ndarray,
    frame_scores: np.ndarray,
    frame_flags: np.ndarray,
    fps: float,
    top_frames: int,
    colormap: str,
    overlay_alpha: float,
) -> Image.Image:
    if top_frames <= 0:
        raise ValueError("top_frames must be positive.")

    selected_indices = np.argsort(frame_scores)[::-1][: min(top_frames, len(frame_scores))]
    tiles = []
    for frame_index in selected_indices:
        overlay = overlay_heatmap(
            frames[frame_index],
            heatmaps[frame_index],
            alpha=overlay_alpha,
            colormap=colormap,
        )
        tile = Image.new("RGB", (overlay.width, overlay.height + 32), color=(18, 18, 18))
        draw = ImageDraw.Draw(tile)
        tile.paste(overlay, (0, 0))
        label = (
            f"Frame {frame_index + 1:04d} | t={frame_index / fps:.2f}s | "
            f"score={frame_scores[frame_index]:.5f} | flag={int(frame_flags[frame_index])}"
        )
        draw.text((8, overlay.height + 8), label, fill=(245, 245, 245))
        tiles.append(tile)

    columns = min(2, len(tiles))
    rows = ceil(len(tiles) / columns)
    tile_width, tile_height = tiles[0].size
    canvas = Image.new(
        "RGB",
        (columns * tile_width, rows * tile_height + 36),
        color=(12, 12, 12),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), "Top anomalous frames with heatmap overlays", fill=(245, 245, 245))

    for position, tile in enumerate(tiles):
        row, column = divmod(position, columns)
        x = column * tile_width
        y = 36 + row * tile_height
        canvas.paste(tile, (x, y))

    return canvas


def render_annotated_video_frames(
    *,
    frames: list[Image.Image],
    heatmaps: np.ndarray,
    frame_scores: np.ndarray,
    frame_flags: np.ndarray,
    threshold: float,
    fps: float,
    colormap: str,
    overlay_alpha: float,
) -> list[np.ndarray]:
    annotated_frames: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        overlay = overlay_heatmap(frame, heatmaps[index], alpha=overlay_alpha, colormap=colormap)
        draw = ImageDraw.Draw(overlay)
        width, height = overlay.size

        if frame_flags[index]:
            draw.rectangle((4, 4, width - 5, height - 5), outline=(255, 80, 80), width=4)

        text_lines = [
            f"Frame {index + 1:04d} | t={index / fps:.2f}s",
            f"Score={frame_scores[index]:.5f} | Threshold={threshold:.5f}",
            f"Flagged window overlap={'yes' if frame_flags[index] else 'no'}",
        ]

        panel_height = 52
        draw.rectangle((0, 0, width, panel_height), fill=(0, 0, 0, 180))
        for line_index, text in enumerate(text_lines):
            draw.text((10, 8 + line_index * 14), text, fill=(245, 245, 245))

        annotated_frames.append(np.asarray(overlay, dtype=np.uint8))

    return annotated_frames


if __name__ == "__main__":
    main()
