from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.app import ColorizationApp


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for source, model, and output settings."""
    parser = argparse.ArgumentParser(description="Real-time video colorization with PyTorch and OpenCV")

    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g., 0) or path to a video file (default: 0).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=256,
        help="Resize longest side before inference (default: 256).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Enable writing colorized output to a video file.",
    )
    parser.add_argument(
        "--output",
        default="output.mp4",
        help="Output file path when --save is used (default: output.mp4).",
    )
    parser.add_argument(
        "--model",
        choices=["eccv16", "siggraph17"],
        default="eccv16",
        help="Choose pretrained model: eccv16 (faster) or siggraph17 (higher quality).",
    )
    parser.add_argument(
        "--temporal-alpha",
        type=float,
        default=0.35,
        help="Temporal smoothing factor in [0,1]. Lower = smoother/less flicker, 1 = disabled (default: 0.35).",
    )

    return parser.parse_args()


def parse_source(value: str) -> int | str:
    """Interpret numeric source as webcam index; otherwise treat as file path."""
    try:
        return int(value)
    except ValueError:
        return value


def validate_inputs(source: int | str, resolution: int, save: bool, output: str, temporal_alpha: float) -> None:
    """Fail fast with clear errors for invalid CLI inputs."""
    if resolution < 64:
        raise ValueError("--resolution must be >= 64.")

    if not (0.0 <= temporal_alpha <= 1.0):
        raise ValueError("--temporal-alpha must be in range [0, 1].")

    if isinstance(source, str):
        source_path = Path(source)
        if not source_path.exists() or not source_path.is_file():
            raise FileNotFoundError(f"Video file not found: {source}")

    if save:
        output_path = Path(output)
        if output_path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
            raise ValueError("--output must use a video extension like .mp4, .avi, .mov, or .mkv.")


def main() -> int:
    """Create app and run until quit/error."""
    args = parse_args()
    source = parse_source(str(args.source))

    try:
        validate_inputs(
            source=source,
            resolution=args.resolution,
            save=args.save,
            output=args.output,
            temporal_alpha=args.temporal_alpha,
        )
    except (ValueError, FileNotFoundError) as cli_error:
        print(f"Input error: {cli_error}")
        return 1

    try:
        app = ColorizationApp(
            source=source,
            resolution=args.resolution,
            model_name=args.model,
            save_enabled=args.save,
            output_path=args.output,
            temporal_alpha=args.temporal_alpha,
        )
        exit_code = app.run()
        if app.state.fatal_error:
            print(f"Runtime error: {app.state.fatal_error}")
        print(
            "Processed frames: "
            f"{app.state.processed_frames}, dropped frames: {app.state.dropped_frames}, "
            f"final FPS: {app.state.current_fps:.1f}"
        )
        return exit_code
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return 0
    except Exception as unexpected:
        print(f"Unexpected failure: {unexpected}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
