from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep
from typing import Callable, Generator
import subprocess

import cv2
import numpy as np
import torch

from .model_wrapper import ModelWrapper


@dataclass
class ProcessingResult:
    """Summary data for a completed video processing run."""

    output_path: str
    frames: int
    seconds: float
    avg_fps: float
    device: str


def _resize_for_inference(frame_bgr, target: int):
    """Resize while preserving aspect ratio for model inference."""
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= 0:
        return frame_bgr

    scale = target / float(longest)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _create_writer(path: str, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """Create a writer with codec fallbacks and return writer plus used codec."""
    # Use broadly available encoders in OpenCV first; H.264 is handled in ffmpeg transcode step.
    codecs = ["MJPG", "XVID", "mp4v"]
    last_writer = None
    for codec in codecs:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), float(fps), size)
        if writer.isOpened():
            return writer, codec
        last_writer = writer
        writer.release()
    if last_writer is None:
        raise RuntimeError(f"Unable to create output file: {path}")
    raise RuntimeError(f"Unable to create output file: {path}")


def _try_transcode_h264(input_path: str, output_path: str) -> bool:
    """Best-effort transcode to H.264/YUV420 for broad browser playback support."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except Exception:
        return False

    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        input_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return Path(output_path).exists()
    except Exception:
        return False


def process_video_file(
    input_path: str,
    output_path: str,
    model_name: str = "eccv16",
    resolution: int = 256,
    temporal_alpha: float = 0.35,
    split_screen: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
) -> ProcessingResult:
    """Colorize a full video file and save the output video."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 <= source_fps <= 120.0):
        source_fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1

    initial_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelWrapper(model_name=model_name, device=initial_device)

    writer = None
    temp_output = str(Path(output_path).with_suffix(".raw.avi"))
    used_codec = "unknown"
    frame_id = 0
    prev_color_bgr = None
    started = perf_counter()

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            resized = _resize_for_inference(frame_bgr, resolution)
            l_channel = model.extract_l_channel(resized)
            gray_bgr = model.l_to_grayscale_bgr(l_channel)

            try:
                color_bgr = model.colorize_from_l_channel(l_channel)
            except torch.cuda.OutOfMemoryError:
                if model.device.type == "cuda":
                    torch.cuda.empty_cache()
                    model.switch_device(torch.device("cpu"))
                    color_bgr = model.colorize_from_l_channel(l_channel)
                else:
                    raise RuntimeError("Out of memory during CPU inference.")

            # Exponential moving average in color space reduces frame-to-frame flicker.
            if (
                prev_color_bgr is not None
                and temporal_alpha < 1.0
                and prev_color_bgr.shape == color_bgr.shape
            ):
                color_bgr = cv2.addWeighted(
                    color_bgr,
                    temporal_alpha,
                    prev_color_bgr,
                    1.0 - temporal_alpha,
                    0.0,
                )
            prev_color_bgr = color_bgr

            output_frame = cv2.hconcat([gray_bgr, color_bgr]) if split_screen else color_bgr

            if writer is None:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                h, w = output_frame.shape[:2]
                writer, used_codec = _create_writer(temp_output, float(source_fps), (w, h))

            writer.write(output_frame)
            frame_id += 1

            if progress_cb is not None:
                progress_cb(frame_id, total_frames)

    finally:
        cap.release()
        if writer is not None:
            writer.release()

    final_output_path = output_path
    # Convert to browser-friendly H.264 for Gradio playback.
    if used_codec.lower() not in {"avc1", "h264", "x264"}:
        transcoded = _try_transcode_h264(temp_output, output_path)
        if transcoded:
            final_output_path = output_path
            try:
                Path(temp_output).unlink(missing_ok=True)
            except Exception:
                pass
        else:
            final_output_path = temp_output
    else:
        # Writer already produced compatible output; move/rename into requested path.
        try:
            Path(temp_output).replace(output_path)
            final_output_path = output_path
        except Exception:
            final_output_path = temp_output

    elapsed = perf_counter() - started
    avg_fps = frame_id / elapsed if elapsed > 0 else 0.0
    return ProcessingResult(
        output_path=final_output_path,
        frames=frame_id,
        seconds=elapsed,
        avg_fps=avg_fps,
        device=model.device.type,
    )


def process_video_file_stream(
    input_path: str,
    output_path: str,
    model_name: str = "eccv16",
    resolution: int = 256,
    temporal_alpha: float = 0.35,
    split_screen: bool = True,
    playback_speed: float = 1.0,
) -> Generator[dict, None, None]:
    """Process video while yielding preview frames for quasi-realtime web playback."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 <= source_fps <= 120.0):
        source_fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1

    initial_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelWrapper(model_name=model_name, device=initial_device)

    writer = None
    temp_output = str(Path(output_path).with_suffix(".raw.avi"))
    used_codec = "unknown"
    frame_id = 0
    prev_color_bgr = None
    started = perf_counter()
    target_interval = 1.0 / max(1.0, source_fps * max(0.25, playback_speed))

    try:
        while True:
            loop_started = perf_counter()
            ok, frame_bgr = cap.read()
            if not ok:
                break

            resized = _resize_for_inference(frame_bgr, resolution)
            l_channel = model.extract_l_channel(resized)
            gray_bgr = model.l_to_grayscale_bgr(l_channel)

            try:
                color_bgr = model.colorize_from_l_channel(l_channel)
            except torch.cuda.OutOfMemoryError:
                if model.device.type == "cuda":
                    torch.cuda.empty_cache()
                    model.switch_device(torch.device("cpu"))
                    color_bgr = model.colorize_from_l_channel(l_channel)
                else:
                    raise RuntimeError("Out of memory during CPU inference.")

            if (
                prev_color_bgr is not None
                and temporal_alpha < 1.0
                and prev_color_bgr.shape == color_bgr.shape
            ):
                color_bgr = cv2.addWeighted(
                    color_bgr,
                    temporal_alpha,
                    prev_color_bgr,
                    1.0 - temporal_alpha,
                    0.0,
                )
            prev_color_bgr = color_bgr

            output_frame = cv2.hconcat([gray_bgr, color_bgr]) if split_screen else color_bgr

            if writer is None:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                h, w = output_frame.shape[:2]
                writer, used_codec = _create_writer(temp_output, float(source_fps), (w, h))

            writer.write(output_frame)
            frame_id += 1

            preview_rgb = cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB)
            yield {
                "kind": "progress",
                "frame_id": frame_id,
                "total_frames": total_frames,
                "preview_rgb": preview_rgb,
                "device": model.device.type,
            }

            elapsed = perf_counter() - loop_started
            remaining = target_interval - elapsed
            if remaining > 0:
                sleep(remaining)

    finally:
        cap.release()
        if writer is not None:
            writer.release()

    final_output_path = output_path
    if used_codec.lower() not in {"avc1", "h264", "x264"}:
        transcoded = _try_transcode_h264(temp_output, output_path)
        if transcoded:
            final_output_path = output_path
            try:
                Path(temp_output).unlink(missing_ok=True)
            except Exception:
                pass
        else:
            final_output_path = temp_output
    else:
        try:
            Path(temp_output).replace(output_path)
            final_output_path = output_path
        except Exception:
            final_output_path = temp_output

    total_seconds = perf_counter() - started
    avg_fps = frame_id / total_seconds if total_seconds > 0 else 0.0
    result = ProcessingResult(
        output_path=final_output_path,
        frames=frame_id,
        seconds=total_seconds,
        avg_fps=avg_fps,
        device=model.device.type,
    )

    yield {
        "kind": "done",
        "result": result,
    }
