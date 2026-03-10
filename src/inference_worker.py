from __future__ import annotations

from collections import deque
from queue import Empty, Full, Queue
from time import perf_counter
from typing import Any

import cv2
import torch

from .model_wrapper import ModelWrapper
from .state import RuntimeState


def _queue_latest(queue_obj: Queue, payload: Any) -> None:
    """Keep only the newest inference output for low-latency display."""
    try:
        queue_obj.put_nowait(payload)
    except Full:
        try:
            queue_obj.get_nowait()
        except Empty:
            pass
        queue_obj.put_nowait(payload)


def _resize_for_inference(frame_bgr, target: int):
    """Resize while preserving aspect ratio and keeping both dimensions >= 16."""
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= 0:
        return frame_bgr

    scale = target / float(longest)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def inference_loop(
    capture_queue: Queue,
    display_queue: Queue,
    model: ModelWrapper,
    state: RuntimeState,
    resolution: int,
    temporal_alpha: float,
) -> None:
    """Run model inference on frames and publish colorized output."""
    timestamps = deque(maxlen=32)
    prev_color_bgr = None
    last_frame_id = -1

    while not state.stop_event.is_set():
        try:
            capture_payload = capture_queue.get(timeout=0.2)
        except Empty:
            continue

        frame_bgr = capture_payload["frame"]
        resized = _resize_for_inference(frame_bgr, resolution)

        # Convert the current frame to LAB and extract L channel for model input.
        l_channel = model.extract_l_channel(resized)
        gray_bgr = model.l_to_grayscale_bgr(l_channel)

        try:
            color_bgr = model.colorize_from_l_channel(l_channel)
        except torch.cuda.OutOfMemoryError:
            # CUDA OOM fallback requested: switch to CPU and continue.
            if model.device.type == "cuda":
                torch.cuda.empty_cache()
                model.switch_device(torch.device("cpu"))
                color_bgr = model.colorize_from_l_channel(l_channel)
            else:
                state.set_fatal_error("Out of memory during CPU inference.")
                break
        except RuntimeError as runtime_error:
            # Catch sporadic backend issues and continue by dropping this frame.
            with state.lock:
                state.dropped_frames += 1
            if "out of memory" in str(runtime_error).lower() and model.device.type == "cuda":
                torch.cuda.empty_cache()
                model.switch_device(torch.device("cpu"))
            continue

        frame_id = capture_payload["frame_id"]

        # Reset temporal state when frames are not contiguous (drops/seek/EOF transitions).
        if frame_id != last_frame_id + 1:
            prev_color_bgr = None

        # Temporal smoothing (EMA): alpha=1.0 means current frame only, lower alpha increases smoothing.
        if prev_color_bgr is not None and prev_color_bgr.shape == color_bgr.shape and temporal_alpha < 1.0:
            color_bgr = cv2.addWeighted(color_bgr, temporal_alpha, prev_color_bgr, 1.0 - temporal_alpha, 0.0)

        prev_color_bgr = color_bgr
        last_frame_id = frame_id

        now = perf_counter()
        timestamps.append(now)

        if len(timestamps) >= 2:
            elapsed = timestamps[-1] - timestamps[0]
            fps = (len(timestamps) - 1) / elapsed if elapsed > 0 else 0.0
        else:
            fps = 0.0

        with state.lock:
            state.current_fps = fps
            state.processed_frames += 1

        payload = {
            "frame_id": frame_id,
            "gray_bgr": gray_bgr,
            "color_bgr": color_bgr,
            "capture_fps": capture_payload.get("capture_fps", 0.0),
            "device": model.device.type,
        }
        _queue_latest(display_queue, payload)
