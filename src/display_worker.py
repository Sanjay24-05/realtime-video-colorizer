from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue

import cv2

from .state import RuntimeState

SPEED_PRESETS = (1.0, 1.5, 2.0, 3.0, 4.0)


def _next_speed(current_speed: float) -> float:
    """Cycle speed preset to the next available multiplier."""
    for preset in SPEED_PRESETS:
        if preset > current_speed + 1e-6:
            return preset
    return SPEED_PRESETS[0]


def _compose_frame(gray_bgr, color_bgr, color_enabled: bool, split_screen: bool):
    """Build either a split view or a single view based on runtime toggles."""
    if split_screen:
        right = color_bgr if color_enabled else gray_bgr
        return cv2.hconcat([gray_bgr, right])

    return color_bgr if color_enabled else gray_bgr


def _draw_overlay(frame, fps: float, device_type: str, recording: bool, source_is_file: bool, playback_speed: float) -> None:
    """Render FPS and status text on top of the output frame."""
    status = f"FPS: {fps:.1f} | Device: {device_type.upper()}"
    if source_is_file:
        status += f" | Speed: {playback_speed:.1f}x"
    record_status = "REC" if recording else "PAUSED"

    cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 80), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Recording: {record_status}", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 180, 255), 2, cv2.LINE_AA)
    key_hint = "Keys: q=quit g=gray/color s=split r=record"
    if source_is_file:
        key_hint += " f=speed"
    cv2.putText(frame, key_hint, (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)


def display_loop(display_queue: Queue, state: RuntimeState, output_path: str, source_is_file: bool = False) -> None:
    """Display frames, process key controls, and optionally write output video."""
    window_name = "Real-Time Video Colorization"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    writer = None
    output_file = Path(output_path)
    while not state.stop_event.is_set():
        try:
            payload = display_queue.get(timeout=0.2)
        except Empty:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                state.stop_event.set()
            continue

        gray_bgr = payload["gray_bgr"]
        color_bgr = payload["color_bgr"]
        device_type = payload.get("device", "cpu")
        capture_fps = payload.get("capture_fps", 0.0) or 0.0

        with state.lock:
            composed = _compose_frame(gray_bgr, color_bgr, state.color_enabled, state.split_screen)
            fps = state.current_fps
            recording = state.recording_active
            save_enabled = state.save_enabled
            playback_speed = state.playback_speed

        _draw_overlay(composed, fps, device_type, recording, source_is_file, playback_speed)
        cv2.imshow(window_name, composed)

        # Initialize writer lazily because final frame size is only known here.
        if save_enabled and recording and writer is None:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            height, width = composed.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer_fps = capture_fps if capture_fps and capture_fps > 1 else max(1.0, fps)
            if writer_fps < 1.0:
                writer_fps = 30.0
            writer = cv2.VideoWriter(str(output_file), fourcc, float(writer_fps), (width, height))

        if writer is not None and save_enabled and recording:
            writer.write(composed)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            state.stop_event.set()
        elif key == ord("g"):
            with state.lock:
                state.color_enabled = not state.color_enabled
        elif key == ord("s"):
            with state.lock:
                state.split_screen = not state.split_screen
        elif key == ord("r"):
            with state.lock:
                if state.save_enabled:
                    state.recording_active = not state.recording_active
        elif key == ord("f") and source_is_file:
            with state.lock:
                state.playback_speed = _next_speed(state.playback_speed)

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
