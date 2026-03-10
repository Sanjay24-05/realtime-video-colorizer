from __future__ import annotations

from queue import Empty, Full, Queue
from time import perf_counter, sleep
from typing import Any

import cv2

from .state import RuntimeState


def _queue_latest(queue_obj: Queue, payload: Any) -> None:
    """Keep only the newest frames when the queue is full."""
    try:
        queue_obj.put_nowait(payload)
    except Full:
        try:
            queue_obj.get_nowait()
        except Empty:
            pass
        queue_obj.put_nowait(payload)


def capture_loop(source: int | str, capture_queue: Queue, state: RuntimeState) -> None:
    """Capture frames from webcam/video file and push to capture queue."""
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        if isinstance(source, int):
            state.set_fatal_error(f"Unable to open webcam index {source}.")
        else:
            state.set_fatal_error(f"Unable to open video file: {source}")
        return

    frame_id = 0
    source_is_file = isinstance(source, str)
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 <= source_fps <= 120.0):
        source_fps = 30.0
    next_capture_time = perf_counter()
    skip_accumulator = 0.0

    while not state.stop_event.is_set():
        if source_is_file:
            # Keep file output cadence stable, and apply speed by skipping source frames.
            with state.lock:
                playback_speed = max(0.25, min(4.0, state.playback_speed))

            target_interval = 1.0 / source_fps
            now = perf_counter()
            if now < next_capture_time:
                sleep(next_capture_time - now)
            else:
                next_capture_time = now
            next_capture_time += target_interval

            # Increase timeline speed by skipping frames between processed outputs.
            # 1.0x -> skip 0, 2.0x -> skip 1 each step, 1.5x -> skip every other step.
            skip_accumulator += max(0.0, playback_speed - 1.0)
            frames_to_skip = int(skip_accumulator)
            skip_accumulator -= frames_to_skip

            for _ in range(frames_to_skip):
                ok_skip, _ = cap.read()
                if not ok_skip:
                    state.stop_event.set()
                    cap.release()
                    return

        ok, frame = cap.read()

        if not ok:
            # For files, this usually means EOF; for webcams, it can be a dropped read.
            if isinstance(source, str):
                state.stop_event.set()
                break
            continue

        payload = {
            "frame_id": frame_id,
            "timestamp": perf_counter(),
            "frame": frame,
            "capture_fps": source_fps,
        }

        if source_is_file:
            # For files, preserve sequence and avoid dropping frames by waiting for queue space.
            try:
                capture_queue.put(payload, timeout=0.2)
            except Full:
                # If user requests >1x speed, favor moving timeline forward over strict ordering.
                with state.lock:
                    if state.playback_speed > 1.0:
                        _queue_latest(capture_queue, payload)
                    else:
                        continue
        else:
            _queue_latest(capture_queue, payload)

        frame_id += 1

    cap.release()
