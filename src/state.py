from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Optional


@dataclass
class RuntimeState:
    """Thread-safe runtime flags and stats shared across workers."""

    stop_event: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)

    # Display flags controlled by keyboard shortcuts.
    color_enabled: bool = True
    split_screen: bool = True

    # Recording flags.
    save_enabled: bool = False
    recording_active: bool = False

    # Runtime stats.
    processed_frames: int = 0
    dropped_frames: int = 0
    current_fps: float = 0.0

    # File playback speed multiplier (webcam path ignores this setting).
    playback_speed: float = 1.0

    # First fatal error message to surface back to the caller.
    fatal_error: Optional[str] = None

    def set_fatal_error(self, message: str) -> None:
        with self.lock:
            if self.fatal_error is None:
                self.fatal_error = message
        self.stop_event.set()
