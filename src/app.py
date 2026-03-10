from __future__ import annotations

from queue import Queue
from threading import Thread

import torch

from .capture_worker import capture_loop
from .display_worker import display_loop
from .inference_worker import inference_loop
from .model_wrapper import ModelWrapper
from .state import RuntimeState


class ColorizationApp:
    """Coordinates capture, inference, and display worker threads."""

    def __init__(
        self,
        source: int | str,
        resolution: int,
        model_name: str,
        save_enabled: bool,
        output_path: str,
        temporal_alpha: float,
    ) -> None:
        self.source = source
        self.resolution = resolution
        self.model_name = model_name
        self.output_path = output_path
        self.source_is_file = isinstance(source, str)
        self.temporal_alpha = temporal_alpha

        prefer_cuda = torch.cuda.is_available()
        initial_device = torch.device("cuda" if prefer_cuda else "cpu")

        self.model = ModelWrapper(model_name=model_name, device=initial_device)
        self.state = RuntimeState(
            save_enabled=save_enabled,
            recording_active=save_enabled,
        )

        # Bounded queues keep latency low by favoring the newest frame.
        self.capture_queue: Queue = Queue(maxsize=4)
        self.display_queue: Queue = Queue(maxsize=1)

        self.threads = [
            Thread(target=capture_loop, args=(self.source, self.capture_queue, self.state), daemon=True),
            Thread(
                target=inference_loop,
                args=(
                    self.capture_queue,
                    self.display_queue,
                    self.model,
                    self.state,
                    self.resolution,
                    self.temporal_alpha,
                ),
                daemon=True,
            ),
            Thread(
                target=display_loop,
                args=(self.display_queue, self.state, self.output_path, self.source_is_file),
                daemon=True,
            ),
        ]

    def run(self) -> int:
        """Run the full pipeline and return process exit code."""
        for thread in self.threads:
            thread.start()

        for thread in self.threads:
            thread.join()

        return 1 if self.state.fatal_error else 0
