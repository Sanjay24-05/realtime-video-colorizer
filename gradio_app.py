from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import torch

from src.model_wrapper import ModelWrapper
from src.video_processor import process_video_file, process_video_file_stream


def _resolve_video_path(video_input: Any) -> str | None:
    """Resolve Gradio video input payload to a local file path."""
    if video_input is None:
        return None

    if isinstance(video_input, str):
        return video_input

    if isinstance(video_input, dict):
        for key in ("path", "video", "name"):
            value = video_input.get(key)
            if isinstance(value, str) and value:
                return value
        return None

    if isinstance(video_input, (list, tuple)) and video_input:
        first = video_input[0]
        if isinstance(first, str):
            return first

    if hasattr(video_input, "name"):
        name = getattr(video_input, "name", None)
        if isinstance(name, str) and name:
            return name

    return None


def _resize_for_inference(frame_bgr: np.ndarray, target: int) -> np.ndarray:
    """Resize while preserving aspect ratio for model inference."""
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= 0:
        return frame_bgr

    scale = target / float(longest)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def run_offline_colorization(
    video_input: Any,
    model_name: str,
    resolution: int,
    temporal_alpha: float,
    split_screen: bool,
    quasi_realtime: bool,
    quasi_speed: float,
):
    """Process uploaded/recorded video file and return playable output path + stats."""
    video_path = _resolve_video_path(video_input)
    if not video_path:
        raise gr.Error("Please upload or record a video.")

    if not Path(video_path).exists():
        raise gr.Error(f"Video file not found: {video_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("outputs") / "gradio"
    output_file = output_dir / f"colorized_{ts}.mp4"

    if not quasi_realtime:
        # Batch mode keeps updates minimal to avoid UI flicker.
        result = process_video_file(
            input_path=video_path,
            output_path=str(output_file),
            model_name=model_name,
            resolution=resolution,
            temporal_alpha=temporal_alpha,
            split_screen=split_screen,
            progress_cb=None,
        )

        stats = (
            f"Mode: Batch\n"
            f"Input: {video_path}\n"
            f"Output: {result.output_path}\n"
            f"Frames: {result.frames}\n"
            f"Time: {result.seconds:.2f}s\n"
            f"Average FPS: {result.avg_fps:.2f}\n"
            f"Device: {result.device.upper()}"
        )
        # This function is a generator; emit one update tuple instead of returning.
        yield gr.update(value=result.output_path), gr.update(value=stats), gr.update(value=None)
        return

    latest_preview = None
    update_every = 2
    # Emit immediate status so user sees progress starting.
    yield (
        gr.update(),
        gr.update(value=f"Mode: Quasi Realtime ({quasi_speed:.2f}x)\nInitializing..."),
        gr.update(value=None),
    )
    for event in process_video_file_stream(
        input_path=video_path,
        output_path=str(output_file),
        model_name=model_name,
        resolution=resolution,
        temporal_alpha=temporal_alpha,
        split_screen=split_screen,
        playback_speed=quasi_speed,
    ):
        if event["kind"] == "progress":
            latest_preview = event["preview_rgb"]
            p_done = event["frame_id"]
            p_total = event["total_frames"]

            if p_done % update_every != 0 and p_done != p_total:
                continue

            stats = (
                f"Mode: Quasi Realtime ({quasi_speed:.2f}x)\n"
                f"Input: {video_path}\n"
                f"Frame: {p_done}/{p_total}\n"
                f"Device: {str(event.get('device', 'cpu')).upper()}"
            )
            # Keep output_video unchanged during quasi processing; only update text and preview.
            yield gr.update(), gr.update(value=stats), gr.update(value=latest_preview)
        else:
            result = event["result"]
            final_stats = (
                f"Mode: Quasi Realtime ({quasi_speed:.2f}x)\n"
                f"Input: {video_path}\n"
                f"Output: {result.output_path}\n"
                f"Frames: {result.frames}\n"
                f"Time: {result.seconds:.2f}s\n"
                f"Average FPS: {result.avg_fps:.2f}\n"
                f"Device: {result.device.upper()}"
            )
            yield (
                gr.update(value=result.output_path),
                gr.update(value=final_stats),
                gr.update(value=latest_preview),
            )


def _ensure_stream_state(state: dict | None) -> dict:
    """Initialize per-session runtime state for webcam streaming mode."""
    if not isinstance(state, dict):
        state = {}

    state.setdefault("model_name", None)
    state.setdefault("model", None)
    state.setdefault("prev_color", None)
    state.setdefault("times", deque(maxlen=30))
    return state


def _load_stream_model(state: dict, model_name: str) -> dict:
    """Load or switch streaming model lazily, reusing GPU memory when possible."""
    if state.get("model") is not None and state.get("model_name") == model_name:
        return state

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state["model"] = ModelWrapper(model_name=model_name, device=device)
    state["model_name"] = model_name
    state["prev_color"] = None
    state["times"] = deque(maxlen=30)
    return state


def _compose_output(gray_bgr: np.ndarray, color_bgr: np.ndarray, split_screen: bool) -> np.ndarray:
    """Compose either split-screen output or pure colorized frame."""
    if split_screen:
        return cv2.hconcat([gray_bgr, color_bgr])
    return color_bgr


def stream_webcam_frame(
    frame_rgb: np.ndarray | None,
    model_name: str,
    resolution: int,
    temporal_alpha: float,
    split_screen: bool,
    state: dict | None,
):
    """Process a single webcam frame for near real-time browser streaming."""
    state = _ensure_stream_state(state)

    if frame_rgb is None:
        return None, "Waiting for webcam frames...", state

    state = _load_stream_model(state, model_name)
    model: ModelWrapper = state["model"]

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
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
            raise gr.Error("Out of memory during CPU inference.")

    prev_color = state.get("prev_color")
    if prev_color is not None and temporal_alpha < 1.0 and prev_color.shape == color_bgr.shape:
        color_bgr = cv2.addWeighted(color_bgr, temporal_alpha, prev_color, 1.0 - temporal_alpha, 0.0)
    state["prev_color"] = color_bgr

    output_bgr = _compose_output(gray_bgr, color_bgr, split_screen)

    # FPS estimate for stream mode.
    now = datetime.now().timestamp()
    state["times"].append(now)
    fps = 0.0
    if len(state["times"]) >= 2:
        elapsed = state["times"][-1] - state["times"][0]
        fps = (len(state["times"]) - 1) / elapsed if elapsed > 0 else 0.0

    stats = f"Streaming FPS: {fps:.1f} | Device: {model.device.type.upper()}"
    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    return output_rgb, stats, state


def reset_stream_state(_: dict | None):
    """Reset temporal and timing state for webcam mode."""
    return _ensure_stream_state({}), "Stream state reset."


with gr.Blocks(title="Video Colorization") as demo:
    gr.Markdown("# Video Colorization Web UI")
    gr.Markdown("Use **Video File** for full-video processing, or **Realtime Webcam** for live streaming colorization.")

    with gr.Tab("Video File"):
        with gr.Row():
            with gr.Column():
                input_video = gr.Video(label="Input Video", sources=["upload"])
                model_dropdown = gr.Dropdown(choices=["eccv16", "siggraph17"], value="eccv16", label="Model")
                resolution_slider = gr.Slider(128, 512, value=256, step=32, label="Inference Resolution")
                temporal_alpha_slider = gr.Slider(
                    0.0,
                    1.0,
                    value=0.35,
                    step=0.05,
                    label="Temporal Alpha",
                    info="Lower values smooth more. 1.0 disables smoothing.",
                )
                split_checkbox = gr.Checkbox(value=True, label="Split Screen (gray | color)")
                quasi_checkbox = gr.Checkbox(
                    value=False,
                    label="Quasi Realtime File Playback",
                    info="Processes file with live preview pacing similar to CLI playback.",
                )
                quasi_speed_slider = gr.Slider(
                    0.25,
                    2.0,
                    value=1.0,
                    step=0.25,
                    label="Quasi Playback Speed",
                    info="1.0 matches source speed; >1.0 faster preview.",
                )
                run_btn = gr.Button("Process Video", variant="primary")

            with gr.Column():
                output_video = gr.Video(label="Colorized Output")
                output_stats = gr.Textbox(label="Processing Stats", lines=8)
                quasi_preview = gr.Image(label="Quasi Realtime Preview", type="numpy")

        run_btn.click(
            fn=run_offline_colorization,
            inputs=[
                input_video,
                model_dropdown,
                resolution_slider,
                temporal_alpha_slider,
                split_checkbox,
                quasi_checkbox,
                quasi_speed_slider,
            ],
            outputs=[output_video, output_stats, quasi_preview],
            show_progress="full",
            show_progress_on=[output_video],
        )

    with gr.Tab("Realtime Webcam"):
        stream_state = gr.State({})
        with gr.Row():
            with gr.Column():
                webcam_input = gr.Image(
                    label="Webcam Input",
                    sources=["webcam"],
                    type="numpy",
                    streaming=True,
                )
                stream_model = gr.Dropdown(choices=["eccv16", "siggraph17"], value="eccv16", label="Model")
                stream_resolution = gr.Slider(128, 512, value=256, step=32, label="Inference Resolution")
                stream_temporal_alpha = gr.Slider(
                    0.0,
                    1.0,
                    value=0.35,
                    step=0.05,
                    label="Temporal Alpha",
                )
                stream_split = gr.Checkbox(value=True, label="Split Screen (gray | color)")
                reset_btn = gr.Button("Reset Stream State")
                reset_msg = gr.Textbox(label="Stream Control", interactive=False)

            with gr.Column():
                webcam_output = gr.Image(label="Realtime Colorized Output", type="numpy")
                stream_stats = gr.Textbox(label="Realtime Stats", lines=2)

        webcam_input.stream(
            fn=stream_webcam_frame,
            inputs=[
                webcam_input,
                stream_model,
                stream_resolution,
                stream_temporal_alpha,
                stream_split,
                stream_state,
            ],
            outputs=[webcam_output, stream_stats, stream_state],
            show_progress="hidden",
        )

        reset_btn.click(fn=reset_stream_state, inputs=[stream_state], outputs=[stream_state, reset_msg])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
