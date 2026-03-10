# Real-Time Video Colorization (PyTorch + OpenCV + Gradio)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![CUDA](https://img.shields.io/badge/CUDA-12.1-success)
![Gradio](https://img.shields.io/badge/Gradio-5.23.3-orange)

## Project Status
This project provides two working interfaces over the same colorization core:
- **CLI realtime app** (`main.py`) with threaded capture/inference/display.
- **Web app** (`gradio_app.py`) with `Video File` and `Realtime Webcam` modes.

Current capabilities:
- Richard Zhang pretrained models (`eccv16`, `siggraph17`) via bundled `colorizers` source.
- CUDA-first inference with automatic CPU fallback on OOM.
- Temporal smoothing (`--temporal-alpha`) to reduce flicker.
- Split-screen grayscale vs colorized output.
- Quasi-realtime file processing mode in Gradio with live preview.

## Demo
GIF placeholder: `docs/demo.gif`

## Architecture
```mermaid
flowchart LR
  A[Input Source\nWebcam or Video File] --> B[Preprocess\nBGR -> LAB, extract L]
  B --> C[PyTorch Model\nECCV16 or SIGGRAPH17]
  C --> D[Postprocess\nPred AB + L -> BGR]
  D --> E[Temporal Smoothing\nEMA blend]
  E --> F[Output\nDisplay / Save / Stream]
```

### CLI Threading Model
```mermaid
flowchart LR
  C1[Capture Thread] --> Q1[(capture_queue)]
  Q1 --> I1[Inference Thread]
  I1 --> Q2[(display_queue)]
  Q2 --> D1[Display Thread]
  D1 --> O1[Window + Optional Recording]
```

### Gradio Modes
```mermaid
flowchart TD
  U[Browser UI] --> M{Mode}
  M -->|Video File| F1[Batch or Quasi-Realtime File Processor]
  M -->|Realtime Webcam| W1[Frame Stream Processor]
  F1 --> V1[Colorized Output Video]
  F1 --> P1[Stats + Quasi Preview]
  W1 --> V2[Realtime Colorized Frames]
```

## Installation (Windows, Python 3.11)
1. Create and activate virtual environment:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

2. Install PyTorch CUDA 12.1 build:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

3. Install remaining dependencies:
```powershell
pip install -r requirements.txt
```

4. Optional checks:
```powershell
python -c "import torch; print('cuda:', torch.cuda.is_available())"
python -c "import gradio, cv2, numpy; print('deps-ok')"
```

## Usage

### CLI Realtime
```powershell
python main.py --source 0 --model eccv16 --resolution 256 --temporal-alpha 0.35
```

### CLI Video File
```powershell
python main.py --source "samples/input.mp4" --model siggraph17 --resolution 256 --temporal-alpha 0.25
```

### CLI Save Output
```powershell
python main.py --source 0 --save --output output.mp4
```

### Gradio Web App
```powershell
python gradio_app.py
```
Open: `http://127.0.0.1:7860`

## Gradio Guide

### Video File tab
- Input: upload video file.
- Options: model, resolution, temporal alpha, split-screen.
- `Quasi Realtime File Playback`:
  - ON: live preview and incremental stats while processing.
  - OFF: full batch processing then final output.
- `Quasi Playback Speed`: pacing multiplier for preview updates.

### Realtime Webcam tab
- Browser webcam stream is colorized frame-by-frame.
- Uses same model options and temporal smoothing.
- `Reset Stream State` clears temporal/FPS history.

## CLI Arguments
- `--source`: webcam index or video file path (default `0`)
- `--resolution`: longest-side resize before inference (default `256`)
- `--save`: enable recording
- `--output`: output file path (default `output.mp4`)
- `--model`: `eccv16` or `siggraph17` (default `eccv16`)
- `--temporal-alpha`: `[0,1]` smoothing factor (default `0.35`)
  - Lower = smoother but can ghost
  - `1.0` = smoothing disabled

## Performance Benchmark
Run:
```powershell
python benchmark.py --model eccv16 --resolution 256 --frames 100
```

| Model | Device | Resolution | FPS |
|---|---|---:|---:|
| eccv16 | CPU | 256 | TBD |
| eccv16 | GPU (CUDA) | 256 | TBD |
| siggraph17 | CPU | 256 | TBD |
| siggraph17 | GPU (CUDA) | 256 | TBD |

## Project Structure
```text
video-colorization/
|-- main.py
|-- gradio_app.py
|-- benchmark.py
|-- requirements.txt
|-- README.md
|-- colorizers/
|-- scripts/
|   `-- benchmark.py
`-- src/
    |-- __init__.py
    |-- app.py
    |-- state.py
    |-- model_wrapper.py
    |-- video_processor.py
    |-- capture_worker.py
    |-- inference_worker.py
    `-- display_worker.py
```

## Known Notes
- First run may download model weights from upstream URLs used in `colorizers`.
- If Gradio output playback fails in browser, the processor falls back to ffmpeg H.264 transcode.
- Console `manifest.json` 404s can appear from browser extensions and are usually unrelated to app logic.
- Vendored `colorizers` source origin: https://github.com/richzhang/colorization
