# Real-Time Video Colorization (PyTorch + OpenCV)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![CUDA](https://img.shields.io/badge/CUDA-12.1-success)

## Project Description
This project colorizes grayscale luminance from live webcam/video frames in real time using Richard Zhang's pretrained models (`eccv16` or `siggraph17`) from the `colorizers` package.

Pipeline per frame:
1. Convert frame to LAB and extract `L` channel.
2. Run PyTorch model to predict `A/B` channels.
3. Reconstruct full LAB image and convert back to color.
4. Display result with FPS overlay.

## Demo
GIF placeholder: `docs/demo.gif`

## Features
- Webcam or file input via `--source`
- CUDA inference when available, CPU fallback otherwise
- Automatic CUDA out-of-memory fallback to CPU
- Three-thread pipeline:
  - Capture thread
  - Inference thread
  - Display thread
- Split-screen output (left grayscale, right colorized)
- Keyboard controls:
  - `q`: quit
  - `g`: toggle grayscale vs colorized
  - `s`: toggle split screen on/off
  - `r`: start/stop recording (when `--save` is enabled)
  - `f`: cycle file playback speed (`1.0x -> 1.5x -> 2.0x -> 3.0x -> 4.0x`)
- Robust handling for invalid source and dropped frames

## Tech Stack
- Python 3.11
- PyTorch + Torchvision (CUDA 12.1 wheels)
- OpenCV
- Bundled Richard Zhang `colorizers` source (vendored from GitHub)
- scikit-image (LAB reconstruction)

## Installation (Windows, Python 3.11)
1. Create and activate virtual environment:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version  # should print Python 3.11.x
```

2. Install PyTorch for CUDA 12.1 (required command):
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

If you see `No matching distribution found for torch`, your venv is likely using a different Python version (for example Python 3.14). Recreate the venv with `py -3.11` as shown above.

3. Install remaining pinned dependencies:
```powershell
pip install -r requirements.txt
```

Note: `colorizers` is included directly in this repository under `colorizers/` because it is not reliably available as a pip package for this setup.

4. Confirm CUDA is visible (optional):
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## Usage
### Webcam (default source=0)
```powershell
python main.py
```

### Webcam with SIGGRAPH17
```powershell
python main.py --source 0 --model siggraph17 --resolution 256
```

### Reduce flicker with temporal smoothing
```powershell
python main.py --source "samples/input.mp4" --model siggraph17 --temporal-alpha 0.25
```

### Video file input
```powershell
python main.py --source "samples/input.mp4" --model eccv16
```

### Save output video
```powershell
python main.py --source 0 --save --output output.mp4
```

### CLI help
```powershell
python main.py --help
```

## CLI Arguments
- `--source` webcam index or video file path (default: `0`)
- `--resolution` resize longest side before inference (default: `256`)
- `--save` enable output recording
- `--output` output file path (default: `output.mp4`)
- `--model` `eccv16` or `siggraph17` (default: `eccv16`)
- `--temporal-alpha` temporal smoothing factor in `[0,1]` (default: `0.35`)
  - Lower values reduce flicker more but add more trailing/ghosting.
  - `1.0` disables temporal smoothing.

## Performance Benchmarks (GTX 1650 Super 4GB)
Run benchmark script:
```powershell
python scripts/benchmark.py --model eccv16 --resolution 256 --frames 100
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
|-- requirements.txt
|-- README.md
|-- scripts/
|   `-- benchmark.py
`-- src/
    |-- __init__.py
    |-- app.py
    |-- state.py
    |-- model_wrapper.py
    |-- capture_worker.py
    |-- inference_worker.py
    `-- display_worker.py
```

## Notes
- On first run, `colorizers` may download model weights automatically.
- `eccv16` is usually faster; `siggraph17` may produce richer colors.
- For best real-time performance on 4GB VRAM, keep `--resolution` at `256`.
- Video file sources are paced at real-time (`1.0x`) by default; press `f` to speed up playback.
- Webcam mode is unchanged and always runs as live input.
- Vendored source origin: https://github.com/richzhang/colorization (folder: `colorizers/`).
