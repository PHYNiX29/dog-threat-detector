# Zero-Training Dog Threat Detection

This project implements a zero-training, real-time bounding box kinematic tracking system to identify dog threats (attacks or thrashing behavior). It utilizes a pre-trained YOLO model combined with mathematical heuristics to detect sudden acceleration or rapid aspect-ratio variance.

## Features
- **Zero-Training Required**: Uses pre-trained COCO weights (`yolo11m.pt`).
- **Kinematic Logic**: Tracks centroid velocity and bounding box aspect ratios over a 10-frame history.
- **GPU Accelerated**: Runs entirely within an isolated NVIDIA CUDA Docker container.

## How to Run (Using Docker)

To avoid dependency conflicts and ensure GPU acceleration, this project is designed to run via Docker.

### Prerequisites
1. [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
2. (Optional but Recommended) NVIDIA Container Toolkit for GPU support.

### Running Inference

1. Place your target video file in the project root directory.
2. Run the following command (replace `your_video.mp4` with your filename):

```bash
docker-compose run --rm detector python detect_threat.py your_video.mp4
```

> **Note**: If you want to run it in the background, use the detached flag (`-d`) and give it a name:
> ```bash
> docker-compose run -d --name dog-detector detector python detect_threat.py your_video.mp4
> ```
> You can then view the logs in real-time with: `docker logs -f dog-detector`

### Output
Because GUI popups (`cv2.imshow`) can cause crashes in headless container environments (like WSL/Windows without X11 properly configured), the script is designed to safely process the video headlessly. 

Upon completion, it will generate a new **`output.mp4`** file in the root directory containing the tracking visuals and "Safe/ALERT" bounding boxes.
