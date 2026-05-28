# Real-Time Canine Threat & Overlap Detection

This project implements a robust bounding box kinematic tracking system to identify aggressive dog behaviors and alert users to potential human-canine conflicts. It utilizes an optimized YOLO26s model (fine-tuned on a merged dataset of Oxford-IIIT and Detection Dogs) combined with mathematical heuristics to detect sudden acceleration, rapid aspect-ratio variance (thrashing), and dangerous spatial overlaps.

The repository includes both the inference scripts for threat detection and the complete training pipeline used to fine-tune the models.

## Demo Output

You can watch the system track the dog and human simultaneously, calculating speed and overlap in real-time:

[**▶️ Click Here to Watch the Demo Video (output.mp4)**](output.mp4)

*(Note: Click the link above to view the processed video directly on GitHub).*

---

## Features

### 1. Multi-Subject Tracking
The system actively tracks both `person` and `dog` classes using persistent IDs. It calculates the centroid of both bounding boxes across every frame, maintaining a spatial history to understand their movement vectors.

### 2. Kinematic Behavior Logic
By keeping a 10-frame history of the dog's movement, the system calculates physical behavior using raw mathematics:
- **Acceleration**: Detects sudden lunges by measuring velocity spikes (trigger threshold: `> 15.0 px/frame²`).
- **Thrashing**: Detects violent shaking or erratic movement by calculating bounding box aspect-ratio variance (trigger threshold: `> 0.05`).

### 3. Human-Dog Overlap Alerts & Risk Score
The core safety feature is spatial intersection logic. The system continuously calculates the intersection area between human bounding boxes and dog bounding boxes. 
- If an intersection occurs, the system calculates a **Risk Score (0-100)** based on the acceleration and aspect ratio variance of the dog.
- If the overlap occurs while the dog exhibits high acceleration or thrashing (surpassing safe thresholds), the system immediately flags the dog as an **"ALERT: ATTACK/THRASHING"** threat and displays the risk score in red.
- If the overlap occurs without erratic behavior, it monitors the interaction safely.

### 4. GPU Accelerated
Runs entirely within an isolated NVIDIA CUDA Docker container to ensure maximum FPS without bogging down edge-device CPUs.

---

## How to Run (Using Docker)

To avoid dependency conflicts and ensure GPU acceleration, this project is designed to run via Docker.

### Prerequisites
1. [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
2. NVIDIA Container Toolkit for GPU support.

### Running Inference

1. Place your target video file in the project root directory.
2. Run the following command (replace `your_video.mp4` with your filename):

```bash
docker-compose run --rm trainer python detect_threat.py your_video.mp4
```

### Training Pipeline
If you wish to fine-tune the models yourself:
1. Ensure your datasets are placed in the `datasets` directory.
2. Run the dataset preparation scripts to merge formats.
3. Train using Docker:
```bash
docker-compose run --rm trainer python train_all_models.py
```

### Output
Because GUI popups (`cv2.imshow`) can cause crashes in headless container environments, the script is designed to safely process the video headlessly. 

Upon completion, it will overwrite the **`output.mp4`** file in the root directory containing the tracking visuals and the "Safe/ALERT" bounding boxes.
