import cv2
import math
import numpy as np
import collections
from ultralytics import YOLO
import os

def check_overlap(box1, box2):
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return False
    return True

class DogTracker:
    def __init__(self):
        self.history = collections.defaultdict(lambda: {
            "centroids": collections.deque(maxlen=10),
            "aspect_ratios": collections.deque(maxlen=10)
        })

    def update(self, track_id, bbox):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        ar = w / h if h > 0 else 0.0
        
        self.history[track_id]["centroids"].append((cx, cy))
        self.history[track_id]["aspect_ratios"].append(ar)
        
    def is_threat(self, track_id):
        hist = self.history[track_id]
        centroids = list(hist["centroids"])
        
        if len(centroids) < 3:
            return False, 0
            
        velocities = []
        for i in range(1, len(centroids)):
            dx = centroids[i][0] - centroids[i-1][0]
            dy = centroids[i][1] - centroids[i-1][1]
            velocities.append(math.hypot(dx, dy))
            
        accelerations = []
        for i in range(1, len(velocities)):
            accelerations.append(abs(velocities[i] - velocities[i-1]))
            
        max_accel = max(accelerations) if accelerations else 0.0
        
        ars = list(hist["aspect_ratios"])
        ar_var = np.var(ars) if len(ars) > 1 else 0.0
        
        ACCEL_THRESH = 15.0
        AR_VAR_THRESH = 0.05
        
        # Calculate risk score (0-100) based on how close/past thresholds the metrics are
        accel_score = min(100, (max_accel / ACCEL_THRESH) * 50)
        ar_score = min(100, (ar_var / AR_VAR_THRESH) * 50)
        risk_score = min(100, int(accel_score + ar_score))
        
        threat = max_accel > ACCEL_THRESH or ar_var > AR_VAR_THRESH
        return threat, risk_score

def main(source):
    tracker = DogTracker()
    cap = cv2.VideoCapture(source)
    
    # Reverting back to the single Vanilla YOLO26s model (trained on COCO)
    # COCO Class 0 = Person, Class 16 = Dog
    model = YOLO("yolo26s.pt")
    
    # Save output as a video file to avoid Qt/GUI crashing on Windows
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or math.isnan(fps):
        fps = 30.0
        
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))
    
    frame_count = 0
    show_gui = os.environ.get("SHOW_GUI", "0") == "1"
    print(f"Starting inference on {source}...")
    print("Saving processed output to 'output.mp4'.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Run inference using the single vanilla model
        results = model.track(frame, persist=True, classes=[0, 16], verbose=False)
        
        humans = []
        dogs = []
        
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()
            
            for box, cls, track_id in zip(boxes, clss, track_ids):
                if cls == 0:
                    humans.append(box)
                elif cls == 16:
                    dogs.append((track_id, box))
                    tracker.update(track_id, box)
                    
        for track_id, dog_box in dogs:
            overlap = False
            for h_box in humans:
                if check_overlap(dog_box, h_box):
                    overlap = True
                    break
                    
            threat = False
            risk_score = 0
            if overlap:
                threat, risk_score = tracker.is_threat(track_id)
                
            color = (0, 0, 255) if threat else (0, 255, 0)
            text_alert = "ALERT: ATTACK/THRASHING" if threat else "Safe"
            text_score = f"RISK SCORE: {risk_score}/100"
            
            x1, y1, x2, y2 = map(int, dog_box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            if overlap:
                # Display risk score above the alert when there is human-dog overlap
                cv2.putText(frame, text_score, (x1, y1 - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 3)
            
            cv2.putText(frame, text_alert, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 3)
            
        out.write(frame)
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames...")
            
        if show_gui:
            cv2.imshow("Dog Threat Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
    cap.release()
    out.release()
    if show_gui:
        cv2.destroyAllWindows()
    print("Inference completed! You can now watch 'output.mp4' on your host desktop.")

if __name__ == "__main__":
    import sys
    # Avoid Qt crash out-of-the-box in headless mode
    if os.environ.get("SHOW_GUI", "0") != "1":
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        
    source = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
    if source.isdigit():
        source = int(source)
    main(source)
