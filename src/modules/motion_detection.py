import os
import cv2
import sys
import time
import logging

from ultralytics import YOLO
from collections import deque
from src.utils.video_processing import draw_text_with_black_bg

# logging
logger = logging.getLogger("MotionDetection")
logger.setLevel(logging.INFO)
formatter = logging.Formatter(
    '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Verify ONNX model or automatically download/export
MODEL_PT = "yolov8n.pt"
MODEL_ONNX = "yolov8n.onnx"

if not os.path.exists(MODEL_ONNX):
    logger.info(f"{MODEL_ONNX} not found, checking {MODEL_PT}...")

    if not os.path.exists(MODEL_PT):
        logger.info(f"{MODEL_PT} Not found. Downloading official template...")
        YOLO(MODEL_PT)  # descarga automática del modelo PT

    pt_model = YOLO(MODEL_PT)
    logger.info("Exporting model to ONNX...")
    pt_model.export(format="onnx", imgsz=640)
    logger.info(f"ONNX model generated: {MODEL_ONNX}")

# Load ONNX model
model = YOLO(MODEL_ONNX, task="detect")
CLASS_NAMES = model.names
logger.info("ONNX model successfully loaded")

class MotionDetection:
    FRAME_SKIP = 2

    def __init__(self):
        self.fps_queue = deque(maxlen=10)
        self.last_time = time.time()
        self._init_frame_skip()
        self.results = None

        self.model = model
        self.CLASS_NAMES = CLASS_NAMES

    def _init_frame_skip(self):
        """
        Initializes variables for frame skipping or selective processing.

        Functionality:
            - Sets up a list of process names to track or skip.
            - Initializes the current index in the process list.
            - Initializes a counter to keep track of processed frames.

        Attributes initialized:
            - self.process_names (list): Names of processing steps, e.g., ["detect"].
            - self.index (int): Current index in the process_names list.
            - self.counter (int): Counter for frames processed.
        """
        self.process_names = ["detect"]
        self.index = 0
        self.counter = 0

    def get_current_process(self, n=None):
        """
        Determines the current processing step based on a frame skipping strategy.

        Parameters:
            n (int, optional): Number of frames to skip before moving to the next process.
                               Defaults to self.FRAME_SKIP.

        Functionality:
            - If the counter is 0, returns the next process in `self.process_names`
              and resets the counter to `n`.
            - Advances the index circularly through `self.process_names`.
            - If the counter is not 0, decrements the counter and returns "no_process".

        Returns:
            str: The name of the current process to execute, or "no_process" if skipping.
        """
        if n is None:
            n = self.FRAME_SKIP
        if self.counter == 0:
            process = self.process_names[self.index]
            self.counter = n
            self.index = (self.index + 1) % len(self.process_names)
            return process
        self.counter -= 1
        return "no_process"

    def plot_custom(self, frame, results):
        """
        Draws bounding boxes and labels on the input frame based on detection results.

        Parameters:
            frame (numpy.ndarray): Input color image (BGR) to annotate.
            results (list): Detection results, expected to contain objects with 'boxes' attribute.
                            Each box should have xyxy coordinates, confidence, and class ID.

        Functionality:
            - Copies the input frame to avoid modifying the original.
            - Iterates over detected boxes:
                - Extracts coordinates, confidence, and class ID.
                - Maps class ID to a label using self.CLASS_NAMES (fallback to ID if not found).
                - Draws a green rectangle around each detected object.
                - Draws a filled rectangle for the label background.
                - Puts the text label above the bounding box.
            - Returns the annotated image.

        Returns:
            numpy.ndarray: Annotated image with bounding boxes and labels.
        """
        img = frame.copy()
        boxes = results[0].boxes if results else []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = self.CLASS_NAMES.get(cls_id, str(cls_id))
            text = f"{label} {conf:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - baseline), (x1 + tw, y1), (0, 255, 0), -1)
            cv2.putText(img, text, (x1, y1 - baseline),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return img

    def process_frame(self, frame, fps=None):
        """
        Processes a single frame for object detection, annotates it, and computes FPS.

        Parameters:
            frame (numpy.ndarray): Input color frame (BGR) from the video stream.
            fps (float, optional): Precomputed frames per second. If None, FPS is calculated automatically.

        Functionality:
            - Determines the current process using frame skipping logic.
            - Performs object detection using `self.model` if the process is "detect".
            - Annotates the frame with bounding boxes and labels using `plot_custom`.
            - Computes or updates the average FPS.
            - Draws the FPS on the annotated frame.
            - Logs the FPS and number of detections for monitoring.

        Returns:
            numpy.ndarray: Annotated frame with detection results and FPS overlay.
        """
        process_name = self.get_current_process()

        if process_name == "detect":
            self.results = self.model(frame, verbose=False)

        annotated_frame = self.plot_custom(frame, self.results)

        # Average FPS
        if fps is None:
            now = time.time()
            fps = 1 / (now - self.last_time)
            self.last_time = now
        self.fps_queue.append(fps)
        avg_fps = sum(self.fps_queue) / len(self.fps_queue)
        draw_text_with_black_bg(annotated_frame, f"FPS: {avg_fps:.1f}", (15, 30))

        # Logging
        logger.info(f"Processed frame | FPS: {avg_fps:.2f} | Detections: {len(self.results[0].boxes) if self.results else 0}")

        return annotated_frame
