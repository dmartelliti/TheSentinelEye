import cv2
import sys
import numpy as np
import logging
from collections import deque
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas


# Logging
logger = logging.getLogger("StructuralStability")
logger.setLevel(logging.INFO)
formatter = logging.Formatter(
    '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


class StructuralStability:
    def __init__(self, history_size=100, fps=30, patch_size=15):
        logger.info("Inicializando módulo StructuralStability")

        self.HISTORY_SIZE = history_size
        self.FPS = fps
        self.PATCH_SIZE = patch_size

        self.lk_params = dict(
            winSize=(21,21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        )

        self.first_frame = None
        self.motion_x_hist = deque(maxlen=self.HISTORY_SIZE)
        self.motion_y_hist = deque(maxlen=self.HISTORY_SIZE)

        self.prev_gray = None
        self.prev_bgr = None
        self.p0 = None
        self.patches_prev_bgr = None
        self.roi = None
        self.ignore = None
        self.template_gray = None
        self.attempts_recover_roi = 0

        # Embedded graph figure
        self.fig, self.ax = plt.subplots(figsize=(5,2), dpi=120)
        self.canvas = FigureCanvas(self.fig)
        self.ax.set_ylim(-10,10)
        self.ax.set_title("Global Motion", fontsize=8)
        self.ax.set_ylabel("Pixels", fontsize=6)
        self.ax.set_xlabel("Frame", fontsize=6)
        self.line1, = self.ax.plot([], [], label="dx")
        self.line2, = self.ax.plot([], [], label="dy")
        self.ax.legend(fontsize=6)

        logger.info("Module initialized correctly")

    def get_plot_image(self):
        self.canvas.draw()
        buf = self.canvas.buffer_rgba()
        img = np.asarray(buf)
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        return img

    @staticmethod
    def detect_features(gray, roi, max_corners=80, quality=0.01, min_dist=5):
        """
        Detects feature points within a specific region of a grayscale image
        using the Shi–Tomasi method (cv2.goodFeaturesToTrack).

        Parameters:
            gray (numpy.ndarray): Grayscale image.
            roi (tuple): Region of interest in the format (x, y, w, h).
            max_corners (int, optional): Maximum number of points to detect. Default: 80.
            quality (float, optional): Minimum quality level for detected corners. Default: 0.01.
            min_dist (float, optional): Minimum distance between detected points. Default: 5.

        Functionality:
            - Extracts the region of interest.
            - Applies goodFeaturesToTrack to detect corners.
            - Adjusts the coordinates to the global image space by adding the offset (x, y).

        Returns:
            numpy.ndarray: Array with absolute coordinates of detected points (N, 1, 2).
            None: If no points are detected in the region.
        """
        x, y, w, h = roi
        roi_gray = gray[y:y+h, x:x+w]
        corners = cv2.goodFeaturesToTrack(
            roi_gray,
            maxCorners=max_corners,
            qualityLevel=quality,
            minDistance=min_dist
        )
        if corners is None:
            return None
        corners[:,0,0] += x
        corners[:,0,1] += y
        return corners

    @staticmethod
    def extract_patches(points, image, patch_size=7):
        """
        Extracts square patches around given points from an image.

        Parameters:
            points (numpy.ndarray): Array of points with shape (N, 1, 2) representing (x, y) coordinates.
            image (numpy.ndarray): Input image from which patches are extracted.
            patch_size (int, optional): Size of the square patch (patch_size x patch_size). Default: 7.

        Functionality:
            - For each point, extracts a square patch centered at the point.
            - Handles boundary conditions by padding with zeros if the patch extends outside the image.
            - Supports color images (3 channels).

        Returns:
            numpy.ndarray: Array of patches with shape (N, patch_size, patch_size, 3), dtype uint8.
        """
        N = points.shape[0]
        r = patch_size // 2
        patches = np.zeros((N, patch_size, patch_size, 3), dtype=np.uint8)

        for i, pt in enumerate(points):
            x, y = int(pt[0, 0]), int(pt[0, 1])
            x1, x2 = x - r, x + r + 1
            y1, y2 = y - r, y + r + 1
            img_h, img_w = image.shape[:2]
            ix1, iy1 = max(x1, 0), max(y1, 0)
            ix2, iy2 = min(x2, img_w), min(y2, img_h)
            px1, py1 = ix1 - x1, iy1 - y1
            px2, py2 = px1 + (ix2 - ix1), py1 + (iy2 - iy1)
            patch = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
            patch[py1:py2, px1:px2] = image[iy1:iy2, ix1:ix2]
            patches[i] = patch

        return patches

    @staticmethod
    def update_status_with_bounds(points, image_shape, st):
        """
        Updates the status of tracked points based on image boundaries.

        Parameters:
            points (numpy.ndarray): Array of points with shape (N, 1, 2) representing (x, y) coordinates.
            image_shape (tuple): Shape of the image (H, W, C) or (H, W).
            st (numpy.ndarray): Status array from previous tracking (e.g., from Lucas-Kanade), shape (N, 1).

        Functionality:
            - Checks if each point lies within the image boundaries.
            - Combines the previous tracking status with boundary check.
            - A point is considered valid only if it was already valid and remains inside the image.

        Returns:
            numpy.ndarray: Updated status array (N, 1), dtype uint8, where 1 indicates a valid point.
        """
        H, W = image_shape[:2]

        pts = points.reshape(-1, 2)
        xs = pts[:, 0]
        ys = pts[:, 1]

        inside_x = (xs >= 0) & (xs < W)
        inside_y = (ys >= 0) & (ys < H)
        inside_mask = inside_x & inside_y

        # Convert st to booleans to combine
        st_bool = st.reshape(-1).astype(bool)

        # A period is valid only if:
        #  - it was already valid according to LK
        #  - and it is within the image
        st_updated = (st_bool & inside_mask).astype(np.uint8).reshape(-1, 1)

        return st_updated

    @staticmethod
    def patch_similarity(patches_ref, patches_new):
        """
        Computes similarity scores between corresponding image patches using normalized cross-correlation.

        Parameters:
            patches_ref (numpy.ndarray): Array of reference patches with shape (N, H, W, 3).
            patches_new (numpy.ndarray): Array of new patches to compare with reference, same shape as patches_ref.

        Functionality:
            - Converts each patch to grayscale.
            - Normalizes each patch by subtracting the mean and dividing by the standard deviation.
            - Computes a similarity score for each pair of patches as the average of the element-wise product
              (i.e., normalized cross-correlation).

        Returns:
            numpy.ndarray: Array of similarity scores of length N, dtype float. Higher values indicate greater similarity.
        """
        N = patches_ref.shape[0]
        scores = np.zeros(N, dtype=float)

        for i in range(N):
            ref = cv2.cvtColor(patches_ref[i].astype(np.float32), cv2.COLOR_BGR2GRAY)
            new = cv2.cvtColor(patches_new[i].astype(np.float32), cv2.COLOR_BGR2GRAY)
            ref -= ref.mean()
            new -= new.mean()
            score = np.sum((ref/(ref.std()+1e-6))*(new/(new.std()+1e-6))) / ref.size
            scores[i] = score

        return scores

    @staticmethod
    def calcOpticalFlowPyrLK_masked(prev_gray, gray, p0, ignore_mask=None, **lk_params):
        """
        Computes the Lucas-Kanade optical flow while optionally ignoring certain points using a mask.

        Parameters:
            prev_gray (numpy.ndarray): Previous grayscale image.
            gray (numpy.ndarray): Current grayscale image.
            p0 (numpy.ndarray): Initial points to track, shape (N, 1, 2).
            ignore_mask (numpy.ndarray, optional): Boolean mask of shape (N, 1). True values indicate points to ignore. Default: None.
            **lk_params: Additional parameters passed to cv2.calcOpticalFlowPyrLK (e.g., winSize, maxLevel, criteria).

        Functionality:
            - If ignore_mask is None, calls cv2.calcOpticalFlowPyrLK directly on all points.
            - If ignore_mask is provided, filters out points marked to ignore.
            - Handles the case where no points are valid by returning empty arrays.
            - Inserts the tracked positions, status, and errors back into full arrays aligned with the original points.

        Returns:
            tuple:
                - p1_full (numpy.ndarray): Updated points of shape (N, 1, 2).
                - st_full (numpy.ndarray): Status array of shape (N, 1), dtype uint8. 1 indicates valid tracking.
                - err_full (numpy.ndarray): Tracking error for each point, shape (N, 1), dtype float32.
        """
        N = len(p0)

        # If you don't have a mask, call normally.
        if ignore_mask is None:
            try:
                return cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk_params)
            except Exception as e:
                print("Error en calcOpticalFlowPyrLK:", e)
                raise

        ignore_mask = ignore_mask.reshape(-1)

        # Filter points
        use_mask = ~ignore_mask
        p0_filtered = p0[use_mask]

        # If there are no valid points, return empty arrays
        if len(p0_filtered) == 0:
            p1_full = np.zeros((N, 1, 2), dtype=np.float32)
            st_full = np.zeros((N, 1), dtype=np.uint8)
            err_full = np.zeros((N, 1), dtype=np.float32)
            return p1_full, st_full, err_full

        # Run LK only with valid points

        p1_filtered, st_filtered, err_filtered = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            gray,
            p0_filtered,
            None,
            **lk_params
        )

        p1_full = p0.copy()
        st_full = np.ones((N, 1), dtype=np.uint8)
        err_full = np.zeros((N, 1), dtype=np.float32)

        # Insert results in the corresponding positions
        p1_full[use_mask] = p1_filtered
        st_full[use_mask] = st_filtered
        err_full[use_mask] = err_filtered

        return p1_full, st_full, err_full

    @staticmethod
    def recover_roi(frame, roi, template_gray, thresh=0.65):
        """
        Recovers or updates a region of interest (ROI) in a frame using template matching.

        Parameters:
            frame (numpy.ndarray): Current color image (BGR).
            roi (list or tuple): Current ROI in the format [x, y, w, h].
            template_gray (numpy.ndarray): Grayscale template of the object to track.
            thresh (float, optional): Correlation threshold for updating the ROI. Default: 0.65.

        Functionality:
            - Converts the input frame to grayscale.
            - Performs template matching using normalized cross-correlation (TM_CCOEFF_NORMED).
            - If the maximum correlation exceeds the threshold, updates the ROI position.
            - Otherwise, keeps the ROI unchanged.

        Returns:
            tuple:
                - new_roi (list): Updated ROI [x, y, w, h].
                - max_val (float): Maximum correlation value obtained.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Template matching (CCOEFF = robust)
        res = cv2.matchTemplate(gray, template_gray, cv2.TM_CCOEFF_NORMED)

        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

        # If correlation is sufficiently high → update ROI
        if max_val > thresh:
            new_x, new_y = max_loc
            return [new_x, new_y, template_gray.shape[1], template_gray.shape[0]], max_val

        # Otherwise → keep current ROI
        return roi, max_val

    @staticmethod
    def combine_motion(dx_hist, dy_hist):
        """
        Computes the combined motion magnitude from horizontal and vertical motion components.

        Parameters:
            dx_hist (array-like): Array or list of horizontal displacements.
            dy_hist (array-like): Array or list of vertical displacements.

        Functionality:
            - Converts inputs to NumPy arrays.
            - Computes the Euclidean magnitude of motion for each pair of displacements:
              sqrt(dx^2 + dy^2).

        Returns:
            numpy.ndarray: Array of combined motion magnitudes.
        """
        dx, dy = np.array(dx_hist), np.array(dy_hist)
        return np.sqrt(dx**2 + dy**2)

    @staticmethod
    def detect_vibration(signal, fps):
        """
        Detects the dominant vibration frequency and amplitude from a 1D signal using FFT.

        Parameters:
            signal (array-like): Input signal values.
            fps (float): Sampling rate of the signal in Hz (frames per second).

        Functionality:
            - Ignores signals with fewer than 20 samples.
            - Removes the mean from the signal to center it.
            - Computes the FFT and corresponding frequencies.
            - Selects frequencies above 0.1 Hz.
            - Finds the frequency with the maximum amplitude.
            - Returns None if the peak amplitude is below a threshold (2).

        Returns:
            tuple:
                - peak_freq (float or None): Dominant frequency in Hz.
                - peak_amp (float or None): Amplitude of the dominant frequency.
        """
        if signal is None or len(signal) < 20:
            return None, None

        sig = np.array(signal) - np.mean(signal)
        N = len(sig)

        fft_vals = np.fft.rfft(sig)
        fft_freqs = np.fft.rfftfreq(N, d=1.0 / fps)
        amps = np.abs(fft_vals)

        valid = np.where(fft_freqs > 0.1)
        fft_freqs, amps = fft_freqs[valid], amps[valid]

        if len(amps) == 0:
            return None, None

        idx = np.argmax(amps)
        peak_freq, peak_amp = fft_freqs[idx], amps[idx]

        if peak_amp < 2:
            return None, None

        return peak_freq, peak_amp

    def attempt_recover_roi(self, frame, prev_gray):
        """
        Detects feature points in the given frame and initializes the ROI and template.

        Parameters:
            frame (np.ndarray): Input BGR frame.
            prev_gray (np.ndarray): Grayscale version of the frame.

        Returns:
            tuple:
                success (bool): True if points detected and ROI/template initialized, False otherwise.
                roi (list): [x, y, w, h] of detected ROI.
                p0 (np.ndarray): Detected feature points.
                template_gray (np.ndarray): Grayscale template extracted from ROI.
        """
        full_h, full_w = prev_gray.shape
        p0 = self.detect_features(prev_gray, roi=(0, 0, full_w, full_h))

        if p0 is None or len(p0) == 0:
            logger.error("No points detected in the frame")
            return None, None, None

        xs = p0[:, 0, 0]
        ys = p0[:, 0, 1]
        roi = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())]

        # Save initial template
        template = frame[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]].copy()
        template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

        logger.info(f"ROI initialized: {roi}, points detected: {len(p0)}")
        return roi, p0, template_gray

    def process_frame(self, frame):
        """
        Processes a single video frame to track motion, update ROI, and detect vibration.

        Parameters:
            frame (numpy.ndarray): Input color frame (BGR) from the video stream.

        Functionality:
            - Initializes tracking on the first frame by detecting features and computing the initial ROI.
            - Extracts patches around detected points for template matching.
            - If points are lost, attempts to recover the ROI using template matching.
            - Tracks points using Lucas-Kanade optical flow (with optional masking).
            - Updates points' status and filters them based on patch similarity.
            - Computes the average displacement (dx, dy) to update ROI position.
            - Draws tracked points (green for reliable, red for ignored) and ROI rectangle on the frame.
            - Updates real-time plots of motion history.
            - Detects dominant vibration frequency and amplitude from the combined motion signal.
            - Annotates the frame with vibration information.
            - Updates internal state variables for the next frame.

        Returns:
            numpy.ndarray: Annotated frame with ROI, tracked points, plots, and vibration information.
        """
        logger.debug("Processing new frame")

        if self.first_frame is None or self.attempts_recover_roi > 150:
            logger.info("Processing first frame, initializing ROI and points")

            self.first_frame = frame.copy()

            self.prev_gray = cv2.cvtColor(self.first_frame, cv2.COLOR_BGR2GRAY)

            # Compute initial ROI
            full_h, full_w = self.prev_gray.shape
            self.p0 = self.detect_features(self.prev_gray, roi=(0, 0, full_w, full_h))
            if self.p0 is None or len(self.p0) == 0:
                logger.error("No points detected in the first frame")
                self.first_frame = None
                return frame

            xs = self.p0[:, 0, 0]
            ys = self.p0[:, 0, 1]
            self.roi = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())]

            # Save initial template
            template = (
                self.first_frame[self.roi[1]:self.roi[1] + self.roi[3], self.roi[0]:self.roi[0] + self.roi[2]].copy())
            self.template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

            self.patches_prev_bgr = self.extract_patches(self.p0, self.first_frame, patch_size=self.PATCH_SIZE)
            logger.info(f"First frame initialized. Initial ROI: {self.roi}, points detected: {len(self.p0)}")

        bgr = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Re-detect features if points are insufficient
        if self.p0 is None or len(self.p0) < 15:
            logger.warning("Insufficient points, attempting to recover ROI")
            self.roi, score = self.recover_roi(frame, self.roi, self.template_gray)
            if score < 0.65:
                self.attempts_recover_roi += 1
                logger.warning("ROI recovery failed, skipping frame")
                return frame

            self.p0 = self.detect_features(gray, self.roi)
            if self.p0 is None:
                logger.warning("No points detected during re-detection")
                return frame

            self.patches_prev_bgr = self.extract_patches(self.p0, frame, patch_size=self.PATCH_SIZE)
            self.prev_gray = gray.copy()

        # Optical Flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.p0, None,  **self.lk_params)
        # p1, st, err = self.calcOpticalFlowPyrLK_masked(self.prev_gray, gray, self.p0, ignore_mask=None, **self.lk_params)
        if sum(np.array(st).squeeze()):
            logger.debug("Optical flow OK, updating points")
            st = self.update_status_with_bounds(p1, bgr.shape, st)
            good_new = p1[st == 1]
            good_old = self.p0[st == 1]

            self.patches_prev_bgr = self.patches_prev_bgr[np.array(st).squeeze() == 1]
            patches_bgr = self.extract_patches(good_new.reshape(-1, 1, 2), bgr, patch_size=self.PATCH_SIZE)
            patch_scores = self.patch_similarity(self.patches_prev_bgr, patches_bgr)

            self.ignore = patch_scores < 0.6
            good_new[self.ignore] = good_old[self.ignore]
            patches_bgr[self.ignore] = self.patches_prev_bgr[self.ignore]

            # Compute displacement
            movement = good_new - good_old
            dx, dy = np.mean(movement, axis=0)
            self.motion_x_hist.append(dx)
            self.motion_y_hist.append(dy)
            logger.debug(f"Detected motion dx={dx:.3f}, dy={dy:.3f}")

            # Update ROI
            self.roi[0] += int(dx)
            self.roi[1] += int(dy)
            self.roi[0] = max(0, min(self.roi[0], frame.shape[1] - self.roi[2]))
            self.roi[1] = max(0, min(self.roi[1], frame.shape[0] - self.roi[3]))

            logger.debug(f"Updated ROI to {self.roi}")
        else:
            good_new, good_old = self.p0, self.p0
            patches_bgr = self.patches_prev_bgr

        # Draw points
        for (nx, ny) in good_new[~self.ignore]:
            cv2.circle(frame, (int(nx), int(ny)), 3, (0, 255, 0), -1)
        for (nx, ny) in good_new[self.ignore]:
            cv2.circle(frame, (int(nx), int(ny)), 3, (0, 0, 255), -1)

        # Update plots
        self.line1.set_ydata(self.motion_x_hist)
        self.line1.set_xdata(np.arange(len(self.motion_x_hist)))
        self.line2.set_ydata(self.motion_y_hist)
        self.line2.set_xdata(np.arange(len(self.motion_y_hist)))
        self.ax.relim()
        self.ax.autoscale_view()
        plot_img = cv2.resize(self.get_plot_image(), (1000, 200))
        frame[10:10 + plot_img.shape[0], 10:10 + plot_img.shape[1]] = plot_img

        # Detect vibration
        combined_signal = self.combine_motion(self.motion_x_hist, self.motion_y_hist)
        freq, amp = self.detect_vibration(combined_signal, self.FPS)
        if freq is not None:
            logger.info(f"Detected vibration: frequency={freq:.2f}Hz, amplitude={amp:.1f}")
            cv2.putText(frame, f"Vibration: {freq:.2f} Hz (amp={amp:.1f})",
                        (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2, cv2.LINE_AA)

        # Draw ROI
        cv2.rectangle(frame,
                      (self.roi[0], self.roi[1]),
                      (self.roi[0] + self.roi[2], self.roi[1] + self.roi[3]),
                      (255, 0, 0), 2)

        # Update state
        self.prev_gray = gray.copy()
        self.patches_prev_bgr = patches_bgr.copy()
        self.p0 = good_new.reshape(-1, 1, 2)

        return frame

    def process_stream_camera(self, camera_index=0):
        """
        Captures video from a camera and processes frames in real-time using process_frame.

        Parameters:
            camera_index (int): Index of the camera (default 0 for the default laptop camera).

        Returns:
            None
        """
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_index}")
            return

        logger.info(f"Starting real-time camera processing on camera {camera_index}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Failed to grab frame from camera")
                    break

                # Process the frame using your existing method
                processed_frame = self.process_frame(frame)

                # Show the processed frame
                cv2.imshow("Real-time Structural Stability", processed_frame)

                # Exit on 'Esc' key
                if cv2.waitKey(1) & 0xFF == 27:
                    logger.info("Exit signal received. Closing camera stream.")
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera stream closed.")


if __name__ == '__main__':
    modulo = StructuralStability()
    modulo.process_stream_camera(camera_index=0)
