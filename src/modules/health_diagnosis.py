import cv2
import sys
import time
import numpy as np
import logging

from src.utils.video_processing import draw_text_with_black_bg


logger = logging.getLogger("HealthDiagnosis")
logger.setLevel(logging.INFO)
formatter = logging.Formatter(
    '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


class HealthDiagnosis:
    def __init__(self):
        self.tenengrad_ema = None
        self.prev_gray_cache = None

        self.blur_score = 1.
        self.diffuse_score = 1.
        self.low_light_score = 1.

        self.index = 0
        self.counter = 0

    @staticmethod
    def _norm(value, low, high):
        """
        Normalizes a value to the range [0, 1] based on a specified minimum and maximum.

        Parameters:
            value (float): The value to normalize.
            low (float): Minimum expected value.
            high (float): Maximum expected value.

        Functionality:
            - Clips the normalized result to ensure it stays within [0, 1].
            - Adds a small epsilon to avoid division by zero.

        Returns:
            float: Normalized value in the range [0, 1].
        """
        return float(np.clip((value - low) / (high - low + 1e-8), 0, 1))

    @staticmethod
    def variance_of_laplacian(image):
        """
        Computes the variance of the Laplacian of an image, often used as a measure of sharpness.

        Parameters:
            image (numpy.ndarray): Input grayscale image.

        Functionality:
            - Applies the Laplacian operator to detect edges.
            - Computes the variance of the resulting Laplacian, which quantifies the amount of detail or focus.
            - Higher variance indicates a sharper image; lower variance indicates blur.

        Returns:
            float: Variance of the Laplacian, representing image sharpness.
        """
        return cv2.Laplacian(image, cv2.CV_32F).var()

    def tenengrad_normalized(self, img, ksize=3):
        """
        Computes the normalized Tenengrad focus measure for an image, indicating sharpness.

        Parameters:
            img (numpy.ndarray): Input image (grayscale or BGR).
            ksize (int, optional): Kernel size for the Sobel operator. Default is 3.

        Functionality:
            - Converts the image to grayscale if it is in color.
            - Computes the Sobel gradients in x and y directions.
            - Calculates the Tenengrad energy (sum of squared gradients) and averages over all pixels.
            - Updates an exponential moving average (EMA) of the Tenengrad score for normalization.
            - Computes a normalized sharpness score using an exponential function.
            - Clips the final score to [0, 1].

        Returns:
            float: Normalized Tenengrad sharpness score in the range [0, 1], where higher values indicate sharper images.
        """
        type_var = cv2.CV_32F

        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        sobelx = cv2.Sobel(img, type_var, 1, 0, ksize=ksize)
        sobely = cv2.Sobel(img, type_var, 0, 1, ksize=ksize)
        T = sobelx**2 + sobely**2

        raw_score = float(np.sum(T) / (img.shape[0] * img.shape[1]))

        if self.tenengrad_ema is None:
            self.tenengrad_ema = raw_score

        self.tenengrad_ema = 0.9 * self.tenengrad_ema + 0.1 * raw_score
        norm_score = 1 - np.exp(-raw_score / (self.tenengrad_ema + 1e-8))
        return float(np.clip(norm_score, 0, 1))

    @staticmethod
    def detect_diffuse_occlusion(img, block_size=128):
        """
            Estimates the likelihood of diffuse occlusion in an image based on sharpness,
        dynamic range, and contrast.

        Parameters:
            img (numpy.ndarray): Input image (grayscale or BGR).
            block_size (int, optional): Size of blocks for local Laplacian variance calculation. Default is 128.

        Functionality:
            - Converts the image to grayscale if it is in color.
            - Divides the image into blocks and computes the Laplacian variance for each block to measure local sharpness.
            - Computes a normalized sharpness score from the mean Laplacian variance.
            - Calculates the histogram-based dynamic range of pixel intensities.
            - Computes normalized global contrast from the standard deviation of pixel values.
            - Combines sharpness, dynamic range, and contrast with weights (0.4, 0.3, 0.3) to produce a final occlusion score.
            - Clips the final score to [0, 1].

        Returns:
            float: Normalized score in the range [0, 1], where higher values indicate stronger diffuse occlusion.
        """

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        h, w = gray.shape
        lap_scores = []

        for y in range(0, h, block_size):
            for x in range(0, w, block_size):
                block = gray[y:y+block_size, x:x+block_size]
                if block.size < block_size * block_size:
                    continue
                lap_scores.append(cv2.Laplacian(block, cv2.CV_32F).var())

        lap_scores = np.array(lap_scores)
        sharpness_norm = 1 - np.exp(-np.mean(lap_scores) * 0.0001)
        sharpness_norm = float(np.clip(sharpness_norm, 0, 1))

        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist /= (hist.sum() + 1e-8)
        nonzero_bins = np.where(hist > 0.0005)[0]
        dynamic_range = (nonzero_bins[-1] - nonzero_bins[0]) / 255 if len(nonzero_bins) > 0 else 0

        contrast = gray.std() / 48
        contrast = float(np.clip(contrast, 0, 1))

        final_score = sharpness_norm * 0.4 + dynamic_range * 0.3 + contrast * 0.3
        return float(np.clip(final_score, 0, 1))

    def detect_low_light(self, img):
        """
        Estimates the level of low-light conditions in an image using intensity, contrast, and gradient information.

        Parameters:
            img (numpy.ndarray): Input image, either grayscale or BGR.

        Functionality:
            - Converts the image to grayscale if it is in color.
            - Computes the mean intensity and 75th percentile intensity, normalizing them to [0, 1].
            - Calculates the dynamic range based on histogram bins with significant counts and normalizes it.
            - Computes the Tenengrad (gradient-based) measure and normalizes it.
            - Combines all normalized scores with weights:
                - Mean intensity: 35%
                - 75th percentile: 20%
                - Dynamic range: 25%
                - Tenengrad: 20%
            - Clips the final score to [0, 1].

        Returns:
            float: Normalized score in the range [0, 1], where higher values indicate better illumination
            (lower likelihood of low-light conditions).
        """
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        mean_intensity = gray.mean()
        mean_score = self._norm(mean_intensity, 40, 130)
        p75 = np.percentile(gray, 75)
        p75_score = self._norm(p75, 60, 150)

        hist = cv2.calcHist([gray],[0],None,[256],[0,256]).flatten()
        hist /= hist.sum()
        nz = np.where(hist > 0.001)[0]
        dr = (nz[-1] - nz[0]) / 255 if len(nz) > 0 else 0
        dr_score = self._norm(dr, 0.05, 0.35)

        sobx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        soby = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        T = sobx**2 + soby**2
        ten_score = self._norm(float(np.mean(T)), 50, 600)

        final = mean_score*0.35 + p75_score*0.20 + dr_score*0.25 + ten_score*0.20
        return float(np.clip(final, 0, 1))

    def detect_static_artifacts(self, frame, scale=0.5):
        """
        Estimates the presence of static artifacts in a frame by analyzing optical flow.

        Parameters:
            frame (numpy.ndarray): Input image, either grayscale or BGR.
            scale (float, optional): Scaling factor to resize the frame for faster optical flow computation. Default is 0.5.

        Functionality:
            - Converts the frame to grayscale if it is in color.
            - Resizes the image according to the scale factor.
            - If no previous frame is cached, stores the current frame and returns a score of 1.0.
            - Computes dense optical flow between the previous and current frame using Farneback's method.
            - Calculates the magnitude of motion vectors and determines a threshold for static areas.
            - Creates a static mask for regions with motion below the threshold.
            - Computes a score representing the fraction of dynamic regions (higher = more motion, fewer static artifacts).
            - Updates the previous frame cache.

        Returns:
            float: Normalized score in the range [0, 1], where higher values indicate fewer static artifacts.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        gray_small = cv2.resize(gray, None, fx=scale, fy=scale)

        if self.prev_gray_cache is None:
            self.prev_gray_cache = gray_small
            return 1.0

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray_cache, gray_small, None,
            0.5,2,9,2,5,1.1,0
        )
        mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
        motion_thresh = max(0.15, mag.mean()*1.5)
        static_mask = mag < motion_thresh
        score = float(np.clip(1 - static_mask.mean(), 0, 1))

        self.prev_gray_cache = gray_small
        return score

    def get_current_process(self, n=3):
        process_names = ['blur_score', 'diffuse_score', 'low_light_score']

        if not hasattr(self, "index"):
            self.index = 0
            self.counter = 0

        if self.counter == 0:
            process = process_names[self.index]
            self.counter = n
            self.index = (self.index + 1) % len(process_names)
            return process
        self.counter -= 1
        return "no_process"

    def process_frame(self, frame, fps=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        process_name = self.get_current_process()

        if process_name == "blur_score":
            self.blur_score = self.tenengrad_normalized(gray)

        if process_name == "diffuse_score":
            self.diffuse_score = self.detect_diffuse_occlusion(gray)

        if process_name == "low_light_score":
            self.low_light_score = self.detect_low_light(gray)

        # Blur
        if self.blur_score > 0.50:
            blur_status, blur_color = "sharp", (0, 255, 0)
        else:
            blur_status, blur_color = "blurred", (0, 165, 255)
            logger.warning(f"Blur warning: {self.blur_score:.3f} (blurred)")

        # Diffuse
        if self.diffuse_score > 0.25:
            diffuse_label, diffuse_color = "clean", (0, 255, 0)
        else:
            diffuse_label, diffuse_color = "diffuse dirt", (0, 165, 255)
            logger.warning(f"Diffuse warning: {self.diffuse_score:.3f} (diffuse dirt)")

        # Low Light
        if self.low_light_score > 0.40:
            low_light_label, low_light_color = "good", (0, 255, 0)
        else:
            low_light_label, low_light_color = "low light", (0, 165, 255)
            logger.warning(f"Low Light warning: {self.low_light_score:.3f} (low light)")

        # ---------------- Dibujar en frame ----------------
        draw_text_with_black_bg(frame, f"Blur: {blur_status} ({self.blur_score:.2f})", (15, 45), color=blur_color)
        draw_text_with_black_bg(frame, f"Diffuse: {diffuse_label} ({self.diffuse_score:.2f})", (15, 90), color=diffuse_color)
        draw_text_with_black_bg(frame, f"Low Light: {low_light_label} ({self.low_light_score:.2f})", (15, 135),
                                color=low_light_color)

        if fps is not None:
            draw_text_with_black_bg(frame, f"FPS: {fps:.1f}", (15, 225), color=(0, 255, 0))

        # ---------------- Logging completo ----------------
        logger.info(
            f"Blur: {self.blur_score:.3f} | {blur_status} | "
            f"Diffuse: {self.diffuse_score:.3f} | {diffuse_label} | "
            f"LowLight: {self.low_light_score:.3f} | {low_light_label} | "
        )

        return frame

    def run_health_diagnosis(self, camera_index=0):
        cap = cv2.VideoCapture(camera_index)
        prev_time = time.time()

        def avg_last_5_fps(fps_value, fps_list=[]):
            fps_list.append(fps_value)
            if len(fps_list) > 5:
                fps_list.pop(0)
            return sum(fps_list) / len(fps_list)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_time = time.time()
            fps = avg_last_5_fps(1.0 / (current_time - prev_time))
            prev_time = current_time

            processed_frame = self.process_frame(frame, fps=fps)
            cv2.imshow("Health Diagnosis", processed_frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    method = HealthDiagnosis()
    method.run_health_diagnosis()
