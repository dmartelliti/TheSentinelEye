import os
import tempfile
import logging
from flask import Flask, request, send_file
from src.modules.health_diagnosis import HealthDiagnosis
from src.modules.structural_stability import StructuralStability
from src.modules.motion_detection import MotionDetection
from src.utils.video_processing import process_video_file

# -------------------------
# Configurar logging
# -------------------------
logger = logging.getLogger("VideoMS")
logger.setLevel(logging.INFO)
formatter = logging.Formatter(
    '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# -------------------------
# Inicializar Flask
# -------------------------
app = Flask(__name__)

# -------------------------
# Healthcheck
# -------------------------
@app.route("/health", methods=["GET"])
def health():
    return {"status": "alive"}, 200

# -------------------------
# Helper para recibir video y procesar
# -------------------------
def handle_video(module):
    if "video" not in request.files:
        return {"error": "No video file provided"}, 400

    video_file = request.files["video"]

    # Guardar en archivo temporal
    temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    video_file.save(temp_input.name)

    # Archivo de salida temporal
    temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")

    # Procesar video
    logger.info(f"Procesando video con módulo: {module.__class__.__name__}")
    process_video_file(temp_input.name, temp_output.name, module)

    # Devolver video procesado
    response = send_file(temp_output.name, mimetype="video/mp4")

    # Opcional: eliminar archivos temporales después de enviar
    @response.call_on_close
    def cleanup():
        try:
            os.unlink(temp_input.name)
            os.unlink(temp_output.name)
        except Exception as e:
            logger.warning(f"No se pudieron eliminar archivos temporales: {e}")

    return response

# -------------------------
# Endpoints de módulos
# -------------------------
@app.route("/health/process_video", methods=["POST"])
def process_health_video():
    health_module = HealthDiagnosis()
    return handle_video(health_module)

@app.route("/stability/process_video", methods=["POST"])
def process_stability_video():
    stability_module = StructuralStability()
    return handle_video(stability_module)

@app.route("/motion/process_video", methods=["POST"])
def process_motion_video():
    motion_module = MotionDetection()
    return handle_video(motion_module)

# -------------------------
# Run Flask
# -------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
