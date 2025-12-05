# Video Processing API

Este proyecto proporciona una API basada en **Flask** para procesar
videos mediante tres módulos principales:

-   **HealthDiagnosis** -- Diagnóstico de salud mediante análisis
    visual.
-   **StructuralStability** -- Evaluación de estabilidad estructural.
-   **MotionDetection** -- Detección de movimiento.

Los videos se procesan usando un pipeline centralizado que recibe un
archivo, ejecuta el módulo correspondiente y devuelve un video generado.

------------------------------------------------------------------------

##  Tecnologías utilizadas

-   Python 3.x\
-   Flask\
-   OpenCV\
-   NumPy\
-   YOLO (Ultralytics)\
-   ONNX Runtime\
-   Matplotlib\
-   Gunicorn\
-   Docker\

------------------------------------------------------------------------

##  Estructura del proyecto

    project/
    │
    ├─ app.py
    ├─ Dockerfile
    ├─ requirements.txt
    │
    └─ src/
       ├─ modules/
       │   ├─ health_diagnosis.py
       │   ├─ structural_stability.py
       │   └─ motion_detection.py
       │
       └─ utils/
           └─ video_processing.py

------------------------------------------------------------------------

## ▶ Endpoints disponibles

### **1. Health Check**

    GET /health

Retorna si el servicio está vivo.

### **2. Procesar video - Health Diagnosis**

    POST /health/process_video

### **3. Procesar video - Structural Stability**

    POST /stability/process_video

### **4. Procesar video - Motion Detection**

    POST /motion/process_video

------------------------------------------------------------------------

##  Enviar un video

Ejemplo con `curl`:

``` bash
curl -X POST http://localhost:8000/health/process_video   -F "video=@input.mp4"   -o output.mp4
```

------------------------------------------------------------------------

##  Uso con Docker

### **1. Construir**

``` bash
docker build -t video-ms .
```

### **2. Ejecutar**

``` bash
docker run -p 8000:8000 video-ms
```

------------------------------------------------------------------------

##  Notas

-   Los archivos temporales se limpian automáticamente luego de cada
    request.
-   Si necesitas habilitar logs más detallados, modifica el nivel en
    `app.py`.

------------------------------------------------------------------------
