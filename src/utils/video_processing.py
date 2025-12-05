import cv2


def draw_text_with_black_bg(frame, text, pos, color=(255,255,255)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.0
    thickness = 3

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    x, y = pos

    cv2.rectangle(frame, (x - 5, y - th - 5), (x + tw + 5, y + 5), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness)


def process_video_file(input_path, output_path, module):
    cap = cv2.VideoCapture(input_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Procesar frame usando el módulo
        if hasattr(module, "process_frame"):
            frame = module.process_frame(frame)
        elif hasattr(module, "process_metrics"):
            metrics = module.process_metrics(frame)
            # Opcional: dibujar métricas en el frame
            for i, (name, value) in enumerate(metrics.items()):
                draw_text_with_black_bg(frame, f"{name}: {value:.2f}", (15, 45+i*45))

        out.write(frame)

    cap.release()
    out.release()
