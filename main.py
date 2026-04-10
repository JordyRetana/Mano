import os
import time
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class ContadorDedos:
    def __init__(self, model_path="hand_landmarker.task"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No se encontró el archivo '{model_path}'. "
                f"Coloca hand_landmarker.task en la misma carpeta que main.py."
            )

        self.model_path = model_path

        base_options = python.BaseOptions(model_asset_path=self.model_path)

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = vision.HandLandmarker.create_from_options(options)

        self.tip_ids = [4, 8, 12, 16, 20]

        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

        self.last_box = None

    def frame_to_mp_image(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    def landmarks_to_pixels(self, hand_landmarks, width, height):
        points = []
        for lm in hand_landmarks:
            x = int(lm.x * width)
            y = int(lm.y * height)
            points.append((x, y))
        return points

    def draw_hand(self, frame, points):
        for start_idx, end_idx in self.connections:
            cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 255), 2)

        for i, (x, y) in enumerate(points):
            radius = 9 if i in self.tip_ids else 6
            cv2.circle(frame, (x, y), radius, (255, 0, 255), -1)

    def count_fingers(self, points, handedness_label):
        fingers = []

        if handedness_label == "Right":
            fingers.append(1 if points[4][0] < points[3][0] else 0)
        else:
            fingers.append(1 if points[4][0] > points[3][0] else 0)

        for tip_id in [8, 12, 16, 20]:
            fingers.append(1 if points[tip_id][1] < points[tip_id - 2][1] else 0)

        return sum(fingers), fingers

    def calcular_caja_seguimiento(self, todas_las_manos, width, height):
        if not todas_las_manos:
            return self.last_box

        all_x = []
        all_y = []

        for points in todas_las_manos:
            for x, y in points:
                all_x.append(x)
                all_y.append(y)

        min_x = min(all_x)
        max_x = max(all_x)
        min_y = min(all_y)
        max_y = max(all_y)

        margen_x = 60
        margen_y = 60

        x1 = max(0, min_x - margen_x)
        y1 = max(0, min_y - margen_y)
        x2 = min(width, max_x + margen_x)
        y2 = min(height, max_y + margen_y)

        nueva_caja = (x1, y1, x2, y2)

        if self.last_box is None:
            self.last_box = nueva_caja
            return nueva_caja

        # Suavizar movimiento del recuadro
        alpha = 0.25
        lx1, ly1, lx2, ly2 = self.last_box

        sx1 = int(lx1 + (x1 - lx1) * alpha)
        sy1 = int(ly1 + (y1 - ly1) * alpha)
        sx2 = int(lx2 + (x2 - lx2) * alpha)
        sy2 = int(ly2 + (y2 - ly2) * alpha)

        self.last_box = (sx1, sy1, sx2, sy2)
        return self.last_box

    def dibujar_recuadro_seguimiento(self, frame, box):
        if box is None:
            return

        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

        cv2.putText(
            frame,
            "Seguimiento",
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    def insertar_panel_seguimiento(self, frame, box):
        if box is None:
            return frame

        h, w, _ = frame.shape
        x1, y1, x2, y2 = box

        recorte = frame[y1:y2, x1:x2]
        if recorte.size == 0:
            return frame

        panel_w = 260
        panel_h = 200

        recorte_redimensionado = cv2.resize(recorte, (panel_w, panel_h))

        inicio_x = w - panel_w - 20
        inicio_y = 20

        cv2.rectangle(
            frame,
            (inicio_x - 4, inicio_y - 30),
            (inicio_x + panel_w + 4, inicio_y + panel_h + 4),
            (0, 0, 0),
            -1
        )

        frame[inicio_y:inicio_y + panel_h, inicio_x:inicio_x + panel_w] = recorte_redimensionado

        cv2.putText(
            frame,
            "Vista de seguimiento",
            (inicio_x, inicio_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.rectangle(
            frame,
            (inicio_x, inicio_y),
            (inicio_x + panel_w, inicio_y + panel_h),
            (0, 255, 0),
            2
        )

        return frame

    def run(self):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("No se pudo abrir la cámara.")
            return

        while True:
            ok, frame = cap.read()
            if not ok:
                print("No se pudo leer la cámara.")
                break

            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape

            mp_image = self.frame_to_mp_image(frame)
            timestamp_ms = int(time.time() * 1000)

            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

            total_sum = 0
            detected_hands = 0
            todas_las_manos = []

            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                detected_hands = len(result.hand_landmarks)

                for i, hand_landmarks in enumerate(result.hand_landmarks):
                    points = self.landmarks_to_pixels(hand_landmarks, width, height)
                    todas_las_manos.append(points)
                    self.draw_hand(frame, points)

                    handedness_label = "Unknown"
                    if result.handedness and len(result.handedness) > i and len(result.handedness[i]) > 0:
                        handedness_label = result.handedness[i][0].category_name

                    total_fingers, fingers_list = self.count_fingers(points, handedness_label)
                    total_sum += total_fingers

                    x_text = max(10, min(points[0][0] - 40, width - 260))
                    y_text = max(30, points[0][1] - 20)

                    cv2.putText(
                        frame,
                        f"Mano {i + 1} ({handedness_label}): {total_fingers}",
                        (x_text, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Dedos: {fingers_list}",
                        (x_text, y_text + 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

            box = self.calcular_caja_seguimiento(todas_las_manos, width, height)
            self.dibujar_recuadro_seguimiento(frame, box)
            frame = self.insertar_panel_seguimiento(frame, box)

            if detected_hands == 0:
                message = "No se detectan manos"
            elif detected_hands == 1:
                message = f"Total: {total_sum}"
            else:
                message = f"Suma total de ambas manos: {total_sum}"

            cv2.rectangle(frame, (10, height - 100), (560, height - 20), (0, 0, 0), -1)
            cv2.putText(
                frame,
                message,
                (20, height - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.imshow("Detector de Dedos", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = ContadorDedos("hand_landmarker.task")
    app.run()