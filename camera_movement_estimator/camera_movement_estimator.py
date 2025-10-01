import os
import sys
from collections.abc import Sequence

import cv2
import numpy as np

sys.path.append("../")
from utils import measure_distance, measure_xy_distance


class CameraMovementEstimator:
    def __init__(self, frame: np.ndarray):
        """Инициализация оценщика движения камеры.

        frame: первый кадр видео (BGR)
        """
        self.minimum_distance = 5  # Минимальное расстояние для учета движения камеры

        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        first_frame_grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask_features = np.zeros_like(first_frame_grayscale)
        # Верхняя полоска 20 пикселей
        mask_features[0:20, :] = 1
        # Нижняя полоска 150 пикселей (используем последние 150 строк изображения)
        mask_features[-150:, :] = 1

        self.features = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=3,
            blockSize=7,
            mask=mask_features,
        )

    def add_adjust_positions_to_tracks(self, tracks, camera_movement_per_frame):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info["position"]
                    camera_movement = camera_movement_per_frame[frame_num]
                    position_adjusted = (
                        position[0] - camera_movement[0],
                        position[1] - camera_movement[1],
                    )
                    tracks[object][frame_num][track_id]["position_adjusted"] = position_adjusted

    def get_camera_movement(
        self,
        frames: Sequence[np.ndarray],
        read_from_stub: bool = False,
        stub_path: str | None = None,
        save_to_stub: bool = False,
    ) -> list[list[float]]:
        """Возвращает смещение камеры для каждого кадра.

        frames: последовательность кадров (BGR)
        read_from_stub: если True и файл существует — читаем и возвращаем сохранённые значения
        stub_path: путь к JSON стаб файлу
        save_to_stub: если True — сохраняем вычисленные значения (после цикла, один раз)
        """
        # Читаем готовый стаб файл
        if read_from_stub and stub_path and os.path.exists(stub_path):
            import json

            with open(stub_path, encoding="utf-8") as f:
                return json.load(f)

        if not frames:
            return []

        # Инициализируем список независимых подсписков (а не умножением, чтобы избежать shared references)
        camera_movement: list[list[float]] = [[0.0, 0.0] for _ in range(len(frames))]

        old_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        old_features = cv2.goodFeaturesToTrack(old_gray, **self.features)

        if old_features is None:
            # Нет признаков — камера не движется (или проблема с изображением)
            if save_to_stub and stub_path:
                self._save_stub(camera_movement, stub_path)
            return camera_movement

        for frame_num in range(1, len(frames)):
            frame_gray = cv2.cvtColor(frames[frame_num], cv2.COLOR_BGR2GRAY)
            movement, old_features = self._process_frame(old_gray, frame_gray, old_features)
            if movement is not None:
                camera_movement[frame_num] = movement
            old_gray = frame_gray

        if save_to_stub and stub_path:
            self._save_stub(camera_movement, stub_path)

        return camera_movement

    @staticmethod
    def _save_stub(data: Sequence[Sequence[float]], path: str) -> None:
        """Сохраняем данные как корректный JSON (преобразуем numpy типы в float)."""
        import json

        safe = [[float(x), float(y)] for x, y in data]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(safe, f, ensure_ascii=False)
        # Атомарная замена — уменьшаем шанс получить частично записанный файл
        os.replace(tmp_path, path)

    def _process_frame(
        self,
        old_gray: np.ndarray,
        frame_gray: np.ndarray,
        old_features: np.ndarray | None,
    ):
        """Обрабатывает один кадр и возвращает (movement, new_features)."""
        if old_features is None:
            return None, cv2.goodFeaturesToTrack(frame_gray, **self.features)

        new_features, status, error = cv2.calcOpticalFlowPyrLK(
            old_gray, frame_gray, old_features, None, **self.lk_params
        )
        if new_features is None:
            return None, cv2.goodFeaturesToTrack(frame_gray, **self.features)

        max_distance = 0.0
        best_dx = 0.0
        best_dy = 0.0
        for new, old in zip(new_features, old_features, strict=False):
            new_pt = new.ravel()
            old_pt = old.ravel()
            distance = float(measure_distance(new_pt, old_pt))
            if distance > max_distance:
                max_distance = distance
                dx, dy = measure_xy_distance(old_pt, new_pt)
                best_dx, best_dy = float(dx), float(dy)

        if max_distance > self.minimum_distance:
            new_seed = cv2.goodFeaturesToTrack(frame_gray, **self.features)
            return [best_dx, best_dy], new_seed
        return None, old_features

    def draw_camera_movement(
        self, frames: Sequence[np.ndarray], camera_movement_per_frame: Sequence[Sequence[float]]
    ) -> list[np.ndarray]:
        output_frames: list[np.ndarray] = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (520, 110), (255, 255, 255), -1)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

            try:
                x_movement, y_movement = camera_movement_per_frame[frame_num]
            except IndexError:
                x_movement, y_movement = 0.0, 0.0

            frame = cv2.putText(
                frame,
                f"Camera movement X: {x_movement:.2f}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 0),
                2,
            )
            frame = cv2.putText(
                frame,
                f"Camera movement Y: {y_movement:.2f}",
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 0),
                2,
            )
            output_frames.append(frame)
        return output_frames
