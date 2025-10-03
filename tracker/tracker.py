import os
import sys

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

sys.path.append("../")
from utils import get_bbox_width, get_center_of_bbox, get_foot_position


# Идея в том, что игрок отслеживается по кадрам видео
# То есть при анализе видео - игрок смещается и нам нужно между кадрами понять, что это тот же игрок
class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()

    def add_position_to_tracks(self, tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info["bbox"]
                    if object == "ball":
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)

                    tracks[object][frame_num][track_id]["position"] = position

    def interpolate_ball_positions(self, ball_positions):
        # Нужно для того, чтоб если на кадре 1 распознали мяч, на кадре 2 не распознали, а на кадре 3 распознали, то на кадре 2 с помощью математики так же просчитали где он был
        # Подставляем NaN вместо отсутствующих bbox и строим DataFrame
        raw = []
        for x in ball_positions:
            # Support both int and string keys when coming from JSON stubs
            info = x.get(1) or x.get("1") or {}
            bbox = info.get("bbox") if isinstance(info, dict) else None
            raw.append(bbox or [np.nan, np.nan, np.nan, np.nan])
        df = pd.DataFrame(raw, columns=["x1", "y1", "x2", "y2"], dtype=float)

        # Если все значения пропущены (ни одного детекта), не генерируем фейковые координаты
        if df.isna().all().all():
            return ball_positions

        # Интерполяция + заполнение краёв
        df = df.interpolate(
            method="linear",
        ).bfill()

        return [{1: {"bbox": row}} for row in df.to_numpy().tolist()]

    def detect_frames(self, frames):
        batch_size = 20
        detections = []

        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i : i + batch_size]
            batch_detections = self.model.predict(batch_frames, conf=0.1)
            detections.extend(batch_detections)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        # Для отладки - можно прочитать из стаб файла, чтобы не гонять детекцию и трекинг каждый раз
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            import json

            with open(stub_path) as f:
                tracks = json.load(f)
            return tracks

        detections = self.detect_frames(frames)

        tracks = {"players": [], "referees": [], "ball": []}

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {value: key for key, value in cls_names.items()}

            # Преобразуем в формат, который понимает трекер (Supervision)
            sv_detections = sv.Detections.from_ultralytics(detection)

            # Небольшой костыль, представим вратаря как обычный игрок (заменяем его ид-шник на обычного игрока)
            for object_index, class_id in enumerate(sv_detections.class_id):
                if class_id == cls_names_inv["goalkeeper"]:
                    sv_detections.class_id[object_index] = cls_names_inv["player"]

            # Обновляем трекер для объекта с новыми детекциями
            detection_with_tracks = self.tracker.update_with_detections(sv_detections)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                class_id = frame_detection[3]
                # Раньше было так:
                # track_id = frame_detection[4]
                # ByteTrack / supervision may return numpy.int64 for IDs -> cast to native int for JSON serialisation
                track_id = int(frame_detection[4])

                if class_id == cls_names_inv["player"]:
                    tracks["players"][frame_num][track_id] = {
                        "bbox": bbox,
                        "frame": frame_num,
                    }
                elif class_id == cls_names_inv["referee"]:
                    tracks["referees"][frame_num][track_id] = {
                        "bbox": bbox,
                        "frame": frame_num,
                    }

            # Ищем мяч отдельно, так как его трекер не отслеживает (но не уверен, мб это лишнее и можно это была сделать выше)
            for frame_detection in sv_detections:
                bbox = frame_detection[0].tolist()
                class_id = frame_detection[3]

                if class_id == cls_names_inv["ball"]:
                    tracks["ball"][frame_num][1] = {"bbox": bbox, "frame": frame_num}

        if stub_path is not None:
            import json

            with open(stub_path, "w") as f:
                json.dump(tracks, f)

        return tracks

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        y2 = int(bbox[3])

        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(
                int(width),
                int(0.35 * width),
            ),  # Ширина эллипса и высота эллипса, типа если внутри нарисовать линии, то сверху вниз и слева направа которые,
            angle=0.0,
            startAngle=-45,  # Начинаем рисовать эллипс с этой точки (угол в градусах)
            endAngle=235,  # Заканчиваем рисовать эллипс в этой точке (угол в градусах) и получается как бы дуга с пробелом сверху
            color=color,
            thickness=2,
            lineType=cv2.LINE_4,
        )

        rectangle_width = 40
        rectangle_height = 20

        x1_rect = x_center - rectangle_width // 2
        x2_rect = x_center + rectangle_width // 2
        y1_rect = (
            y2 - rectangle_height // 2
        ) + 15  # +15 чтобы не пересекалось с эллипсом (рандомное число)
        y2_rect = (
            y2 + rectangle_height // 2
        ) + 15  # +15 чтобы не пересекалось с эллипсом (рандомное число)

        if track_id is not None:
            cv2.rectangle(
                frame,
                (int(x1_rect), int(y1_rect)),
                (int(x2_rect), int(y2_rect)),
                color,
                cv2.FILLED,
            )

            x1_text = x1_rect + 12  # +12 чтобы текст был по центру прямоугольника
            if int(track_id) > 99:
                x1_text -= 10

            cv2.putText(
                frame,
                str(track_id),
                (
                    int(x1_text),
                    int(y1_rect + 15),
                ),  # +15 чтобы текст не прилегал к краям прямоугольника
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,  # Размер шрифта
                (255, 255, 255),  # Белый цвет текста
                thickness=2,
            )

        return frame

    def draw_triangle(self, frame, bbox, color):
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)

        triangle_points = np.array([[x, y], [x - 10, y - 20], [x + 10, y - 20]])

        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 2)  # Черная обводка

        return frame

    def draw_team_ball_control(self, frame, frame_num, team_ball_control):
        # Draw a semitransparent rectangle at the bottom
        overlay = frame.copy()
        cv2.rectangle(
            overlay, (1350, 850), (1900, 970), (255, 255, 255), -1
        )  # Просто настраиваем позицию и размер
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Use the possession labels collected up to the current frame (IDs are 1 or 2)
        team_ball_control_till_frame = team_ball_control[: frame_num + 1]
        # Get the number of times each team had ball control
        team_1_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 1].shape[0]
        team_2_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 2].shape[0]
        # Avoid division by zero when no possession has been assigned yet
        total = team_1_num_frames + team_2_num_frames
        if total == 0:
            team_1 = None
            team_2 = None
        else:
            team_1 = team_1_num_frames / total
            team_2 = team_2_num_frames / total

        if team_1 is None:
            team1_text = "Team 1 Ball Control: N/A"
            team2_text = "Team 2 Ball Control: N/A"
        else:
            team1_text = f"Team 1 Ball Control: {team_1:.2%}"
            team2_text = f"Team 2 Ball Control: {team_2:.2%}"

        cv2.putText(frame, team1_text, (1400, 900), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(frame, team2_text, (1400, 950), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        return frame

    def draw_annotations(self, video_frames, tracks, team_ball_control):
        output_video_frames = []

        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            # Draw players
            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)

                if player.get("has_ball", False):
                    # (0,255,255) - цвет для игрока с мячом (желтый треугольник)
                    frame = self.draw_triangle(frame, player["bbox"], (0, 255, 255))

                # Добавляем текстовую статистику (пасы / удары) под прямоугольником ID
                passes = player.get("passes")
                shots = player.get("shots")
                if passes is not None or shots is not None:
                    bbox = player["bbox"]
                    x_center, _ = get_center_of_bbox(bbox)
                    y_bottom = int(bbox[3]) + 55  # чуть ниже чем скорость/дистанция
                    stats_parts = []
                    if passes is not None:
                        stats_parts.append(f"P:{passes}")
                    if shots is not None:
                        stats_parts.append(f"S:{shots}")
                    if stats_parts:
                        cv2.putText(
                            frame,
                            " ".join(stats_parts),
                            (int(x_center - 30), y_bottom),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 0),
                            2,
                        )

            # Draw referees
            for _, referee in referee_dict.items():
                # (0,255,255) - цвет для рефери (желтый)
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))

            # Draw ball
            for _, ball in ball_dict.items():
                # (255,0,0) - цвет для мяча (синий)
                frame = self.draw_triangle(frame, ball["bbox"], (255, 0, 0))

            # Draw team ball control
            frame = self.draw_team_ball_control(frame, frame_num, team_ball_control)

            output_video_frames.append(frame)

        return output_video_frames
