import os

import numpy as np

from camera_movement_estimator import CameraMovementEstimator
from player_ball_assigner import PlayerBallAssigner
from speed_and_distance_estimator import SpeedAndDistance_Estimator
from team_assigner import TeamAssigner
from tracker import Tracker
from utils import read_video, save_video
from view_transformer import ViewTransformer


def main():
    video_frames = read_video("input_videos/08fd33_4.mp4")

    # Инициализируем трекер с моделью
    tracker = Tracker("models/v1/weights/best.pt")

    tracks = tracker.get_object_tracks(
        video_frames, read_from_stub=True, stub_path="stubs/track_stubs.json"
    )

    # Get object positions (foot for players, center for ball) and add to tracks
    tracker.add_position_to_tracks(tracks)

    # Инициализируем оценщик движения камеры
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_stub_path = "stubs/camera_movement_stub.json"
    if os.path.exists(camera_movement_stub_path):
        camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
            video_frames, read_from_stub=True, stub_path=camera_movement_stub_path
        )
    else:
        camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
            video_frames, save_to_stub=True, stub_path=camera_movement_stub_path
        )

    camera_movement_estimator.add_adjust_positions_to_tracks(tracks, camera_movement_per_frame)

    # Инициализируем трансформер вида
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # Интерполируем позиции мяча
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Инициализируем оценщик скорости и дистанции
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Инициализируем распределитель команд с двумя командами (1 и 2)
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks["players"][0])

    # Присваиваем команды игрокам на всех кадрах
    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            bbox = track["bbox"]
            team = team_assigner.get_player_team(video_frames[frame_num], bbox, player_id)
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = team_assigner.team_colors[team]

    # Добавляем логику для связи игроков с мячом (если мяч близко к игроку, то он владеет мячом и мы подсвечиваем его)
    player_ball_assigner = PlayerBallAssigner()

    team_ball_control = []  # список идентификаторов команды, владеющей мячом по кадрам
    last_team_with_ball = None

    for frame_num, player_track in enumerate(tracks["players"]):
        # Robust access to ball: handle missing frames and string/int keys from JSON stubs
        ball_frame = tracks["ball"][frame_num]
        ball_info = ball_frame.get(1) or ball_frame.get("1")
        if not ball_info or "bbox" not in ball_info:
            # No ball detected/interpolated on this frame
            continue

        ball_bbox = ball_info["bbox"]
        assigned_player_id = player_ball_assigner.assign_ball_to_players(player_track, ball_bbox)

        if assigned_player_id is not None:
            tracks["players"][frame_num][assigned_player_id]["has_ball"] = True
            last_team_with_ball = tracks["players"][frame_num][assigned_player_id]["team"]
            team_ball_control.append(last_team_with_ball)
        else:
            # Если ранее кто-то владел мячом — повторяем, иначе ставим 0 (нет владения)
            team_ball_control.append(last_team_with_ball if last_team_with_ball is not None else 0)

    # Наносим владение мячем командами на видео
    team_ball_control = np.array(team_ball_control)
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)

    # Наносим движение камеры на видео
    output_video_frames = camera_movement_estimator.draw_camera_movement(
        output_video_frames, camera_movement_per_frame
    )

    # Наносим скорость и дистанцию на видео
    output_video_frames = speed_and_distance_estimator.draw_speed_and_distance(
        output_video_frames, tracks
    )

    save_video(output_video_frames, "output_videos/output.avi")


if __name__ == "__main__":
    main()
