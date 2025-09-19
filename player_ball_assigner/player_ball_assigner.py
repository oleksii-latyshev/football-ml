import sys

sys.path.append("../")
from utils import get_center_of_bbox, measure_distance


class PlayerBallAssigner:
    def __init__(self):
        self.max_player_ball_distance = 70  # Максимальное расстояние для связи игрока с мячом

    def assign_ball_to_players(self, players, ball_bbox):
        ball_position = get_center_of_bbox(ball_bbox)

        global_min_distance = float("inf")
        assigned_player_id = None

        for player_id, player in players.items():
            player_bbox = player["bbox"]

            distance_left_foot = measure_distance((player_bbox[0], player_bbox[-1]), ball_position)
            distance_right_foot = measure_distance((player_bbox[2], player_bbox[-1]), ball_position)
            min_distance = min(distance_left_foot, distance_right_foot)

            if min_distance < self.max_player_ball_distance:
                if min_distance < global_min_distance:
                    global_min_distance = min_distance
                    assigned_player_id = player_id

        return assigned_player_id
