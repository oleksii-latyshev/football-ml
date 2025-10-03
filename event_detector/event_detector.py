from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


# Базовое определение события. Можно расширять типы.
@dataclass
class Event:
    type: str  # 'pass' | 'shot'
    frame_index: int
    from_player_id: int | None = None
    to_player_id: int | None = None
    team_id: int | None = None
    ball_speed_kmh: float | None = None
    extra: dict[str, Any] | None = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


class EventDetector:
    """
    Простейший эвент-детектор на основе уже подготовленных треков.

    Эвенты:
      pass  - смена владельца мяча между двумя игроками одной команды
      shot  - резкий всплеск скорости мяча ИЛИ потеря владения (мяч свободен)
              после удара (временное отсутствие владельца) + высокая скорость
    """

    def __init__(
        self,
        min_pass_frames_gap: int = 3,
        max_consecutive_no_owner_for_shot: int = 8,
        min_ball_speed_for_shot: float = 40.0,  # km/h (эвристика)
        min_ball_speed_for_pass: float = 5.0,  # km/h просто фильтр шума
    ):  # можно параметризовать
        self.min_pass_frames_gap = min_pass_frames_gap
        self.max_consecutive_no_owner_for_shot = max_consecutive_no_owner_for_shot
        self.min_ball_speed_for_shot = min_ball_speed_for_shot
        self.min_ball_speed_for_pass = min_ball_speed_for_pass

    def detect(self, tracks: dict[str, list[dict[str, Any]]]) -> list[Event]:
        players_track_frames = tracks.get("players", [])
        ball_track_frames = tracks.get("ball", [])
        num_frames = min(len(players_track_frames), len(ball_track_frames))

        events: list[Event] = []
        last_owner_player_id: int | None = None
        last_owner_team_id: int | None = None
        last_owner_change_frame: int | None = None
        consecutive_no_owner = 0

        # Для расчёта скорости мяча (очень грубо, на основе центров bbox)
        prev_ball_center = None
        fps = 24  # можно передать параметром извне
        meters_per_pixel = 0.1  # Эвристика (если есть transform -> можно улучшить)

        for frame_idx in range(num_frames):
            ball_info = ball_track_frames[frame_idx].get(1) or ball_track_frames[frame_idx].get("1")
            if ball_info is None:
                prev_ball_center = None
                consecutive_no_owner += 1
                continue

            bbox = ball_info.get("bbox")
            if bbox is None:
                prev_ball_center = None
                consecutive_no_owner += 1
                continue

            # Центр мяча
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            ball_center = (cx, cy)

            # Расчёт скорости мяча (пиксели -> метры -> км/ч)
            ball_speed_kmh = None
            if prev_ball_center is not None:
                dx = (ball_center[0] - prev_ball_center[0]) * meters_per_pixel
                dy = (ball_center[1] - prev_ball_center[1]) * meters_per_pixel
                dist_m = (dx**2 + dy**2) ** 0.5
                ball_speed_m_s = dist_m * fps
                ball_speed_kmh = ball_speed_m_s * 3.6
            prev_ball_center = ball_center

            # Найти владельца в этом кадре
            owner_player_id = None
            owner_team_id = None
            player_frame = players_track_frames[frame_idx]
            for pid, pdata in player_frame.items():
                if pdata.get("has_ball"):
                    owner_player_id = pid
                    owner_team_id = pdata.get("team")
                    break

            if owner_player_id is None:
                consecutive_no_owner += 1
            else:
                consecutive_no_owner = 0

            # DETECT PASS: смена владельца между игроками одной команды, с задержкой между эвентами
            if owner_player_id is not None and last_owner_player_id is not None:
                if owner_player_id != last_owner_player_id and owner_team_id == last_owner_team_id:
                    frames_since_last_change = (
                        (frame_idx - (last_owner_change_frame or 0))
                        if last_owner_change_frame is not None
                        else None
                    )
                    if (
                        frames_since_last_change is None
                        or frames_since_last_change >= self.min_pass_frames_gap
                    ):
                        # Проверка небольшой скорости (чтобы исключить артефакты) - если есть скорость мяча и она > фильтра
                        if ball_speed_kmh is None or ball_speed_kmh >= self.min_ball_speed_for_pass:
                            events.append(
                                Event(
                                    type="pass",
                                    frame_index=frame_idx,
                                    from_player_id=last_owner_player_id,
                                    to_player_id=owner_player_id,
                                    team_id=owner_team_id,
                                    ball_speed_kmh=ball_speed_kmh,
                                )
                            )

            # DETECT SHOT: либо резкая скорость + смена владельца на отсутствие владельца, либо высокая скорость + долго нет владельца
            if ball_speed_kmh is not None and ball_speed_kmh >= self.min_ball_speed_for_shot:
                # (a) если мяч был у игрока в предыдущем кадре, а теперь никого
                if last_owner_player_id is not None and owner_player_id is None:
                    events.append(
                        Event(
                            type="shot",
                            frame_index=frame_idx,
                            from_player_id=last_owner_player_id,
                            team_id=last_owner_team_id,
                            ball_speed_kmh=ball_speed_kmh,
                            extra={"reason": "lost_possession_high_speed"},
                        )
                    )
                # (b) если долго нет владельца при высокой скорости
                elif (
                    owner_player_id is None
                    and consecutive_no_owner >= self.max_consecutive_no_owner_for_shot
                ):
                    events.append(
                        Event(
                            type="shot",
                            frame_index=frame_idx,
                            from_player_id=last_owner_player_id,
                            team_id=last_owner_team_id,
                            ball_speed_kmh=ball_speed_kmh,
                            extra={"reason": "prolonged_free_ball_high_speed"},
                        )
                    )

            # Обновляем предыдущего владельца
            if owner_player_id is not None and owner_player_id != last_owner_player_id:
                last_owner_change_frame = frame_idx
                last_owner_player_id = owner_player_id
                last_owner_team_id = owner_team_id
            elif (
                owner_player_id is None
                and consecutive_no_owner > self.max_consecutive_no_owner_for_shot
            ):
                # Если очень долго нет владельца — сбрасываем (например, мяч улетел из кадра)
                last_owner_player_id = None
                last_owner_team_id = None

        return events

    def add_event_counts_to_tracks(
        self, tracks: dict[str, list[dict[str, Any]]], events: list[Event]
    ) -> None:
        """Добавляет агрегированные счётчики пасов и ударов в каждый кадр для соответствующего игрока.

        Логика простая: для игрока, совершившего пас/удар, увеличиваем общий счётчик и
        записываем текущее значение в его запись на данном кадре (и далее не ретропропагируем).
        """
        player_passes: dict[int, int] = {}
        player_shots: dict[int, int] = {}

        # Сортируем события по frame_index на случай неупорядоченного списка
        events_sorted = sorted(events, key=lambda e: e.frame_index)

        for ev in events_sorted:
            pid = ev.from_player_id
            if pid is None:
                continue
            if ev.type == "pass":
                player_passes[pid] = player_passes.get(pid, 0) + 1
            elif ev.type == "shot":
                player_shots[pid] = player_shots.get(pid, 0) + 1

            frame_idx = ev.frame_index
            if frame_idx < len(tracks.get("players", [])):
                player_frame = tracks["players"][frame_idx]
                if pid in player_frame:
                    if pid in player_passes:
                        player_frame[pid]["passes"] = player_passes[pid]
                    if pid in player_shots:
                        player_frame[pid]["shots"] = player_shots[pid]
