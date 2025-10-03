import json
from dataclasses import asdict, dataclass, field
from typing import Any

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None


@dataclass
class FrameObjectState:
    id: int
    bbox: list[float]
    position: list[float] | None = None
    position_adjusted: list[float] | None = None
    position_transformed: list[float] | None = None
    speed_kmh: float | None = None
    distance_m: float | None = None
    team: int | None = None
    team_color: list[float] | None = None
    has_ball: bool = False
    passes: int | None = None
    shots: int | None = None


@dataclass
class FrameState:
    frame_index: int
    players: list[FrameObjectState] = field(default_factory=list)
    referees: list[FrameObjectState] = field(default_factory=list)
    ball: FrameObjectState | None = None
    camera_movement: list[float] | None = None
    team_ball_control_team_id: int | None = None


@dataclass
class ExportPayload:
    video_fps: int
    total_frames: int
    frames: list[FrameState]
    summary: dict[str, Any]
    events: list[dict[str, Any]]


class TracksJSONExporter:
    def _convert_tracks(
        self,
        tracks: dict[str, list[dict[str, Any]]],
        camera_movement: list[list[float]],
        team_ball_control,
        video_fps: int,
        events: list[dict[str, Any]] | None = None,
    ) -> ExportPayload:
        num_frames = len(tracks.get("players", []))
        frames: list[FrameState] = []

        # Prepare per-player aggregations
        player_distance: dict[int, float] = {}
        player_max_speed: dict[int, float] = {}
        player_passes: dict[int, int] = {}
        player_shots: dict[int, int] = {}

        # Aggregate events if provided
        if events:
            for ev in events:
                etype = ev.get("type")
                from_pid = ev.get("from_player_id")
                if from_pid is None:
                    continue
                if etype == "pass":
                    player_passes[from_pid] = player_passes.get(from_pid, 0) + 1
                elif etype == "shot":
                    player_shots[from_pid] = player_shots.get(from_pid, 0) + 1

        for frame_idx in range(num_frames):
            player_objs: list[FrameObjectState] = []
            referee_objs: list[FrameObjectState] = []
            ball_obj: FrameObjectState | None = None

            # Players
            for pid, pdata in tracks["players"][frame_idx].items():
                speed = pdata.get("speed")
                dist = pdata.get("distance")
                if dist is not None:
                    player_distance[pid] = dist
                if speed is not None:
                    current_max = player_max_speed.get(pid, 0.0)
                    if speed > current_max:
                        player_max_speed[pid] = speed
                # Merge aggregated pass/shot stats into per-frame data if missing
                if pid not in pdata:
                    pass  # pdata is a dict keyed by attributes already
                pdata.setdefault("passes", player_passes.get(pid))
                pdata.setdefault("shots", player_shots.get(pid))

                # Safe conversions for optional coordinate lists
                def _safe_list(value):
                    if value is None:
                        return None
                    # Already list/tuple of numbers
                    return list(value)

                pos_raw = pdata.get("position")
                pos_adj = pdata.get("position_adjusted")
                pos_tr = pdata.get("position_transformed")
                player_objs.append(
                    FrameObjectState(
                        id=int(pid),
                        bbox=[float(x) for x in pdata.get("bbox", [])],
                        position=_safe_list(pos_raw) if pos_raw is not None else None,
                        position_adjusted=_safe_list(pos_adj) if pos_adj is not None else None,
                        position_transformed=_safe_list(pos_tr) if pos_tr is not None else None,
                        speed_kmh=float(speed) if speed is not None else None,
                        distance_m=float(dist) if dist is not None else None,
                        team=pdata.get("team"),
                        team_color=list(map(float, pdata.get("team_color", [])))
                        if pdata.get("team_color") is not None
                        else None,
                        has_ball=bool(pdata.get("has_ball", False)),
                        passes=pdata.get("passes"),
                        shots=pdata.get("shots"),
                    )
                )

            # Referees
            if "referees" in tracks and frame_idx < len(tracks["referees"]):
                for rid, rdata in tracks["referees"][frame_idx].items():

                    def _safe_list(value):
                        if value is None:
                            return None
                        return list(value)

                    referee_objs.append(
                        FrameObjectState(
                            id=int(rid),
                            bbox=[float(x) for x in rdata.get("bbox", [])],
                            position=_safe_list(rdata.get("position")),
                            position_adjusted=_safe_list(rdata.get("position_adjusted")),
                            position_transformed=_safe_list(rdata.get("position_transformed")),
                        )
                    )

            # Ball
            if "ball" in tracks and frame_idx < len(tracks["ball"]):
                binfo = tracks["ball"][frame_idx]
                # Support int or string key '1'
                btrack = binfo.get(1) or binfo.get("1")
                if btrack:

                    def _safe_list(value):
                        if value is None:
                            return None
                        return list(value)

                    ball_obj = FrameObjectState(
                        id=1,
                        bbox=[float(x) for x in btrack.get("bbox", [])],
                        position=_safe_list(btrack.get("position")),
                        position_adjusted=_safe_list(btrack.get("position_adjusted")),
                        position_transformed=_safe_list(btrack.get("position_transformed")),
                    )

            frame_state = FrameState(
                frame_index=frame_idx,
                players=player_objs,
                referees=referee_objs,
                ball=ball_obj,
                camera_movement=camera_movement[frame_idx]
                if frame_idx < len(camera_movement)
                else None,
                team_ball_control_team_id=int(team_ball_control[frame_idx])
                if frame_idx < len(team_ball_control)
                else None,
            )
            frames.append(frame_state)

        # Build unified summary merging all player ids
        summary_players: dict[str, Any] = {}
        all_player_ids = (
            set(player_distance.keys())
            | set(player_max_speed.keys())
            | set(player_passes.keys())
            | set(player_shots.keys())
        )
        for pid in all_player_ids:
            summary_players[str(pid)] = {
                "total_distance_m": player_distance.get(pid),
                "max_speed_kmh": player_max_speed.get(pid),
                "passes": player_passes.get(pid, 0),
                "shots": player_shots.get(pid, 0),
            }

        summary = {"players": summary_players}

        payload = ExportPayload(
            video_fps=video_fps,
            total_frames=num_frames,
            frames=frames,
            summary=summary,
            events=events or [],
        )
        return payload

    def export(
        self,
        output_path: str,
        tracks: dict[str, Any],
        camera_movement: list[list[float]],
        team_ball_control,
        video_fps: int = 24,
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        payload = self._convert_tracks(
            tracks, camera_movement, team_ball_control, video_fps, events
        )
        # Convert dataclasses to serializable dict
        raw = asdict(payload)

        def _to_builtin(v):
            if np is not None:
                if isinstance(v, (np.integer,)):
                    return int(v)
                if isinstance(v, (np.floating,)):
                    return float(v)
                if isinstance(v, (np.ndarray,)):
                    return [_to_builtin(x) for x in v.tolist()]
            if isinstance(v, dict):
                return {str(k): _to_builtin(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_to_builtin(x) for x in v]
            if isinstance(v, tuple):
                return [_to_builtin(x) for x in v]
            return v

        data = _to_builtin(raw)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"[JSON EXPORT] Exported tracking data to {output_path}")
