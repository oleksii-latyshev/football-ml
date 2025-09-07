from ultralytics import YOLO
import supervision as sv
import os

# Идея в том, что игрок отслеживается по кадрам видео
# То есть при анализе видео - игрок смещается и нам нужно между кадрами понять, что это тот же игрок
class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
    
    def detect_frames(self, frames):
        batch_size = 20
        detections = []

        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i:i + batch_size]
            batch_detections = self.model.predict(batch_frames, conf=0.1)
            detections.extend(batch_detections)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        # Для отладки - можно прочитать из стаб файла, чтобы не гонять детекцию и трекинг каждый раз
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
          import json
          with open(stub_path, 'r') as f:
            tracks = json.load(f)
          return tracks

        detections = self.detect_frames(frames)

        tracks = {
          "players": [], 
          "referees": [],
          "ball": []
        }

        for frame_num, detection in enumerate(detections):
          cls_names = detection.names
          cls_names_inv = { value:key for key,value in cls_names.items() }

          # Преобразуем в формат, который понимает трекер (Supervision)
          sv_detections = sv.Detections.from_ultralytics(detection)

          # Небольшой костыль, представим вратаря как обычный игрок (заменяем его ид-шник на обычного игрока)
          for object_index, class_id in enumerate(sv_detections.class_id):
            if class_id == cls_names_inv['goalkeeper']:
              sv_detections.class_id[object_index] = cls_names_inv['player']
          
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

            if class_id == cls_names_inv['player']:
              tracks["players"][frame_num][track_id] = {
                "bbox": bbox,
                "frame": frame_num
              }
            elif class_id == cls_names_inv['referee']:
              tracks["referees"][frame_num][track_id] = {
                "bbox": bbox,
                "frame": frame_num
              }
          
          # Ищем мяч отдельно, так как его трекер не отслеживает (но не уверен, мб это лишнее и можно это была сделать выше)
          for frame_detection in sv_detections:
            bbox = frame_detection[0].tolist()
            class_id = frame_detection[3]

            if class_id == cls_names_inv['ball']:
              tracks["ball"][frame_num][1] = {
                "bbox": bbox,
                "frame": frame_num
              }
        
        if stub_path is not None:
          import json
          with open(stub_path, 'w') as f:
            json.dump(tracks, f)

        return tracks