from tracker import Tracker
from utils import read_video, save_video


def main():
    video_frames = read_video("input_videos/08fd33_4.mp4")

    # Инициализируем трекер с моделью
    tracker = Tracker("models/v1/weights/best.pt")

    tracks = tracker.get_object_tracks(
        video_frames, read_from_stub=True, stub_path="stubs/track_stubs.json"
    )

    # Наносим аннотации на видео
    output_video_frames = tracker.draw_annotations(video_frames, tracks)

    save_video(output_video_frames, "output_videos/output.avi")


if __name__ == "__main__":
    main()
