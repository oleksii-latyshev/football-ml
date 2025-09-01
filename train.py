from ultralytics import YOLO
from utils.config_loader import load_yaml
from pathlib import Path


def main():
    config = load_yaml("config.yaml")

    model_variant = config["pretrained_model"]
    dataset_parameters_path = config["dataset_parameters_path"]

    model = YOLO(f"{model_variant}.pt")

    BASE_DIR = Path(__file__).resolve().parent

    args = dict(
        data=str(BASE_DIR / dataset_parameters_path),
        cfg=str(BASE_DIR / "best_hyperparameters.yaml"),
        epochs=config.get("epochs", 100),
        batch=config.get("batch", -1),
        patience=config.get("patience", 10),
        save=True,
        device=0,  # GPU 0
        cache=config.get("cache", True),
    )

    results = model.train(**args)
    model.val()
    model.export(format="onnx")


if __name__ == "__main__":
    main()
