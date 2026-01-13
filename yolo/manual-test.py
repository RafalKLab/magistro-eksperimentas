from pathlib import Path
import random
import shutil

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

# best.pt z Twojego treningu
MODEL_PATH = BASE / "runlogs" / "signverod_4cls_cpu_yolov8n" / "weights" / "best.pt"

# BIERZEMY TRAIN (o to Ci chodzi)
SOURCE_DIR = BASE / "yolo_dataset" / "images" / "train"

# gdzie zapisać wyniki
OUT_ROOT = BASE / "manual_preds"
RUN_TAG = "train10_best"

# ile obrazów
N = 10
SEED = 42

# parametry predykcji
DEVICE = "cpu"
IMGSZ = 640
CONF = 0.25   # jak za dużo ramek -> 0.35-0.5
IOU = 0.50

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Nie znaleziono modelu: {MODEL_PATH}")

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Nie znaleziono folderu obrazów: {SOURCE_DIR}")

    imgs = sorted([p for p in SOURCE_DIR.iterdir()
                   if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]])
    if not imgs:
        raise RuntimeError(f"Brak obrazów w: {SOURCE_DIR}")

    random.seed(SEED)
    sample = random.sample(imgs, k=min(N, len(imgs)))

    out_dir = OUT_ROOT / f"{RUN_TAG}_conf{CONF}_iou{IOU}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Model:", MODEL_PATH)
    print("Źródło (TRAIN):", SOURCE_DIR)
    print("Output:", out_dir)
    print("\nWybrane pliki:")
    for p in sample:
        print(" -", p.name)

    model = YOLO(str(MODEL_PATH))

    model.predict(
        source=[str(p) for p in sample],
        imgsz=IMGSZ,
        conf=CONF,
        iou=IOU,
        device=DEVICE,
        save=True,        # zapis obrazów z bboxami
        save_txt=True,    # zapis predykcji do txt
        save_conf=True,   # zapis conf w txt
        project=str(out_dir),
        name="pred",
        exist_ok=True,
    )

    print("\nGotowe.")
    print("Obrazy z bboxami:", out_dir / "pred")
    print("Predykcje txt:", out_dir / "pred" / "labels")

if __name__ == "__main__":
    main()
