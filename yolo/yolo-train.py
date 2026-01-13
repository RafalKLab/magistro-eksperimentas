import shutil
import time
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

# === KONFIG ===
DATA_YAML = Path("yolo_dataset/signverod.yaml").resolve()

PROJECT_DIR = Path("runlogs").resolve()
RUN_NAME = "signverod_4cls_cpu_yolov8n"

MODEL = "yolov8n.pt"
IMGSZ = 640
EPOCHS = 10
BATCH = 1
DEVICE = "cpu"

# backupy
BACKUP_DIR = Path("backups").resolve()
BACKUP_DIR.mkdir(exist_ok=True)

def backup_artifacts(run_dir: Path, epoch: int):
    """
    Kopiuje kluczowe pliki do backupu: last.pt, best.pt, results.csv
    """
    weights_dir = run_dir / "weights"
    results_csv = run_dir / "results.csv"

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    target = BACKUP_DIR / f"{RUN_NAME}_epoch{epoch:03d}_{stamp}"
    target.mkdir(parents=True, exist_ok=True)

    # checkpointy
    if (weights_dir / "last.pt").exists():
        shutil.copy2(weights_dir / "last.pt", target / "last.pt")
    if (weights_dir / "best.pt").exists():
        shutil.copy2(weights_dir / "best.pt", target / "best.pt")

    # metryki per epoka (ultralytics zapisuje results.csv na bieżąco)
    if results_csv.exists():
        shutil.copy2(results_csv, target / "results.csv")

    print(f"[BACKUP] zapisano: {target}")

def print_last_epoch_metrics(run_dir: Path):
    results_csv = run_dir / "results.csv"
    if not results_csv.exists():
        return
    df = pd.read_csv(results_csv)
    if len(df) == 0:
        return
    last = df.iloc[-1].to_dict()
    # Minimalny czytelny wydruk (kolumny zależą od wersji ultralytics)
    keys = [k for k in last.keys() if k.lower().startswith(("epoch", "metrics/", "train/", "val/"))]
    print("[METRICS] ostatnia epoka:")
    for k in keys:
        print(f"  {k}: {last[k]}")

def main():
    # Tworzymy model
    model = YOLO(MODEL)

    # Callback po każdej epoce
    # Ultralytics wywołuje callbacki; "trainer" ma informacje o epoce i katalogu run
    def on_fit_epoch_end(trainer):
        run_dir = Path(trainer.save_dir)
        epoch_num = int(trainer.epoch) + 1

        print_last_epoch_metrics(run_dir)

        if epoch_num % 2 == 0:  # backup co 2 epoki
            backup_artifacts(run_dir, epoch_num)

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    # Start treningu
    model.train(
        data=str(DATA_YAML),
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        device=DEVICE,
        workers=4,
        save=True,         # zapis checkpointów
        val=True,          # walidacja co epokę
    )

    # Po treningu możesz też odpalić test/val na best.pt jeśli chcesz:
    run_dir = PROJECT_DIR / RUN_NAME
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        print("\n[POST] Walidacja na BEST:")
        YOLO(str(best)).val(data=str(DATA_YAML), imgsz=IMGSZ, device=DEVICE)

if __name__ == "__main__":
    main()
