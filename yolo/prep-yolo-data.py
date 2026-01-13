import ast
import shutil
from pathlib import Path

import pandas as pd

# Zakładamy: odpalasz z folderu yolo/, a dane są w ../archive/
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = (BASE_DIR / ".." / "archive").resolve()

SRC_IMAGES_DIR = DATA_DIR / "images"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
IMAGE_IDS_CSV = DATA_DIR / "image_ids.csv"
CATEGORIES_CSV = DATA_DIR / "categories.csv"

OUT_DIR = BASE_DIR / "yolo_dataset"
VAL_RATIO = 0.15
SEED = 42

def ensure_dirs():
    for split in ["train", "val", "test"]:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

def parse_bbox(bbox_str):
    b = ast.literal_eval(bbox_str)  # "[...]" -> list
    x, y, w, h = map(float, b)      # x,y,w,h w [0..1], x,y top-left
    return x, y, w, h

def clamp01(v):
    return max(0.0, min(1.0, v))

def bbox_to_yolo(x, y, w, h):
    xc = x + w / 2.0
    yc = y + h / 2.0
    return clamp01(xc), clamp01(yc), clamp01(w), clamp01(h)

def load_maps():
    img_ids = pd.read_csv(IMAGE_IDS_CSV)
    img_ids["id"] = img_ids["id"].astype(int)
    img_map = {int(r["id"]): r["file_name"] for _, r in img_ids.iterrows()}

    cats = pd.read_csv(CATEGORIES_CSV).sort_values("id")
    names = cats["name"].tolist()  # [signature, initials, redaction, date]
    return img_map, names

def write_labels(df, img_map, split):
    grouped = df.groupby("image_id")
    for image_id, rows in grouped:
        image_id = int(image_id)
        if image_id not in img_map:
            continue

        file_name = img_map[image_id]
        label_path = OUT_DIR / "labels" / split / (Path(file_name).stem + ".txt")

        lines = []
        for _, r in rows.iterrows():
            x, y, w, h = parse_bbox(r["bbox"])
            xc, yc, ww, hh = bbox_to_yolo(x, y, w, h)

            # Twoje category_id: 1..4, YOLO: 0..3
            class_id = int(r["category_id"]) - 1
            if class_id < 0:
                continue

            lines.append(f"{class_id} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}")

        label_path.write_text("\n".join(lines) + ("\n" if lines else ""))

def copy_images(image_ids, img_map, split):
    for image_id in image_ids:
        image_id = int(image_id)
        if image_id not in img_map:
            continue
        file_name = img_map[image_id]
        src = SRC_IMAGES_DIR / file_name
        dst = OUT_DIR / "images" / split / file_name
        if not src.exists():
            raise FileNotFoundError(f"Missing image: {src}")
        shutil.copy2(src, dst)

def main():
    ensure_dirs()
    img_map, names = load_maps()

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    train_df["image_id"] = train_df["image_id"].astype(int)
    test_df["image_id"] = test_df["image_id"].astype(int)

    # split train -> train/val po obrazach
    all_train_images = sorted(train_df["image_id"].unique().tolist())
    shuffled = pd.Series(all_train_images).sample(frac=1.0, random_state=SEED).tolist()
    val_count = max(1, int(len(shuffled) * VAL_RATIO))

    val_images = set(shuffled[:val_count])
    tr_images = set(shuffled[val_count:])

    tr_df = train_df[train_df["image_id"].isin(tr_images)].copy()
    val_df = train_df[train_df["image_id"].isin(val_images)].copy()

    write_labels(tr_df, img_map, "train")
    write_labels(val_df, img_map, "val")
    write_labels(test_df, img_map, "test")

    copy_images(tr_images, img_map, "train")
    copy_images(val_images, img_map, "val")
    copy_images(test_df["image_id"].unique().tolist(), img_map, "test")

    # YAML dla Ultralytics
    yaml_text = f"""path: {OUT_DIR.resolve()}
train: images/train
val: images/val
test: images/test

names:
"""
    for i, n in enumerate(names):
        yaml_text += f"  {i}: {n}\n"

    (OUT_DIR / "signverod.yaml").write_text(yaml_text)
    print("OK. Dataset YOLO gotowy w:", OUT_DIR)
    print("YAML:", OUT_DIR / "signverod.yaml")

if __name__ == "__main__":
    main()
