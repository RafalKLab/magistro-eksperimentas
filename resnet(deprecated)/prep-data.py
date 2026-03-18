# prepare_coco_dataset.py
import ast
import json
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

OUT_DIR = BASE_DIR / "coco_dataset"  # <--- nowy output
VAL_RATIO = 0.15
SEED = 42

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ensure_dirs():
    (OUT_DIR / "images" / "train").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "images" / "val").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "images" / "test").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "annotations").mkdir(parents=True, exist_ok=True)


def parse_bbox_norm_xywh(bbox_str):
    """
    CSV bbox: "[x,y,w,h]" gdzie x,y,w,h są znormalizowane [0..1], x,y = top-left.
    """
    b = ast.literal_eval(bbox_str)
    x, y, w, h = map(float, b)
    return x, y, w, h


def load_maps():
    img_ids = pd.read_csv(IMAGE_IDS_CSV)
    img_ids["id"] = img_ids["id"].astype(int)
    img_map = {int(r["id"]): r["file_name"] for _, r in img_ids.iterrows()}

    cats = pd.read_csv(CATEGORIES_CSV).sort_values("id")
    # dataset: category_id w CSV jest 1..N
    # COCO: kategorie mogą zostać 1..N (typowe), nie trzeba przepinać na 0..N-1
    categories = [{"id": int(r["id"]), "name": str(r["name"])} for _, r in cats.iterrows()]
    return img_map, categories


def get_image_size(path: Path):
    # PIL jest OK, ale bezpieczniej minimalnie
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return w, h


def copy_images(image_ids, img_map, split):
    for image_id in image_ids:
        image_id = int(image_id)
        if image_id not in img_map:
            continue
        file_name = img_map[image_id]
        src = SRC_IMAGES_DIR / file_name
        dst = OUT_DIR / "images" / split / file_name
        dst.parent.mkdir(parents=True, exist_ok=True)

        if not src.exists():
            raise FileNotFoundError(f"Missing image: {src}")
        shutil.copy2(src, dst)


def build_coco_json(df: pd.DataFrame, img_ids: list[int], img_map, categories, split: str):
    """
    Buduje COCO dict:
    - images: id, file_name, width, height
    - annotations: id, image_id, category_id, bbox (px xywh), area, iscrowd
    """
    images = []
    annotations = []
    ann_id = 1

    for image_id in img_ids:
        image_id = int(image_id)
        if image_id not in img_map:
            continue

        file_name = img_map[image_id]
        src_img = SRC_IMAGES_DIR / file_name
        if not src_img.exists():
            raise FileNotFoundError(f"Missing image: {src_img}")

        w, h = get_image_size(src_img)

        images.append({
            "id": image_id,  # zostawiamy oryginalny image_id (wygodniej)
            "file_name": f"images/{split}/{file_name}",
            "width": w,
            "height": h,
        })

        rows = df[df["image_id"] == image_id]
        for _, r in rows.iterrows():
            x, y, bw, bh = parse_bbox_norm_xywh(r["bbox"])

            # norm [0..1] -> px
            x_px = max(0.0, min(x * w, w - 1.0))
            y_px = max(0.0, min(y * h, h - 1.0))
            bw_px = max(0.0, min(bw * w, w - x_px))
            bh_px = max(0.0, min(bh * h, h - y_px))

            if bw_px <= 1e-3 or bh_px <= 1e-3:
                continue

            cat_id = int(r["category_id"])  # 1..N
            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": cat_id,
                "bbox": [x_px, y_px, bw_px, bh_px],
                "area": float(bw_px * bh_px),
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "info": {"description": "SignverOD COCO dataset (from CSV)"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    return coco


def main():
    ensure_dirs()
    img_map, categories = load_maps()

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    train_df["image_id"] = train_df["image_id"].astype(int)
    test_df["image_id"] = test_df["image_id"].astype(int)

    # split train -> train/val po obrazach (tak jak u was)
    all_train_images = sorted(train_df["image_id"].unique().tolist())
    shuffled = pd.Series(all_train_images).sample(frac=1.0, random_state=SEED).tolist()
    val_count = max(1, int(len(shuffled) * VAL_RATIO))

    val_images = sorted(set(shuffled[:val_count]))
    tr_images = sorted(set(shuffled[val_count:]))

    # build json per split
    tr_coco = build_coco_json(train_df, tr_images, img_map, categories, split="train")
    val_coco = build_coco_json(train_df, val_images, img_map, categories, split="val")
    test_images = sorted(set(test_df["image_id"].unique().tolist()))
    test_coco = build_coco_json(test_df, test_images, img_map, categories, split="test")

    (OUT_DIR / "annotations" / "instances_train.json").write_text(
        json.dumps(tr_coco, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "annotations" / "instances_val.json").write_text(
        json.dumps(val_coco, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "annotations" / "instances_test.json").write_text(
        json.dumps(test_coco, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # copy images
    copy_images(tr_images, img_map, "train")
    copy_images(val_images, img_map, "val")
    copy_images(test_images, img_map, "test")

    print("OK. Dataset COCO gotowy w:", OUT_DIR)
    print("Annotations:", OUT_DIR / "annotations")
    print("Images:", OUT_DIR / "images")
    print("Split sizes:", {"train": len(tr_images), "val": len(val_images), "test": len(test_images)})
    print("Categories:", [c["name"] for c in categories])


if __name__ == "__main__":
    main()
