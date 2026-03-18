import ast
import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

# Daroma prielaida, kad skriptas paleidžiamas iš faster-r-cnn/ katalogo,
# o pirminiai duomenys yra ../archive/
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = (BASE_DIR / ".." / "archive").resolve()

SRC_IMAGES_DIR = DATA_DIR / "images"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
IMAGE_IDS_CSV = DATA_DIR / "image_ids.csv"
CATEGORIES_CSV = DATA_DIR / "categories.csv"

OUT_DIR = BASE_DIR / "coco_dataset"
ANNOTATIONS_DIR = OUT_DIR / "annotations"

VAL_RATIO = 0.15
SEED = 42
COPY_IMAGES = True


def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        (OUT_DIR / split).mkdir(parents=True, exist_ok=True)


def parse_bbox(bbox_str):
    """
    CSV faile bbox saugomas formatu:
    [x, y, w, h]

    Reikšmės yra normalizuotos intervale [0, 1],
    kur x ir y žymi viršutinį kairįjį kampą.
    """
    bbox = ast.literal_eval(bbox_str)
    x, y, w, h = map(float, bbox)
    return x, y, w, h


def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def load_maps():
    """
    Įkelia paveikslų ir kategorijų atitikmenis.
    """
    img_ids = pd.read_csv(IMAGE_IDS_CSV)
    img_ids["id"] = img_ids["id"].astype(int)
    img_map = {int(row["id"]): str(row["file_name"]) for _, row in img_ids.iterrows()}

    cats = pd.read_csv(CATEGORIES_CSV).sort_values("id")
    categories = []
    for _, row in cats.iterrows():
        categories.append({
            "id": int(row["id"]),
            "name": str(row["name"]),
            "supercategory": "signature"
        })

    return img_map, categories


def copy_images(image_ids, img_map, split):
    """
    Nukopijuoja arba susieja konkretaus skaidinio paveikslus.
    Grąžina image_id -> kelias žemėlapį.
    """
    resolved_paths = {}

    for image_id in image_ids:
        image_id = int(image_id)

        if image_id not in img_map:
            continue

        file_name = img_map[image_id]
        src = SRC_IMAGES_DIR / file_name

        if not src.exists():
            raise FileNotFoundError(f"Nerastas paveikslas: {src}")

        if COPY_IMAGES:
            dst = OUT_DIR / split / file_name
            shutil.copy2(src, dst)
            resolved_paths[image_id] = str(dst.resolve())
        else:
            resolved_paths[image_id] = str(src.resolve())

    return resolved_paths


def build_coco_split(df, image_ids, img_map, image_paths, categories, split_name):
    """
    Sugeneruoja vieno skaidinio COCO struktūrą:
    images, annotations, categories.
    """
    grouped = df.groupby("image_id")

    images = []
    annotations = []
    annotation_id = 1

    for image_id in image_ids:
        image_id = int(image_id)

        if image_id not in img_map:
            continue
        if image_id not in image_paths:
            continue

        file_name = img_map[image_id]
        image_path = Path(image_paths[image_id])

        if not image_path.exists():
            raise FileNotFoundError(f"Nerastas paveikslas: {image_path}")

        with Image.open(image_path) as img:
            width, height = img.size

        images.append({
            "id": image_id,
            "file_name": file_name,
            "width": int(width),
            "height": int(height),
        })

        if image_id not in grouped.groups:
            continue

        rows = grouped.get_group(image_id)

        for _, row in rows.iterrows():
            x, y, w, h = parse_bbox(row["bbox"])

            # Normalizuotas xywh -> absoliutus xywh
            x_abs = x * width
            y_abs = y * height
            w_abs = w * width
            h_abs = h * height

            # Apsauga nuo išėjimo už vaizdo ribų
            x_abs = clamp(x_abs, 0, width - 1)
            y_abs = clamp(y_abs, 0, height - 1)

            # Užtikrinama, kad dėžutė neišeitų už vaizdo ribų
            w_abs = max(0.0, min(w_abs, width - x_abs))
            h_abs = max(0.0, min(h_abs, height - y_abs))

            if w_abs <= 0 or h_abs <= 0:
                continue

            category_id = int(row["category_id"])
            area = float(w_abs * h_abs)

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [
                    round(float(x_abs), 4),
                    round(float(y_abs), 4),
                    round(float(w_abs), 4),
                    round(float(h_abs), 4),
                ],
                "area": round(area, 4),
                "iscrowd": 0,
            })
            annotation_id += 1

    coco_dict = {
        "info": {
            "description": f"SignverOD {split_name} split",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    return coco_dict


def save_json(data, path: Path):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ensure_dirs()
    img_map, categories = load_maps()

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    train_df["image_id"] = train_df["image_id"].astype(int)
    test_df["image_id"] = test_df["image_id"].astype(int)

    all_train_images = sorted(train_df["image_id"].unique().tolist())
    shuffled = pd.Series(all_train_images).sample(frac=1.0, random_state=SEED).tolist()

    val_count = max(1, int(len(shuffled) * VAL_RATIO))
    val_images = sorted(set(shuffled[:val_count]))
    train_images = sorted(set(shuffled[val_count:]))
    test_images = sorted(test_df["image_id"].unique().tolist())

    print(f"Mokymo vaizdų skaičius:      {len(train_images)}")
    print(f"Validacijos vaizdų skaičius: {len(val_images)}")
    print(f"Testo vaizdų skaičius:       {len(test_images)}")

    train_paths = copy_images(train_images, img_map, "train")
    val_paths = copy_images(val_images, img_map, "val")
    test_paths = copy_images(test_images, img_map, "test")

    train_json = build_coco_split(
        df=train_df,
        image_ids=train_images,
        img_map=img_map,
        image_paths=train_paths,
        categories=categories,
        split_name="train",
    )

    val_json = build_coco_split(
        df=train_df,
        image_ids=val_images,
        img_map=img_map,
        image_paths=val_paths,
        categories=categories,
        split_name="val",
    )

    test_json = build_coco_split(
        df=test_df,
        image_ids=test_images,
        img_map=img_map,
        image_paths=test_paths,
        categories=categories,
        split_name="test",
    )

    metadata = {
        "dataset_name": "signverod_coco",
        "format": "COCO",
        "num_classes_without_background": len(categories),
        "num_classes_with_background": len(categories) + 1,
        "background_class_id": 0,
        "category_mapping": {str(cat["id"]): cat["name"] for cat in categories},
        "val_ratio": VAL_RATIO,
        "seed": SEED,
        "copied_images": COPY_IMAGES,
        "splits": {
            "train_images": len(train_json["images"]),
            "train_annotations": len(train_json["annotations"]),
            "val_images": len(val_json["images"]),
            "val_annotations": len(val_json["annotations"]),
            "test_images": len(test_json["images"]),
            "test_annotations": len(test_json["annotations"]),
        },
    }

    save_json(train_json, ANNOTATIONS_DIR / "instances_train.json")
    save_json(val_json, ANNOTATIONS_DIR / "instances_val.json")
    save_json(test_json, ANNOTATIONS_DIR / "instances_test.json")
    save_json(metadata, OUT_DIR / "metadata.json")

    print("\nCOCO duomenų rinkinys sėkmingai paruoštas kataloge:")
    print(OUT_DIR)

    print("\nSugeneruoti failai:")
    print(ANNOTATIONS_DIR / "instances_train.json")
    print(ANNOTATIONS_DIR / "instances_val.json")
    print(ANNOTATIONS_DIR / "instances_test.json")
    print(OUT_DIR / "metadata.json")


if __name__ == "__main__":
    main()