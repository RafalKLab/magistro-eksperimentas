import ast
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

# katalog gdzie leży ten skrypt
BASE_DIR = Path(__file__).resolve().parent

# dane są w ../archive względem folderu yolo
DATA_DIR = (BASE_DIR / ".." / "archive").resolve()

IMAGES_DIR = DATA_DIR / "images"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
IMAGE_IDS_CSV = DATA_DIR / "image_ids.csv"
CATEGORIES_CSV = DATA_DIR / "categories.csv"

# output zapisujemy lokalnie w folderze yolo (obok skryptu)
OUT_DIR = BASE_DIR / "sanity_out"
OUT_DIR.mkdir(exist_ok=True)

SAMPLES_PER_SPLIT = 3  # ile obrazów sprawdzić z train i test

def parse_bbox(bbox_str):
    # np. "[0.146..., 0.817..., 0.339..., 0.027...]"
    b = ast.literal_eval(bbox_str)
    x, y, w, h = map(float, b)
    return x, y, w, h

def denorm_to_pixels(x, y, w, h, W, H):
    # bbox: x,y,w,h w [0..1] gdzie x,y = top-left
    x1 = x * W
    y1 = y * H
    x2 = (x + w) * W
    y2 = (y + h) * H
    return x1, y1, x2, y2

def load_maps():
    img_ids = pd.read_csv(IMAGE_IDS_CSV)
    img_ids["id"] = img_ids["id"].astype(int)

    img_map = {
        int(r["id"]): (r["file_name"], int(float(r["width"])), int(float(r["height"])))
        for _, r in img_ids.iterrows()
    }

    cats = pd.read_csv(CATEGORIES_CSV)
    cat_map = {int(r["id"]): r["name"] for _, r in cats.iterrows()}

    return img_map, cat_map

def draw_sample(df, img_map, cat_map, split_name):
    # bierzemy unikalne image_id
    image_ids = df["image_id"].astype(int).unique().tolist()[:SAMPLES_PER_SPLIT]

    for image_id in image_ids:
        if image_id not in img_map:
            print(f"[WARN] image_id {image_id} not in image_ids.csv")
            continue

        file_name, W_expected, H_expected = img_map[image_id]
        img_path = IMAGES_DIR / file_name

        if not img_path.exists():
            print(f"[WARN] Missing image file: {img_path}")
            continue

        img = Image.open(img_path).convert("RGB")
        W, H = img.size

        # szybka kontrola zgodności rozmiarów
        if W != W_expected or H != H_expected:
            print(f"[WARN] Size mismatch for {file_name}: img.size={W}x{H}, csv={W_expected}x{H_expected}")

        draw = ImageDraw.Draw(img)

        rows = df[df["image_id"].astype(int) == image_id]
        for _, r in rows.iterrows():
            cid = int(r["category_id"])
            if cid != 1:
                continue

            x, y, w, h = parse_bbox(r["bbox"])
            x1, y1, x2, y2 = denorm_to_pixels(x, y, w, h, W, H)

            draw.rectangle([x1, y1, x2, y2], outline="red", width=6)
            draw.text((x1, max(0, y1 - 20)), "signature", fill="red")

        out_path = OUT_DIR / f"{split_name}_imageid_{image_id}_{Path(file_name).stem}.png"
        img.save(out_path)
        print("Saved:", out_path)

def main():
    img_map, cat_map = load_maps()

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    # Sortowanie po image_id, żeby próbka była przewidywalna
    train_df = train_df.sort_values(["image_id", "id"])
    test_df = test_df.sort_values(["image_id", "id"])

    draw_sample(train_df, img_map, cat_map, "train")
    draw_sample(test_df, img_map, cat_map, "test")

    print("\nGotowe. Otwórz pliki z folderu sanity_out i sprawdź czy bbox trafiają w obiekty.")

if __name__ == "__main__":
    main()
