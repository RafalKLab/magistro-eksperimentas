import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

# =========================================================
# EKSPERIMENTO KONFIGŪRACIJA
# =========================================================

DEVICE = "cpu"          # Pakeisk į "cuda", jei naudoji GPU
EPOCHS = 10
BATCH = 1
WORKERS = 2
LR = 1e-4
WEIGHT_DECAY = 1e-4

RESIZE_TO = (640, 640)  # (aukštis, plotis)
FREEZE_BACKBONE = True
USE_PRETRAINED = True

EVAL_EVERY = 2
SCORE_THRESH = 0.001

SEED = 42
SAVE_EVERY = 1
RESUME_CHECKPOINT = None   # Pvz. "runs/frcnn_resnet50_run/checkpoints/last.pth"

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "coco_dataset"

# Standartinė COCO struktūra: atskiri JSON failai ir paveikslų katalogai
TRAIN_JSON = DATASET_ROOT / "annotations" / "instances_train.json"
VAL_JSON = DATASET_ROOT / "annotations" / "instances_val.json"
TEST_JSON = DATASET_ROOT / "annotations" / "instances_test.json"

TRAIN_IMAGES_DIR = DATASET_ROOT / "train"
VAL_IMAGES_DIR = DATASET_ROOT / "val"
TEST_IMAGES_DIR = DATASET_ROOT / "test"

RUN_NAME = "frcnn_resnet50_cocoeval_run"
RUN_DIR = BASE_DIR / "runs" / RUN_NAME
CHECKPOINT_DIR = RUN_DIR / "checkpoints"
PLOTS_DIR = RUN_DIR / "plots"
RESULTS_DIR = RUN_DIR / "results"

HISTORY_CSV = RESULTS_DIR / "history.csv"
HISTORY_JSON = RESULTS_DIR / "history.json"
TEST_RESULTS_JSON = RESULTS_DIR / "test_results.json"
CONFIG_JSON = RESULTS_DIR / "config.json"

BEST_MODEL_PATH = CHECKPOINT_DIR / "best.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "last.pth"

# =========================================================
# PAGALBINĖS FUNKCIJOS
# =========================================================

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dirs():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def xywh_to_xyxy(x, y, w, h):
    return [x, y, x + w, y + h]


def xyxy_to_xywh(x1, y1, x2, y2):
    return [x1, y1, x2 - x1, y2 - y1]


def get_category_mappings(coco_json_path: Path):
    """
    Sukuria perėjimą tarp originalių COCO category_id ir nuoseklių modelio etikečių 1..N.
    0 paliekamas fonui.
    """
    data = load_json(coco_json_path)
    categories = sorted(data["categories"], key=lambda x: x["id"])

    cat_id_to_label = {}
    label_to_cat_id = {}
    category_names = {}

    for idx, cat in enumerate(categories, start=1):
        cat_id = int(cat["id"])
        cat_id_to_label[cat_id] = idx
        label_to_cat_id[idx] = cat_id
        category_names[cat_id] = cat.get("name", f"class_{cat_id}")

    return cat_id_to_label, label_to_cat_id, category_names


def validate_category_schema(reference_json: Path, other_jsons):
    """
    Patikrina, ar visose aibių anotacijose kategorijos sutampa.
    """
    ref = load_json(reference_json)
    ref_cats = sorted([(int(c["id"]), c.get("name", "")) for c in ref["categories"]])

    for json_path in other_jsons:
        data = load_json(json_path)
        cats = sorted([(int(c["id"]), c.get("name", "")) for c in data["categories"]])
        if cats != ref_cats:
            raise ValueError(
                f"Kategorijų schema nesutampa tarp {reference_json} ir {json_path}"
            )


# =========================================================
# DUOMENŲ RINKINYS
# =========================================================

class FRCNNCOCODataset(Dataset):
    def __init__(
        self,
        annotations_json: Path,
        images_dir: Path,
        cat_id_to_label: dict,
        resize_to=(640, 640),
    ):
        self.annotations_json = annotations_json
        self.images_dir = images_dir
        self.resize_to = resize_to  # (aukštis, plotis)
        self.cat_id_to_label = cat_id_to_label

        self.coco = COCO(str(annotations_json))
        self.image_ids = sorted(self.coco.getImgIds())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img_info = self.coco.loadImgs(image_id)[0]

        file_name = img_info["file_name"]
        image_path = self.images_dir / file_name

        if not image_path.exists():
            raise FileNotFoundError(f"Nerastas paveikslas: {image_path}")

        image = Image.open(image_path).convert("RGB")

        orig_w = int(img_info["width"])
        orig_h = int(img_info["height"])

        new_h, new_w = self.resize_to
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h

        image = F.resize(image, [new_h, new_w])
        image = F.to_tensor(image)

        ann_ids = self.coco.getAnnIds(imgIds=[image_id], iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            x1, y1, x2, y2 = xywh_to_xyxy(x, y, w, h)

            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y

            x1 = max(0.0, min(x1, new_w - 1))
            x2 = max(0.0, min(x2, new_w - 1))
            y1 = max(0.0, min(y1, new_h - 1))
            y2 = max(0.0, min(y2, new_h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            cat_id = int(ann["category_id"])
            if cat_id not in self.cat_id_to_label:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_id_to_label[cat_id])
            areas.append(float((x2 - x1) * (y2 - y1)))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            areas = torch.tensor(areas, dtype=torch.float32)
            iscrowd = torch.tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([int(image_id)], dtype=torch.int64),
            "area": areas,
            "iscrowd": iscrowd,
        }

        return image, target


# =========================================================
# MODELIS
# =========================================================

def build_model(num_classes: int, freeze_backbone: bool = True, pretrained: bool = True):
    weights = "DEFAULT" if pretrained else None
    model = fasterrcnn_resnet50_fpn(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False

    return model


# =========================================================
# NUOSTOLIŲ IR COCO METRIKŲ SKAIČIAVIMAS
# =========================================================

def compute_loss_components(loss_dict):
    out = {}
    for k, v in loss_dict.items():
        out[k] = float(v.detach().cpu().item())
    out["loss_total"] = float(sum(loss_dict.values()).detach().cpu().item())
    return out


def mean_loss_dict(loss_dicts):
    if not loss_dicts:
        return {
            "loss_classifier": 0.0,
            "loss_box_reg": 0.0,
            "loss_objectness": 0.0,
            "loss_rpn_box_reg": 0.0,
            "loss_total": 0.0,
        }

    keys = loss_dicts[0].keys()
    avg = {}
    for k in keys:
        avg[k] = sum(d[k] for d in loss_dicts) / len(loss_dicts)
    return avg


@torch.no_grad()
def evaluate_coco_metrics(model, data_loader, device, coco_gt: COCO, label_to_cat_id: dict, score_thresh=0.001):
    """
    Skaičiuoja COCO standartines metrikas naudojant pycocotools.COCOeval.
    """
    model.eval()

    predictions = []
    inference_times = []
    total_images = 0

    for images, targets in tqdm(data_loader, desc="COCO eval", leave=False):
        images = [img.to(device) for img in images]

        start = time.perf_counter()
        outputs = model(images)
        end = time.perf_counter()

        per_image_time = (end - start) / max(len(images), 1)
        inference_times.append(per_image_time)
        total_images += len(images)

        for output, target in zip(outputs, targets):
            image_id = int(target["image_id"].item())

            boxes = output["boxes"].detach().cpu()
            scores = output["scores"].detach().cpu()
            labels = output["labels"].detach().cpu()

            keep = scores >= score_thresh
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]

            for box, score, label in zip(boxes, scores, labels):
                label = int(label.item())
                if label not in label_to_cat_id:
                    continue

                x1, y1, x2, y2 = box.tolist()
                bbox_xywh = xyxy_to_xywh(x1, y1, x2, y2)

                predictions.append({
                    "image_id": image_id,
                    "category_id": int(label_to_cat_id[label]),
                    "bbox": [float(v) for v in bbox_xywh],
                    "score": float(score.item()),
                })

    avg_inference_time = float(sum(inference_times) / max(len(inference_times), 1))
    fps = float(1.0 / avg_inference_time) if avg_inference_time > 0 else 0.0

    # Jei prognozių nėra, COCOeval tiesiogiai neveiks korektiškai
    if len(predictions) == 0:
        return {
            "map_50": 0.0,
            "map_50_95": 0.0,
            "map_75": 0.0,
            "mar_1": 0.0,
            "mar_10": 0.0,
            "mar_100": 0.0,
            "avg_inference_time_sec": avg_inference_time,
            "fps": fps,
            "images_evaluated": total_images,
        }

    coco_dt = coco_gt.loadRes(predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats

    metrics = {
        "map_50_95": float(stats[0]),   # AP@[0.50:0.95]
        "map_50": float(stats[1]),      # AP@0.50
        "map_75": float(stats[2]),      # AP@0.75
        "mar_1": float(stats[6]),       # AR@1
        "mar_10": float(stats[7]),      # AR@10
        "mar_100": float(stats[8]),     # AR@100
        "avg_inference_time_sec": avg_inference_time,
        "fps": fps,
        "images_evaluated": total_images,
    }

    return metrics


# =========================================================
# MOKYMAS IR VALIDACIJA
# =========================================================

def train_one_epoch(model, data_loader, optimizer, device, epoch):
    model.train()

    epoch_loss_items = []
    progress = tqdm(data_loader, desc=f"Mokymas {epoch} ep.", leave=False)

    for images, targets in progress:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        losses_cpu = compute_loss_components(loss_dict)
        epoch_loss_items.append(losses_cpu)

        progress.set_postfix({
            "loss": f"{losses_cpu['loss_total']:.4f}",
            "cls": f"{losses_cpu.get('loss_classifier', 0.0):.4f}",
            "box": f"{losses_cpu.get('loss_box_reg', 0.0):.4f}",
        })

    return mean_loss_dict(epoch_loss_items)


@torch.no_grad()
def validate_losses(model, data_loader, device, epoch):
    """
    Faster R-CNN nuostolius grąžina tik train režime.
    Todėl validacijos nuostoliams skaičiuoti modelis laikomas train režime,
    bet gradientai neskaičiuojami.
    """
    model.train()

    epoch_loss_items = []
    progress = tqdm(data_loader, desc=f"Validacija {epoch} ep.", leave=False)

    for images, targets in progress:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses_cpu = compute_loss_components(loss_dict)
        epoch_loss_items.append(losses_cpu)

        progress.set_postfix({
            "val_loss": f"{losses_cpu['loss_total']:.4f}",
        })

    return mean_loss_dict(epoch_loss_items)


# =========================================================
# CHECKPOINT'AI
# =========================================================

def save_checkpoint(path, model, optimizer, epoch, best_metric, history, extra_config=None):
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_metric": best_metric,
        "history": history,
        "config": extra_config or {},
    }
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    epoch = ckpt.get("epoch", 0)
    best_metric = ckpt.get("best_metric", -1.0)
    history = ckpt.get("history", [])

    return epoch, best_metric, history


# =========================================================
# GRAFIKAI
# =========================================================

def plot_history(history, plots_dir: Path):
    if not history:
        return

    df = pd.DataFrame(history)

    def save_plot(x, y, title, ylabel, filename):
        plt.figure(figsize=(8, 5))
        plt.plot(df[x], df[y], marker="o")
        plt.title(title)
        plt.xlabel("Epoka")
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(plots_dir / filename, dpi=150)
        plt.close()

    if "train_loss_total" in df.columns:
        save_plot("epoch", "train_loss_total", "Mokymo nuostolis", "Nuostolis", "train_loss.png")

    if "val_loss_total" in df.columns:
        save_plot("epoch", "val_loss_total", "Validacijos nuostolis", "Nuostolis", "val_loss.png")

    if "map_50" in df.columns:
        valid = df.dropna(subset=["map_50"])
        if not valid.empty:
            plt.figure(figsize=(8, 5))
            plt.plot(valid["epoch"], valid["map_50"], marker="o")
            plt.title("AP@0.50")
            plt.xlabel("Epoka")
            plt.ylabel("AP@0.50")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(plots_dir / "ap50.png", dpi=150)
            plt.close()

    if "map_50_95" in df.columns:
        valid = df.dropna(subset=["map_50_95"])
        if not valid.empty:
            plt.figure(figsize=(8, 5))
            plt.plot(valid["epoch"], valid["map_50_95"], marker="o")
            plt.title("AP@0.50:0.95")
            plt.xlabel("Epoka")
            plt.ylabel("AP@0.50:0.95")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(plots_dir / "ap50_95.png", dpi=150)
            plt.close()

    if "map_75" in df.columns:
        valid = df.dropna(subset=["map_75"])
        if not valid.empty:
            plt.figure(figsize=(8, 5))
            plt.plot(valid["epoch"], valid["map_75"], marker="o")
            plt.title("AP@0.75")
            plt.xlabel("Epoka")
            plt.ylabel("AP@0.75")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(plots_dir / "ap75.png", dpi=150)
            plt.close()

    if "mar_100" in df.columns:
        valid = df.dropna(subset=["mar_100"])
        if not valid.empty:
            plt.figure(figsize=(8, 5))
            plt.plot(valid["epoch"], valid["mar_100"], marker="o")
            plt.title("AR@100")
            plt.xlabel("Epoka")
            plt.ylabel("AR@100")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(plots_dir / "ar100.png", dpi=150)
            plt.close()

    if "epoch_time_sec" in df.columns:
        save_plot("epoch", "epoch_time_sec", "Epokos trukmė", "Sekundės", "epoch_time.png")


# =========================================================
# PAGRINDINĖ VYKDYMO DALIS
# =========================================================

def main():
    set_seed(SEED)
    ensure_dirs()

    for required_file in [TRAIN_JSON, VAL_JSON, TEST_JSON]:
        if not required_file.exists():
            raise FileNotFoundError(f"Nerastas failas: {required_file}")

    for required_dir in [TRAIN_IMAGES_DIR, VAL_IMAGES_DIR, TEST_IMAGES_DIR]:
        if not required_dir.exists():
            raise FileNotFoundError(f"Nerastas katalogas: {required_dir}")

    validate_category_schema(TRAIN_JSON, [VAL_JSON, TEST_JSON])

    cat_id_to_label, label_to_cat_id, category_names = get_category_mappings(TRAIN_JSON)
    num_classes = len(cat_id_to_label) + 1  # + fonas

    config_to_save = {
        "DEVICE": DEVICE,
        "EPOCHS": EPOCHS,
        "BATCH": BATCH,
        "WORKERS": WORKERS,
        "LR": LR,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "RESIZE_TO": RESIZE_TO,
        "FREEZE_BACKBONE": FREEZE_BACKBONE,
        "USE_PRETRAINED": USE_PRETRAINED,
        "EVAL_EVERY": EVAL_EVERY,
        "SCORE_THRESH": SCORE_THRESH,
        "SEED": SEED,
        "NUM_CLASSES": num_classes,
        "DATASET_ROOT": str(DATASET_ROOT),
        "TRAIN_JSON": str(TRAIN_JSON),
        "VAL_JSON": str(VAL_JSON),
        "TEST_JSON": str(TEST_JSON),
        "TRAIN_IMAGES_DIR": str(TRAIN_IMAGES_DIR),
        "VAL_IMAGES_DIR": str(VAL_IMAGES_DIR),
        "TEST_IMAGES_DIR": str(TEST_IMAGES_DIR),
        "cat_id_to_label": cat_id_to_label,
        "label_to_cat_id": label_to_cat_id,
        "category_names": category_names,
        "selection_metric": "map_50",
        "evaluation_backend": "pycocotools.COCOeval",
    }
    save_json(config_to_save, CONFIG_JSON)

    print("=" * 70)
    print("Faster R-CNN mokymas su COCOeval")
    print(f"DEVICE:            {DEVICE}")
    print(f"EPOCHS:            {EPOCHS}")
    print(f"BATCH:             {BATCH}")
    print(f"WORKERS:           {WORKERS}")
    print(f"LR:                {LR}")
    print(f"WEIGHT_DECAY:      {WEIGHT_DECAY}")
    print(f"RESIZE_TO:         {RESIZE_TO}")
    print(f"FREEZE_BACKBONE:   {FREEZE_BACKBONE}")
    print(f"EVAL_EVERY:        {EVAL_EVERY}")
    print(f"SCORE_THRESH:      {SCORE_THRESH}")
    print(f"NUM_CLASSES:       {num_classes}")
    print(f"RUN_DIR:           {RUN_DIR}")
    print("=" * 70)

    device = torch.device(DEVICE)

    train_dataset = FRCNNCOCODataset(
        TRAIN_JSON, TRAIN_IMAGES_DIR, cat_id_to_label=cat_id_to_label, resize_to=RESIZE_TO
    )
    val_dataset = FRCNNCOCODataset(
        VAL_JSON, VAL_IMAGES_DIR, cat_id_to_label=cat_id_to_label, resize_to=RESIZE_TO
    )
    test_dataset = FRCNNCOCODataset(
        TEST_JSON, TEST_IMAGES_DIR, cat_id_to_label=cat_id_to_label, resize_to=RESIZE_TO
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH,
        shuffle=True,
        num_workers=WORKERS,
        collate_fn=collate_fn,
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH,
        shuffle=False,
        num_workers=WORKERS,
        collate_fn=collate_fn,
        pin_memory=(DEVICE == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH,
        shuffle=False,
        num_workers=WORKERS,
        collate_fn=collate_fn,
        pin_memory=(DEVICE == "cuda"),
    )

    print(f"Mokymo vaizdų skaičius:      {len(train_dataset)}")
    print(f"Validacijos vaizdų skaičius: {len(val_dataset)}")
    print(f"Testo vaizdų skaičius:       {len(test_dataset)}")

    model = build_model(
        num_classes=num_classes,
        freeze_backbone=FREEZE_BACKBONE,
        pretrained=USE_PRETRAINED,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)

    start_epoch = 1
    best_metric = -1.0
    history = []

    resume_path = RESUME_CHECKPOINT
    if resume_path is None and LAST_MODEL_PATH.exists():
        resume_path = str(LAST_MODEL_PATH)

    if resume_path is not None and Path(resume_path).exists():
        print(f"\n[Resume] Įkeltas checkpoint: {resume_path}")
        loaded_epoch, best_metric, history = load_checkpoint(
            resume_path, model, optimizer=optimizer, device=device
        )
        start_epoch = loaded_epoch + 1
        print(f"[Resume] Tęsiama nuo epokos: {start_epoch}")
        print(f"[Resume] Geriausia metrika: {best_metric:.6f}")

    total_train_start = time.time()

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()

        train_losses = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_losses = validate_losses(model, val_loader, device, epoch)

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss_total": train_losses["loss_total"],
            "train_loss_classifier": train_losses.get("loss_classifier", 0.0),
            "train_loss_box_reg": train_losses.get("loss_box_reg", 0.0),
            "train_loss_objectness": train_losses.get("loss_objectness", 0.0),
            "train_loss_rpn_box_reg": train_losses.get("loss_rpn_box_reg", 0.0),
            "val_loss_total": val_losses["loss_total"],
            "val_loss_classifier": val_losses.get("loss_classifier", 0.0),
            "val_loss_box_reg": val_losses.get("loss_box_reg", 0.0),
            "val_loss_objectness": val_losses.get("loss_objectness", 0.0),
            "val_loss_rpn_box_reg": val_losses.get("loss_rpn_box_reg", 0.0),
            "map_50": None,
            "map_50_95": None,
            "map_75": None,
            "mar_1": None,
            "mar_10": None,
            "mar_100": None,
            "val_avg_inference_time_sec": None,
            "val_fps": None,
            "epoch_time_sec": None,
        }

        # Kas N epokų skaičiuojamos COCO detekcijos metrikos
        if epoch % EVAL_EVERY == 0:
            det_metrics = evaluate_coco_metrics(
                model=model,
                data_loader=val_loader,
                device=device,
                coco_gt=val_dataset.coco,
                label_to_cat_id=label_to_cat_id,
                score_thresh=SCORE_THRESH,
            )

            row["map_50"] = det_metrics["map_50"]
            row["map_50_95"] = det_metrics["map_50_95"]
            row["map_75"] = det_metrics["map_75"]
            row["mar_1"] = det_metrics["mar_1"]
            row["mar_10"] = det_metrics["mar_10"]
            row["mar_100"] = det_metrics["mar_100"]
            row["val_avg_inference_time_sec"] = det_metrics["avg_inference_time_sec"]
            row["val_fps"] = det_metrics["fps"]

            current_metric = det_metrics["map_50"]

            print(
                f"\n[Eval @ epoch {epoch}] "
                f"AP@0.50={det_metrics['map_50']:.4f} | "
                f"AP@0.50:0.95={det_metrics['map_50_95']:.4f} | "
                f"AP@0.75={det_metrics['map_75']:.4f} | "
                f"AR@100={det_metrics['mar_100']:.4f} | "
                f"Inferencija/vz.={det_metrics['avg_inference_time_sec']:.4f}s"
            )

            if current_metric > best_metric:
                best_metric = current_metric
                save_checkpoint(
                    BEST_MODEL_PATH,
                    model,
                    optimizer,
                    epoch,
                    best_metric,
                    history + [row],
                    extra_config=config_to_save,
                )
                print(f"[Best] Išsaugotas naujas geriausias modelis: {BEST_MODEL_PATH}")

        epoch_end = time.time()
        row["epoch_time_sec"] = epoch_end - epoch_start
        history.append(row)

        pd.DataFrame(history).to_csv(HISTORY_CSV, index=False)
        save_json(history, HISTORY_JSON)

        save_checkpoint(
            LAST_MODEL_PATH,
            model,
            optimizer,
            epoch,
            best_metric,
            history,
            extra_config=config_to_save,
        )

        if epoch % SAVE_EVERY == 0:
            epoch_ckpt = CHECKPOINT_DIR / f"checkpoint_epoch_{epoch:03d}.pth"
            save_checkpoint(
                epoch_ckpt,
                model,
                optimizer,
                epoch,
                best_metric,
                history,
                extra_config=config_to_save,
            )

        plot_history(history, PLOTS_DIR)

        print(
            f"[Epoch {epoch}/{EPOCHS}] "
            f"train_loss={row['train_loss_total']:.4f} | "
            f"val_loss={row['val_loss_total']:.4f} | "
            f"time={format_seconds(row['epoch_time_sec'])}"
        )

    total_train_end = time.time()
    total_train_time = total_train_end - total_train_start

    print("\n" + "=" * 70)
    print(f"Mokymas baigtas. Bendra trukmė: {format_seconds(total_train_time)}")
    print("=" * 70)

    # -----------------------------------------------------
    # GALUTINIS TESTAS SU GERIAUSIU MODELIU
    # -----------------------------------------------------
    if BEST_MODEL_PATH.exists():
        print(f"\nĮkeliamas geriausias modelis galutiniam testui: {BEST_MODEL_PATH}")
        load_checkpoint(BEST_MODEL_PATH, model, optimizer=None, device=device)
    else:
        print("\nFailas best.pth nerastas, naudojamas paskutinis modelis.")

    test_metrics = evaluate_coco_metrics(
        model=model,
        data_loader=test_loader,
        device=device,
        coco_gt=test_dataset.coco,
        label_to_cat_id=label_to_cat_id,
        score_thresh=SCORE_THRESH,
    )

    model_path_for_size = BEST_MODEL_PATH if BEST_MODEL_PATH.exists() else LAST_MODEL_PATH
    model_size_mb = os.path.getsize(model_path_for_size) / (1024 * 1024)

    final_test_results = {
        "map_50": test_metrics["map_50"],
        "map_50_95": test_metrics["map_50_95"],
        "map_75": test_metrics["map_75"],
        "mar_1": test_metrics["mar_1"],
        "mar_10": test_metrics["mar_10"],
        "mar_100": test_metrics["mar_100"],
        "avg_inference_time_sec": test_metrics["avg_inference_time_sec"],
        "fps": test_metrics["fps"],
        "model_size_mb": model_size_mb,
        "total_training_time_sec": total_train_time,
        "total_training_time_hms": format_seconds(total_train_time),
        "best_metric_used_for_selection": "map_50",
        "best_metric_value": best_metric,
        "evaluation_backend": "pycocotools.COCOeval",
    }

    save_json(final_test_results, TEST_RESULTS_JSON)

    print("\nGALUTINIAI TESTO REZULTATAI")
    print("-" * 70)
    print(f"AP@0.50:          {final_test_results['map_50']:.4f}")
    print(f"AP@0.50:0.95:     {final_test_results['map_50_95']:.4f}")
    print(f"AP@0.75:          {final_test_results['map_75']:.4f}")
    print(f"AR@1:             {final_test_results['mar_1']:.4f}")
    print(f"AR@10:            {final_test_results['mar_10']:.4f}")
    print(f"AR@100:           {final_test_results['mar_100']:.4f}")
    print(f"Inferencija / img: {final_test_results['avg_inference_time_sec']:.4f} s")
    print(f"FPS:              {final_test_results['fps']:.2f}")
    print(f"Modelio dydis:    {final_test_results['model_size_mb']:.2f} MB")
    print(f"Mokymo trukmė:    {final_test_results['total_training_time_hms']}")
    print("-" * 70)
    print(f"History CSV:      {HISTORY_CSV}")
    print(f"History JSON:     {HISTORY_JSON}")
    print(f"Test results:     {TEST_RESULTS_JSON}")
    print(f"Plots dir:        {PLOTS_DIR}")
    print(f"Best model:       {BEST_MODEL_PATH}")
    print(f"Last model:       {LAST_MODEL_PATH}")


if __name__ == "__main__":
    main()