from pathlib import Path
import time
import json

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import torchvision.transforms.functional as TF
from torchvision.ops import box_convert

from PIL import Image

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from tqdm import tqdm


# =========================
# === KONFIG
# =========================
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = (BASE_DIR / "coco_dataset").resolve()
ANN_DIR = DATASET_DIR / "annotations"

TRAIN_JSON = ANN_DIR / "instances_train.json"
VAL_JSON = ANN_DIR / "instances_val.json"

RUNS_DIR = (BASE_DIR / "runlogs_torch").resolve()
RUN_NAME = "signverod_fasterrcnn_cpu_pilot"
OUT_DIR = RUNS_DIR / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"  # zmienisz na "cuda" na GPU
EPOCHS = 10
BATCH = 1
WORKERS = 2
LR = 1e-4
WEIGHT_DECAY = 1e-4

RESIZE_TO = (640, 640)  # (H, W)
FREEZE_BACKBONE = True

EVAL_EVERY = 1
SCORE_THRESH = 0.001


# =========================
# ====== DATASET COCO =====
# =========================
class CocoDetectionDataset(Dataset):
    def __init__(self, ann_json: Path, images_root: Path, resize_to=(640, 640)):
        self.ann_json = ann_json
        self.images_root = images_root
        self.resize_to = resize_to

        coco = json.loads(ann_json.read_text(encoding="utf-8"))

        self.images = {img["id"]: img for img in coco["images"]}

        anns_by_img = {}
        for ann in coco["annotations"]:
            anns_by_img.setdefault(ann["image_id"], []).append(ann)
        self.anns_by_img = anns_by_img

        self.categories = coco["categories"]
        self.cat_ids = sorted([c["id"] for c in self.categories])

        self.cat_to_label = {cat_id: i + 1 for i, cat_id in enumerate(self.cat_ids)}
        self.label_to_cat = {v: k for k, v in self.cat_to_label.items()}

        self.image_ids = []
        for image_id, img in self.images.items():
            p = self.images_root / img["file_name"]
            if p.exists():
                self.image_ids.append(int(image_id))

        self.image_ids = sorted(self.image_ids)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        img_info = self.images[image_id]
        img_path = self.images_root / img_info["file_name"]

        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size

        anns = self.anns_by_img.get(image_id, [])
        boxes = []
        labels = []

        for a in anns:
            x, y, w, h = a["bbox"]  # COCO px xywh
            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h
            if (x2 - x1) <= 1e-3 or (y2 - y1) <= 1e-3:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_to_label[int(a["category_id"])])

        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)

        new_h, new_w = self.resize_to
        img = TF.resize(img, [new_h, new_w])
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h

        if boxes.numel() > 0:
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y

        img_t = TF.to_tensor(img)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
        }
        return img_t, target


def collate_fn(batch):
    return tuple(zip(*batch))


# =========================
# ========= MODEL =========
# =========================
def build_model(num_classes: int):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if FREEZE_BACKBONE:
        for _, param in model.backbone.body.named_parameters():
            param.requires_grad = False

    return model


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.train()  # loss only in train-mode
    total = 0.0
    n = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values()).item()
        total += loss
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def coco_eval_map(model, dataset: CocoDetectionDataset, loader: DataLoader, device: torch.device, ann_json: Path):
    model.eval()
    coco_gt = COCO(str(ann_json))
    results = []

    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            image_id = int(tgt["image_id"].item())
            img_info = dataset.images[image_id]
            orig_w = float(img_info["width"])
            orig_h = float(img_info["height"])

            new_h, new_w = dataset.resize_to
            sx = orig_w / float(new_w)
            sy = orig_h / float(new_h)

            boxes = out["boxes"].detach().cpu()
            scores = out["scores"].detach().cpu()
            labels = out["labels"].detach().cpu()

            if boxes.numel() == 0:
                continue

            keep = scores >= SCORE_THRESH
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
            if boxes.numel() == 0:
                continue

            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
            boxes_xywh = box_convert(boxes, in_fmt="xyxy", out_fmt="xywh")

            for b, s, lab in zip(boxes_xywh, scores, labels):
                lab = int(lab.item())
                cat_id = dataset.label_to_cat.get(lab)
                if cat_id is None:
                    continue
                results.append({
                    "image_id": image_id,
                    "category_id": int(cat_id),
                    "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                    "score": float(s.item()),
                })

    if not results:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0}

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return {
        "mAP": float(coco_eval.stats[0]),
        "AP50": float(coco_eval.stats[1]),
        "AP75": float(coco_eval.stats[2]),
    }


def main():
    device = torch.device(DEVICE)

    train_ds = CocoDetectionDataset(TRAIN_JSON, DATASET_DIR, resize_to=RESIZE_TO)
    val_ds = CocoDetectionDataset(VAL_JSON, DATASET_DIR, resize_to=RESIZE_TO)

    num_classes = len(train_ds.cat_ids) + 1

    train_loader = DataLoader(
        train_ds, batch_size=BATCH, shuffle=True, num_workers=WORKERS,
        collate_fn=collate_fn, pin_memory=(DEVICE == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS,
        collate_fn=collate_fn, pin_memory=(DEVICE == "cuda")
    )

    model = build_model(num_classes=num_classes).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)

    print("Dataset:", DATASET_DIR)
    print("Train images:", len(train_ds), "Val images:", len(val_ds))
    print("Classes (K):", len(train_ds.cat_ids), "num_classes(with bg):", num_classes)
    print("Device:", device)
    print("Resize:", RESIZE_TO, "Freeze backbone:", FREEZE_BACKBONE)
    print("Out:", OUT_DIR)

    log_path = OUT_DIR / "log.txt"
    best_map = -1.0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()

        running = 0.0
        steps = 0

        pbar = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Epoch {epoch}/{EPOCHS}",
            leave=True,
            dynamic_ncols=True
        )

        for step, (images, targets) in enumerate(pbar, start=1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_val = float(loss.item())
            running += loss_val
            steps += 1

            pbar.set_postfix(loss=f"{loss_val:.3f}", avg=f"{(running/steps):.3f}", step=f"{step}/{len(train_loader)}")

        train_loss = running / max(steps, 1)
        val_loss = evaluate_loss(model, val_loader, device)

        metrics = None
        if (epoch % EVAL_EVERY) == 0:
            metrics = coco_eval_map(model, val_ds, val_loader, device, VAL_JSON)

        dt = time.time() - t0

        if metrics:
            msg = (
                f"epoch {epoch}/{EPOCHS} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"mAP={metrics['mAP']:.4f} | AP50={metrics['AP50']:.4f} | AP75={metrics['AP75']:.4f} | "
                f"time={dt:.1f}s"
            )
        else:
            msg = f"epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | time={dt:.1f}s"

        print(msg)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

        if metrics and metrics["mAP"] > best_map:
            best_map = metrics["mAP"]
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "metrics": metrics}, OUT_DIR / "best.pt")

    print("Done. Best mAP:", best_map)
    print("Saved:", OUT_DIR / "best.pt")


if __name__ == "__main__":
    main()
