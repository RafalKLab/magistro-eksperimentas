from pathlib import Path
from ultralytics import YOLO

import torch
import torchvision.transforms.functional as TF
from PIL import Image

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "runlogs" / "signverod_4cls_cpu_yolov8n" / "weights" / "best.pt"

EXTERNAL_DIR = (BASE / ".." / "external").resolve()

OUT_DIR = BASE / "manual_preds" / "external_pred"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"
IMGSZ = 960
CONF = 0.10
IOU = 0.45

TMP_DIR = OUT_DIR / "_preproc_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def to_3ch(x: torch.Tensor) -> torch.Tensor:
    # x: (C,H,W)
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    return x


def autocontrast(x: torch.Tensor, eps=1e-6) -> torch.Tensor:
    # per-channel min-max to [0,1]
    # x in [0,1], shape (C,H,W)
    c, h, w = x.shape
    x2 = x.view(c, -1)
    mn = x2.min(dim=1).values.view(c, 1, 1)
    mx = x2.max(dim=1).values.view(c, 1, 1)
    return ((x - mn) / (mx - mn + eps)).clamp(0, 1)


def adjust_gamma(x: torch.Tensor, gamma: float) -> torch.Tensor:
    # x in [0,1]
    return x.clamp(0, 1) ** gamma


def gaussian_blur(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    # very light blur via conv (depthwise)
    # x: (C,H,W)
    if k < 3:
        return x
    device = x.device
    c = x.shape[0]
    # simple gaussian-ish kernel
    if k == 3:
        ker = torch.tensor([[1, 2, 1],
                            [2, 4, 2],
                            [1, 2, 1]], dtype=torch.float32, device=device)
        ker = ker / ker.sum()
    else:
        raise ValueError("Only k=3 supported here for simplicity")

    ker = ker.view(1, 1, k, k).repeat(c, 1, 1, 1)  # (C,1,k,k)
    x4 = x.unsqueeze(0)  # (1,C,H,W)
    y = torch.nn.functional.conv2d(x4, ker, padding=k // 2, groups=c)
    return y.squeeze(0)


def unsharp_mask(x: torch.Tensor, amount: float = 0.6) -> torch.Tensor:
    # x + amount*(x - blur(x))
    blur = gaussian_blur(x, k=3)
    sharp = x + amount * (x - blur)
    return sharp.clamp(0, 1)


def grayscale3(x: torch.Tensor) -> torch.Tensor:
    # convert to grayscale and back to 3ch
    if x.shape[0] == 1:
        return x.repeat(3, 1, 1)
    g = TF.rgb_to_grayscale(x, num_output_channels=1)
    return g.repeat(3, 1, 1)


def preprocess_variants(pil_img: Image.Image) -> dict[str, Image.Image]:
    # to tensor [0,1] float, shape (C,H,W)
    x = TF.to_tensor(pil_img)  # RGB by default
    x = to_3ch(x)

    variants = {}

    # 0) raw
    variants["raw"] = TF.to_pil_image(x)

    # 1) autocontrast
    v = autocontrast(x)
    variants["autocontrast"] = TF.to_pil_image(v)

    # 2) gamma brighten (phone underexposed): gamma < 1 brightens
    v = adjust_gamma(x, gamma=0.75)
    variants["gamma075"] = TF.to_pil_image(v)

    # 3) gamma darken (if overexposed): gamma > 1 darkens
    v = adjust_gamma(x, gamma=1.25)
    variants["gamma125"] = TF.to_pil_image(v)

    # 4) unsharp mask (light)
    v = unsharp_mask(x, amount=0.6)
    variants["unsharp06"] = TF.to_pil_image(v)

    # 5) grayscale -> 3ch (experiment)
    v = grayscale3(x)
    variants["gray3"] = TF.to_pil_image(v)

    # 6) gray3 + autocontrast (sometimes helps)
    v = autocontrast(grayscale3(x))
    variants["gray3_autocontrast"] = TF.to_pil_image(v)

    return variants


def save_preprocessed_images(img_paths: list[Path]) -> dict[str, list[Path]]:
    # returns mapping: variant_name -> list of saved paths
    by_variant: dict[str, list[Path]] = {}

    for p in img_paths:
        pil = Image.open(p).convert("RGB")
        vars = preprocess_variants(pil)

        for vname, vimg in vars.items():
            vdir = TMP_DIR / vname
            vdir.mkdir(parents=True, exist_ok=True)
            out_p = vdir / p.name
            vimg.save(out_p, quality=95)
            by_variant.setdefault(vname, []).append(out_p)

    return by_variant


def run_yolo_on_variants(model: YOLO, variant_paths: dict[str, list[Path]]):
    for vname, paths in variant_paths.items():
        print(f"\n=== Variant: {vname} | images: {len(paths)} ===")
        model.predict(
            source=[str(p) for p in paths],
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            device=DEVICE,
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(OUT_DIR),
            name=f"pred_{vname}",
            exist_ok=True,
        )
        print("Saved to:", OUT_DIR / f"pred_{vname}")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Nie znaleziono best.pt: {MODEL_PATH}")
    if not EXTERNAL_DIR.exists():
        raise FileNotFoundError(f"Nie znaleziono folderu external: {EXTERNAL_DIR}")

    imgs = sorted([p for p in EXTERNAL_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    if not imgs:
        raise RuntimeError(f"Brak obrazów w {EXTERNAL_DIR}")

    print("Model:", MODEL_PATH)
    print("External dir:", EXTERNAL_DIR)
    print("Images:", [p.name for p in imgs])
    print("Tmp preproc:", TMP_DIR)
    print("Output:", OUT_DIR)

    model = YOLO(str(MODEL_PATH))

    variant_paths = save_preprocessed_images(imgs)
    run_yolo_on_variants(model, variant_paths)

    print("\nGotowe.")
    print("Wyniki:", OUT_DIR)


if __name__ == "__main__":
    main()
