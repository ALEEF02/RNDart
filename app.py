import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

from flask import Flask, render_template, jsonify, send_from_directory
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import (
    convnext_base,
    ConvNeXt_Base_Weights,
    maxvit_t,
    MaxVit_T_Weights,
    resnet18,
    ResNet18_Weights,
)
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from ultralytics import YOLO
import sqlite3

# ---------------- Logging setup ----------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------- Configuration ----------------

HIGH_IMAGE_SIZE = 640
LOW_IMAGE_SIZE = 56  # low-res stream

# Threshold at which we say "this image is interesting"
DETECTOR_INTERESTING_THRESHOLD = 0.001
CLASSIFICATION_INTERESTING_THRESHOLD = 0.3

# Minimum score for a detection to show up in the UI (bounding boxes)
DETECTION_SCORE_MIN = 0.0003

# How many detections per model to keep
MAX_DETECTIONS_PER_MODEL = 3

# How many top classifications per classifier to show
MAX_CLASS_PREDICTIONS = 3

# Base dirs (will be bind-mounted from host, but we ensure them here)
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
DATA_DIR = BASE_DIR / "data"

IMAGES_DIR_HIGH = IMAGES_DIR / "high"
IMAGES_DIR_LOW = IMAGES_DIR / "low"

IMAGES_DIR_HIGH.mkdir(parents=True, exist_ok=True)
IMAGES_DIR_LOW.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# SQLite DB lives inside data/
DB_PATH = DATA_DIR / "data.db"

# 0.0 = run as fast as hardware allows
SLEEP_BETWEEN_IMAGES = 1.0

# These are the models treated as DETECTORS for "interesting" logic
DETECTOR_MODEL_NAMES = {
    "yolo11x",
    "fasterrcnn_resnet50_fpn",
    "retinanet_resnet50_fpn"
}

app = Flask(__name__)

# ---------------- Device & models ----------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", device)

# --- Object detectors ---

# YOLO11x (Ultralytics) – downloads yolo11x.pt on first run into /root/.cache/ultralytics
yolo_model = YOLO("yolo11x.pt")

# Faster R-CNN ResNet50 FPN (torchvision)
fr_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
fr_model = fasterrcnn_resnet50_fpn(weights=fr_weights).to(device).eval()
FR_CATEGORIES: List[str] = fr_weights.meta["categories"]

# --- Image classifiers: ConvNeXt-Base + MaxViT-T ---

cn_weights = ConvNeXt_Base_Weights.IMAGENET1K_V1
cn_model = convnext_base(weights=cn_weights).to(device).eval()
cn_transform = cn_weights.transforms()
cn_categories: List[str] = cn_weights.meta["categories"]

mv_weights = MaxVit_T_Weights.IMAGENET1K_V1
mv_model = maxvit_t(weights=mv_weights).to(device).eval()
mv_transform = mv_weights.transforms()
mv_categories: List[str] = mv_weights.meta["categories"]

# --- Low-res classifier: Tiny-ImageNet style (ResNet18, ImageNet-pretrained) ---

ti_weights = ResNet18_Weights.IMAGENET1K_V1
ti_model = resnet18(weights=ti_weights).to(device).eval()
ti_transform = ti_weights.transforms()  # will upscale 64×64 → 224×224 etc.
ti_categories: List[str] = ti_weights.meta["categories"]

CLASSIFIERS_HIGH = {
    "convnext_base": {
        "model": cn_model,
        "transform": cn_transform,
        "labels": cn_categories,
    },
    "maxvit_t": {
        "model": mv_model,
        "transform": mv_transform,
        "labels": mv_categories,
    },
}

# Low-res classifiers: only this one will appear
CLASSIFIERS_LOW: Dict[str, Dict[str, Any]] = {
    # Using ResNet18 in the same configuration people use for Tiny-ImageNet
    "tiny_imagenet": {
        "model": ti_model,
        "transform": ti_transform,
        "labels": ti_categories,
    }
}

to_tensor = transforms.ToTensor()

# ---------------- State for latest images ----------------

latest_image_info_high: Optional[Dict[str, Any]] = None
latest_image_info_low: Optional[Dict[str, Any]] = None

last_non_interesting_path_high: Optional[Path] = None
last_non_interesting_path_low: Optional[Path] = None

latest_lock_high = threading.Lock()
latest_lock_low = threading.Lock()

# ---------------- Database helpers ----------------


def init_db() -> None:
    """Create SQLite tables for interesting images (high + low) if they don't exist."""
    
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    # High-res table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS images_high (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            created_at TEXT NOT NULL,
            results_json TEXT NOT NULL
        )
        """
    )
    
    # Low-res table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS images_low (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            created_at TEXT NOT NULL,
            results_json TEXT NOT NULL
        )
        """
    )
    
    conn.commit()
    conn.close()
    logger.info("Database initialized at %s", DB_PATH)


def _save_image_record(table: str, filename: str, results: Dict[str, Any]) -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        f"INSERT INTO {table} (filename, created_at, results_json) VALUES (?, ?, ?)",
        (filename, datetime.utcnow().isoformat(), json.dumps(results)),
    )
    conn.commit()
    conn.close()
    logger.info("Recorded interesting image in table %s: %s", table, filename)


def save_image_record_high(filename: str, results: Dict[str, Any]) -> None:
    _save_image_record("images_high", filename, results)


def save_image_record_low(filename: str, results: Dict[str, Any]) -> None:
    _save_image_record("images_low", filename, results)


def _get_latest_and_gallery_for_table(
    table: str, limit: int = 30
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Return (latest_interesting_image, gallery_list_of_recent_interesting_images).
    All entries are "interesting" by construction.
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        f"SELECT id, filename, created_at, results_json FROM {table} "
        "ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cur.fetchall()
    conn.close()

    gallery: List[Dict[str, Any]] = []
    for row in rows:
        gallery.append(
            {
                "id": row[0],
                "filename": row[1],
                "created_at": row[2],
                "results": json.loads(row[3]),
            }
        )

    latest: Optional[Dict[str, Any]] = gallery[0] if gallery else None
    return latest, gallery
    

def get_latest_and_gallery_high(limit: int = 30):
    return _get_latest_and_gallery_for_table("images_high", limit)


def get_latest_and_gallery_low(limit: int = 30):
    return _get_latest_and_gallery_for_table("images_low", limit)


# ---------------- Image generation & analysis ----------------


def generate_true_random_image(size: int, out_dir: Path, prefix: str) -> Path:
    """
    Generate an RGB image of size (size x size) using bytes from /dev/urandom.
    (an OS-level cryptographically secure random source).
    """
    num_bytes = size * size * 3
    with open("/dev/urandom", "rb") as f:
        data = f.read(num_bytes)

    arr = np.frombuffer(data, dtype=np.uint8)
    arr = arr.reshape((size, size, 3))

    img = Image.fromarray(arr, mode="RGB")
    filename = f"{prefix}_{int(time.time() * 1000)}.png"
    filepath = out_dir / filename
    img.save(filepath, format="PNG", compress_level=0)
    return filepath


def extract_yolo_detections(yolo_result) -> List[Dict[str, Any]]:
    """
    Convert Ultralytics YOLO detection output to our JSON-friendly format
    with normalized [0,1] box coordinates.
    """
    if yolo_result.boxes is None or len(yolo_result.boxes) == 0:
        return []

    boxes = yolo_result.boxes

    conf = boxes.conf.detach().cpu().numpy()  # [N]
    cls = boxes.cls.detach().cpu().numpy().astype(int)  # [N]
    xyxyn = boxes.xyxyn.detach().cpu().numpy()  # [N, 4]

    sorted_indices = np.argsort(-conf)

    detections: List[Dict[str, Any]] = []
    for idx in sorted_indices[:MAX_DETECTIONS_PER_MODEL]:
        score = float(conf[idx])
        if score < DETECTION_SCORE_MIN:
            continue

        label_idx = int(cls[idx])
        label_name = str(yolo_result.names.get(label_idx, f"class_{label_idx}"))

        x_min, y_min, x_max, y_max = xyxyn[idx].tolist()
        detections.append(
            {
                "label": label_name,
                "score": score,
                "box": {
                    "x_min": float(x_min),
                    "y_min": float(y_min),
                    "x_max": float(x_max),
                    "y_max": float(y_max),
                },
            }
        )

    return detections


def extract_frcnn_detections(
    out: Dict[str, torch.Tensor], width: int, height: int
) -> List[Dict[str, Any]]:
    """
    Convert Faster R-CNN output to our JSON-friendly format with normalized boxes.
    """
    scores = out["scores"].detach().cpu()
    boxes = out["boxes"].detach().cpu()
    labels = out["labels"].detach().cpu()

    sorted_indices = scores.argsort(descending=True)

    detections: List[Dict[str, Any]] = []
    for idx in sorted_indices[:MAX_DETECTIONS_PER_MODEL]:
        score = float(scores[idx])
        if score < DETECTION_SCORE_MIN:
            continue

        label_idx = int(labels[idx])
        label_name = (
            FR_CATEGORIES[label_idx]
            if 0 <= label_idx < len(FR_CATEGORIES)
            else f"class_{label_idx}"
        )

        x_min, y_min, x_max, y_max = boxes[idx].tolist()
        detections.append(
            {
                "label": label_name,
                "score": score,
                "box": {
                    "x_min": x_min / width,
                    "y_min": y_min / height,
                    "x_max": x_max / width,
                    "y_max": y_max / height,
                },
            }
        )

    return detections


def classify_with_models(
    img: Image.Image, classifiers: Dict[str, Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {}

    for name, cfg in classifiers.items():
        model = cfg["model"]
        transform = cfg["transform"]
        labels = cfg["labels"]

        input_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0]

        topk = torch.topk(probs, k=MAX_CLASS_PREDICTIONS)
        indices = topk.indices.detach().cpu().numpy().tolist()
        scores = topk.values.detach().cpu().numpy().tolist()

        preds: List[Dict[str, Any]] = []
        for idx, score in zip(indices, scores):
            label = labels[idx] if 0 <= idx < len(labels) else f"class_{idx}"
            preds.append({"label": label, "score": float(score)})

        results[name] = preds

    return results


def analyze_image_high(path: Path) -> Dict[str, Any]:
    """
    Run detection and classification on the image, returning:
    {
      "yolo11x": [...detections with boxes...],
      "fasterrcnn_resnet50_fpn": [...detections with boxes...],
      "convnext_base": [...top-3 classes...],
      "maxvit_t": [...top-3 classes...]
    }
    """
    img = Image.open(path).convert("RGB")
    width, height = img.size

    with torch.no_grad():
        yolo_result = yolo_model(img, verbose=False)[0]
        fr_out = fr_model([to_tensor(img).to(device)])[0]

    detector_results = {
        "yolo11x": extract_yolo_detections(yolo_result),
        "fasterrcnn_resnet50_fpn": extract_frcnn_detections(fr_out, width, height),
    }

    classifier_results = classify_with_models(img, CLASSIFIERS_HIGH)

    combined: Dict[str, Any] = {}
    combined.update(detector_results)
    combined.update(classifier_results)
    return combined
    
def analyze_image_low(path: Path) -> Dict[str, Any]:
    """
    Run detection and classification on the image, returning:
    {
      "yolo11x": [...detections with boxes...],
      "fasterrcnn_resnet50_fpn": [...detections with boxes...],
      "convnext_base": [...top-3 classes...],
      "maxvit_t": [...top-3 classes...]
    }
    """
    img = Image.open(path).convert("RGB")
    width, height = img.size

    with torch.no_grad():
        yolo_result = yolo_model(img, verbose=False)[0]

    detector_results = {
        "yolo11x": extract_yolo_detections(yolo_result),
    }
    
    classifier_results = classify_with_models(img, CLASSIFIERS_LOW)

    combined: Dict[str, Any] = {}
    combined.update(detector_results)
    combined.update(classifier_results)
    return combined


def is_interesting(results: Dict[str, Any]) -> bool:
    """
    Return True if any *detector* is highly confident about any detection.

    We only use detector models (yolo11x, fasterrcnn_resnet50_fpn) to decide
    whether an image is 'interesting' to save. Classifiers always produce
    high-confidence top-1 predictions, even on noise.
    """
    for model_name, det_list in results.items():
        if model_name not in DETECTOR_MODEL_NAMES:
            for cls_pred in det_list:
                score = float(cls_pred.get("score", 0.0))
                if score >= CLASSIFICATION_INTERESTING_THRESHOLD:
                    return True
        else:
            for det in det_list:
                score = float(det.get("score", 0.0))
                if score >= DETECTOR_INTERESTING_THRESHOLD:
                    return True
    return False


# ---------------- Background workers ----------------


def worker_loop_high() -> None:
    """
    High-resolution worker: generates 640×640 images into images/high/,
    runs all models, and stores interesting ones in the 'images' table.
    """
    global latest_image_info_high, last_non_interesting_path_high

    logger.info("High-res background worker started.")
    while True:
        try:
            path = generate_true_random_image(HIGH_IMAGE_SIZE, IMAGES_DIR_HIGH, "high")
            created_at = datetime.utcnow().isoformat()
            results = analyze_image_high(path)
            interesting = is_interesting(results)

            log_payload = {
                "stream": "high",
                "filename": path.name,
                "created_at": created_at,
                "interesting": interesting,
                "results": results,
            }
            logger.info("IMAGE_RESULT_HIGH %s", json.dumps(log_payload))

            info = {
                "filename": path.name,
                "created_at": created_at,
                "results": results,
                "interesting": interesting,
            }

            with latest_lock_high:
                latest_image_info_high = info

            if interesting:
                save_image_record_high(path.name, results)
                logger.info("Saved high-res interesting image: %s", path.name)
            else:
                if last_non_interesting_path_high and last_non_interesting_path_high.exists():
                    try:
                        last_non_interesting_path_high.unlink()
                    except OSError as e:
                        logger.warning(
                            "Failed to delete previous high-res non-interesting image %s: %s",
                            last_non_interesting_path_high,
                            e,
                        )
                last_non_interesting_path_high = path

            if SLEEP_BETWEEN_IMAGES > 0:
                time.sleep(SLEEP_BETWEEN_IMAGES)
        except Exception as e:
            logger.exception("High-res worker error: %s", e)
            time.sleep(1.0)


def worker_loop_low() -> None:
    """
    Low-resolution worker: generates 64×64 images into images/low/,
    runs the same models, and stores interesting ones in 'images_low'.
    """
    global latest_image_info_low, last_non_interesting_path_low

    logger.info("Low-res background worker started.")
    while True:
        try:
            path = generate_true_random_image(LOW_IMAGE_SIZE, IMAGES_DIR_LOW, "low")
            created_at = datetime.utcnow().isoformat()
            results = analyze_image_low(path)
            interesting = is_interesting(results)

            log_payload = {
                "stream": "low",
                "filename": path.name,
                "created_at": created_at,
                "interesting": interesting,
                "results": results,
            }
            logger.info("IMAGE_RESULT_LOW %s", json.dumps(log_payload))

            info = {
                "filename": path.name,
                "created_at": created_at,
                "results": results,
                "interesting": interesting,
            }

            with latest_lock_low:
                latest_image_info_low = info

            if interesting:
                save_image_record_low(path.name, results)
                logger.info("Saved low-res interesting image: %s", path.name)
            else:
                if last_non_interesting_path_low and last_non_interesting_path_low.exists():
                    try:
                        last_non_interesting_path_low.unlink()
                    except OSError as e:
                        logger.warning(
                            "Failed to delete previous low-res non-interesting image %s: %s",
                            last_non_interesting_path_low,
                            e,
                        )
                last_non_interesting_path_low = path

            if SLEEP_BETWEEN_IMAGES > 0:
                time.sleep(SLEEP_BETWEEN_IMAGES)
        except Exception as e:
            logger.exception("Low-res worker error: %s", e)
            time.sleep(1.0)


# ---------------- HTTP routes ----------------


@app.route("/")
def index():
    """Serve the high-res main page."""
    return render_template("index.html")


@app.route("/lowres")
def lowres():
    """Serve the low-res page."""
    return render_template("lowres.html")


@app.route("/api/state/high")
def api_state():
    """
    High-res JSON API consumed by main.js.
    """
    latest_interesting, gallery = get_latest_and_gallery_high()
    with latest_lock_high:
        latest_generated = latest_image_info_high

    return jsonify(
        {
            "latest_interesting": latest_interesting,
            "gallery": gallery,
            "latest_generated": latest_generated,
        }
    )


@app.route("/api/state/low")
def api_state_low():
    """
    Low-res JSON API consumed by low.js.
    """
    latest_interesting, gallery = get_latest_and_gallery_low()
    with latest_lock_low:
        latest_generated = latest_image_info_low

    return jsonify(
        {
            "latest_interesting": latest_interesting,
            "gallery": gallery,
            "latest_generated": latest_generated,
        }
    )


@app.route("/images/<path:filename>")
def serve_image_high(filename: str):
    """Serve high-res images from images/high/."""
    return send_from_directory(IMAGES_DIR_HIGH, filename)


@app.route("/images_low/<path:filename>")
def serve_image_low(filename: str):
    """Serve low-res images from images/low/."""
    return send_from_directory(IMAGES_DIR_LOW, filename)


def start_worker_threads() -> None:
    """Start both background workers in daemon threads."""
    threading.Thread(target=worker_loop_high, daemon=True).start()
    threading.Thread(target=worker_loop_low, daemon=True).start()


# ---------------- Entrypoint ----------------

if __name__ == "__main__":
    init_db()
    start_worker_threads()
    app.run(host="0.0.0.0", port=8000, debug=False)