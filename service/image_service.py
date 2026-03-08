"""
Image service: single responsibility of image processing and roundness analysis.
Uses OpenCV and YOLOv8; no HTTP or request handling.
"""

import base64
import logging
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Minimum ratio of largest contour area to total mask area; below this we treat as invalid
MIN_CONTOUR_AREA_RATIO = 0.10
# Distance-transform core: keep pixels with dist >= CORE_THRESHOLD * max_dist (0.4 = torso only).
# Lower = larger core; higher = smaller core (more tail/legs excluded).
CORE_THRESHOLD = 0.4

# Directory for saving debug images (binary mask) before ellipse fitting
DEBUG_OUTPUT_DIR = Path("debug_output")

# COCO class index for 'bird' (used to filter YOLO segmentations)
BIRD_CLASS_ID = 14

# YOLOv8 instance segmentation model (downloads automatically if missing)
_yolo_model: YOLO | None = None


def _get_model() -> YOLO:
    """Lazy-load YOLOv8 nano segmentation model."""
    global _yolo_model
    if _yolo_model is None:
        _yolo_model = YOLO("yolov8n-seg.pt")
    return _yolo_model


def _save_debug_images(filename: str, mask: np.ndarray) -> None:
    """
    Save the binary bird mask to debug_output/ for troubleshooting ellipse fitting.
    """
    DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    stem = re.sub(r"[^\w\-.]", "_", stem) or "image"
    prefix = f"{stem}_{time.time_ns()}"
    cv2.imwrite(str(DEBUG_OUTPUT_DIR / f"{prefix}_01_mask.png"), mask)


def process_image(image_bytes: bytes, filename: str) -> dict[str, Any]:
    """
    Process a single image: decode, run instance segmentation, get bird mask,
    fit ellipse to mask contour, compute roundness, draw ellipse, return result.
    """
    # ----- Step 1: Binary data -> OpenCV image array -----
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return _build_result(filename, None, None, "Failed to decode image")

    img_h, img_w = img.shape[:2]
    img_with_ellipse = img.copy()
    roundness_value: float | None = None

    # ----- Step 2: YOLOv8 instance segmentation, keep only 'bird' masks -----
    model = _get_model()
    results = model(img, verbose=False)[0]

    if results.boxes is None or results.masks is None:
        return _build_result(filename, img_with_ellipse, None, None)

    boxes = results.boxes
    masks = results.masks
    # Find first detection with class 'bird'
    bird_mask_np: np.ndarray | None = None
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        if cls_id != BIRD_CLASS_ID:
            continue
        # masks.data: (N, H, W) tensor; take i-th mask and convert to numpy
        raw = masks.data[i].cpu().numpy()
        if raw.shape[0] != img_h or raw.shape[1] != img_w:
            raw = cv2.resize(raw, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
        # Binary: white (255) = bird, black (0) = background
        mask = ((raw > 0.5).astype(np.uint8)) * 255
        bird_mask_np = mask
        break

    if bird_mask_np is None:
        return _build_result(filename, img_with_ellipse, None, None)

    # Total mask area (ROI = bird region) for later area-ratio check
    mask_area = int(cv2.countNonZero(bird_mask_np))

    # ----- Distance transform: extract body core (thick region), exclude tail/legs -----
    dist_transform = cv2.distanceTransform(bird_mask_np, cv2.DIST_L2, 5)
    max_val = float(np.max(dist_transform))
    if max_val <= 0:
        logger.warning("[%s] Distance transform max is 0; no valid core.", filename)
        return _build_result(filename, img_with_ellipse, None, None)
    # Distance below which we cut away from the mask (core only). Save for later size compensation.
    shrink_dist = CORE_THRESHOLD * max_val
    _, core_mask = cv2.threshold(
        dist_transform, shrink_dist, 255, cv2.THRESH_BINARY
    )
    core_mask = core_mask.astype(np.uint8)

    # Save core mask for debugging
    _save_debug_images(filename, core_mask)

    # ----- Step 3: Largest contour on core mask -----
    contours, _ = cv2.findContours(
        core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        logger.warning("[%s] No contours found on core mask; skipping ellipse fit.", filename)
        return _build_result(filename, img_with_ellipse, None, None)

    # ----- Step 4: Keep only largest contour; validate area ratio -----
    largest = max(contours, key=cv2.contourArea)
    if largest.shape[0] < 5:
        logger.warning("[%s] Largest contour has fewer than 5 points; cannot fit ellipse.", filename)
        return _build_result(filename, img_with_ellipse, None, None)

    largest_area = cv2.contourArea(largest)
    if mask_area <= 0:
        logger.warning("[%s] Mask area is zero; invalid.", filename)
        return _build_result(filename, img_with_ellipse, None, None)
    area_ratio = largest_area / mask_area
    if area_ratio < MIN_CONTOUR_AREA_RATIO:
        logger.error(
            "[%s] Invalid contour: largest contour area (%.1f) is %.2f%% of mask area (%.1f), "
            "below threshold %.0f%%. Skipping ellipse fit.",
            filename, largest_area, area_ratio * 100, float(mask_area), MIN_CONTOUR_AREA_RATIO * 100,
        )
        return _build_result(filename, img_with_ellipse, None, None)

    # Fit ellipse to the largest contour (body core from distance transform).
    ellipse_result = cv2.fitEllipse(largest)
    center, (width, height), angle = ellipse_result

    # ----- Geometric size compensation: restore ellipse to full-body scale -----
    # The core mask discarded pixels within shrink_dist of the original boundary, so the fitted
    # ellipse is smaller than the true bird. We stripped shrink_dist from each side (top/bottom
    # and left/right), so each axis was shortened by 2 * shrink_dist in total. Add it back:
    # new_axis = axis + 2 * shrink_dist.
    new_width = width + 2.0 * shrink_dist
    new_height = height + 2.0 * shrink_dist
    restored_ellipse = (center, (new_width, new_height), angle)

    short_axis = min(new_width, new_height)
    long_axis = max(new_width, new_height)
    roundness_value = float(short_axis / long_axis) if long_axis > 0 else None

    # ----- Step 5: Draw restored ellipse on original image (green) -----
    cv2.ellipse(img_with_ellipse, restored_ellipse, (0, 255, 0), 2)

    return _build_result(filename, img_with_ellipse, roundness_value, None)


def _build_result(
    filename: str,
    img: np.ndarray | None,
    roundness: float | None,
    error: str | None,
) -> dict[str, Any]:
    """Encode image to base64 and build the response object for one image."""
    image_base64 = None
    if img is not None:
        _, buf = cv2.imencode(".png", img)
        image_base64 = base64.b64encode(buf.tobytes()).decode("utf-8")

    out: dict[str, Any] = {
        "filename": filename,
        "image_base64": image_base64,
        "roundness": roundness,
    }
    if error:
        out["error"] = error
    return out
