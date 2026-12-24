"""Decode photos, segment birds, and report reliable body-core measurements."""

import base64
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from service.config import parse_core_fraction
from service.roundness import (
    DEFAULT_CORE_FRACTION,
    RAW_SOLIDITY_WARNING_THRESHOLD,
    CoreMeasurement,
    MeasurementRejected,
    measure_mask,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "yolo26s-seg.pt"
DEBUG_OUTPUT_DIR = Path("debug_output")
MIN_CONFIDENCE = 0.5
AMBIGUOUS_MARGIN = 0.10
MAX_UNCERTAINTY = 0.05
PASSES = ((640, False), (960, False), (640, True))

_model: YOLO | None = None
_model_lock = Lock()


@dataclass(frozen=True)
class BirdMeasurement:
    core: CoreMeasurement
    uncertainty: float
    instance_score_margin: float | None
    ambiguous: bool
    low_raw_solidity: bool


def _get_model() -> YOLO:
    """Load weights once, with first use and predictions serialized per worker."""
    global _model
    with _model_lock:
        if _model is None:
            model_name = os.environ.get("BIRD_MODEL", DEFAULT_MODEL)
            _model = YOLO(model_name, task="segment")
        return _model


def _select_bird(result, shape: tuple[int, int], bird_ids: list[int]):
    """Return the winning mask and relative lead over the runner-up."""
    if result.boxes is None or result.masks is None:
        raise MeasurementRejected("no_bird", "未找到置信度足够的鸟类分割。")
    if result.masks.orig_shape != shape or result.masks.shape[-2:] != shape:
        raise MeasurementRejected("mask_dimensions", "分割掩膜尺寸与原图不一致。")
    scores = []
    best_score, best_mask = -1.0, None
    height, width = shape
    for index, box in enumerate(result.boxes):
        confidence = box.conf.item()
        if int(box.cls.item()) not in bird_ids or confidence < MIN_CONFIDENCE:
            continue
        raw = result.masks[index].data[0].cpu().numpy()
        if raw.shape != shape:
            raise MeasurementRejected("mask_dimensions", "分割掩膜尺寸与原图不一致。")
        mask = (raw > 0.5).astype(np.uint8)
        moments = cv2.moments(mask, binaryImage=True)
        area = moments["m00"]
        if area == 0:
            continue
        # Distances are normalized by the center-to-corner distance.
        dx = (moments["m10"] / area + 0.5) / width - 0.5
        dy = (moments["m01"] / area + 0.5) / height - 0.5
        centrality = 1 - np.hypot(dx, dy) / np.hypot(0.5, 0.5)
        score = confidence * np.sqrt(area / mask.size) + 0.10 * centrality
        scores.append(score)
        if score > best_score:
            best_score, best_mask = score, mask
    if best_mask is None:
        raise MeasurementRejected("no_bird", "未找到置信度足够的鸟类分割。")
    scores.sort(reverse=True)
    margin = float((best_score - scores[1]) / best_score) if len(scores) > 1 else None
    return best_mask, margin


def measure_bird(
    image: np.ndarray, model: YOLO, core_fraction: float = DEFAULT_CORE_FRACTION
) -> BirdMeasurement:
    bird_ids = [index for index, name in model.names.items() if name.lower() == "bird"]
    if not bird_ids:
        raise ValueError("BIRD_MODEL must have a 'bird' segmentation class.")

    reference_mask = None
    measurements = []
    margins = []
    failures = []
    for size, flipped in PASSES:
        source = cv2.flip(image, 1) if flipped else image
        view = f"{size}px" + (" 水平翻转" if flipped else "")
        try:
            with _model_lock:
                result = model.predict(
                    source, imgsz=size, classes=bird_ids, retina_masks=True, verbose=False
                )[0]
            mask, margin = _select_bird(result, image.shape[:2], bird_ids)
            if margin is not None:
                logger.info("Bird instance score margin (%s): %.4f", view, margin)
                margins.append(margin)
            if flipped:
                mask = cv2.flip(mask, 1)
            measurement = measure_mask(mask, core_fraction)
            if reference_mask is None:
                reference_mask = mask
            else:
                intersection = cv2.countNonZero(cv2.bitwise_and(reference_mask, mask))
                union = cv2.countNonZero(cv2.bitwise_or(reference_mask, mask))
                if intersection / union < 0.50:
                    raise MeasurementRejected("instance_mismatch", "多次推理选中的鸟区域重合度过低。")
            measurements.append(measurement)
        except MeasurementRejected as exc:
            failure = MeasurementRejected(exc.reason, f"{view}：{exc}")
            if exc.reason == "mask_dimensions":
                raise failure from exc
            failures.append(failure)

    margin = min(margins, default=None)
    ambiguous = margin is not None and margin < AMBIGUOUS_MARGIN
    if failures:
        failures[0].ambiguous = ambiguous
        raise failures[0]
    measurements.sort(key=lambda measurement: measurement.roundness)
    lo, median, hi = measurements
    uncertainty = hi.roundness - lo.roundness
    if uncertainty > MAX_UNCERTAINTY:
        failure = MeasurementRejected("unstable", "多次推理得到的轴比波动过大。")
        failure.ambiguous = ambiguous
        raise failure
    low_raw_solidity = any(m.raw_solidity < RAW_SOLIDITY_WARNING_THRESHOLD for m in measurements)
    return BirdMeasurement(median, uncertainty, margin, ambiguous, low_raw_solidity)


def _save_debug_image(filename: str, core: np.ndarray) -> None:
    DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w\-.]", "_", Path(filename).stem) or "image"
    cv2.imwrite(str(DEBUG_OUTPUT_DIR / f"{stem}_{time.time_ns()}_01_mask.png"), core * 255)


def process_image(image_bytes: bytes, filename: str) -> dict[str, Any]:
    """Process one upload while retaining the API's image and roundness fields."""
    data = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    result = {
        "filename": filename,
        "image_base64": None,
        "roundness": None,
        "ams_roundness": None,
        "method_difference": None,
        "uncertainty": None,
        "instance_score_margin": None,
        "ambiguous": None,
        "warnings": [],
        "rejection_reason": None,
    }
    if img is None:
        return {**result, "error": "无法可靠测量：无法解码图片。", "rejection_reason": "decode"}

    try:
        fraction = parse_core_fraction(os.environ.get("BIRD_CORE_FRACTION"))
    except ValueError as exc:
        return {**result, "error": f"服务配置错误：{exc}", "rejection_reason": "config"}
    try:
        measurement = measure_bird(img, _get_model(), fraction)
    except MeasurementRejected as exc:
        result.update(error=f"无法可靠测量：{exc}", rejection_reason=exc.reason, ambiguous=exc.ambiguous)
    else:
        core = measurement.core
        _save_debug_image(filename, core.core)
        cv2.ellipse(img, core.ellipse, (0, 255, 0), 2)
        if measurement.low_raw_solidity:
            result["warnings"].append("low_raw_solidity")
        result.update(
            roundness=core.roundness,
            ams_roundness=core.ams_roundness,
            method_difference=abs(core.roundness - core.ams_roundness),
            uncertainty=measurement.uncertainty,
            instance_score_margin=measurement.instance_score_margin,
            ambiguous=measurement.ambiguous,
        )

    ok, buf = cv2.imencode(".png", img)
    if ok:
        result["image_base64"] = base64.b64encode(buf.tobytes()).decode("ascii")
    return result
