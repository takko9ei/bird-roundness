"""Measure a two-dimensional body core from a binary segmentation mask."""

from dataclasses import dataclass
from math import atan2, degrees, sqrt

import cv2
import numpy as np

DEFAULT_CORE_FRACTION = 0.5
MAX_METHOD_DISAGREEMENT = 0.05
MIN_CORE_SOLIDITY = 0.75
RAW_SOLIDITY_WARNING_THRESHOLD = 0.60


class MeasurementRejected(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.ambiguous: bool | None = None


@dataclass(frozen=True)
class CoreMeasurement:
    roundness: float
    ams_roundness: float
    ellipse: tuple
    core: np.ndarray
    raw_solidity: float
    core_solidity: float


def _solidity(mask: np.ndarray, contours: list, area: int) -> float:
    hull_mask = np.zeros_like(mask)
    cv2.fillConvexPoly(hull_mask, cv2.convexHull(np.vstack(contours)), 1)
    return area / cv2.countNonZero(hull_mask)


def measure_mask(
    mask: np.ndarray, core_fraction: float = DEFAULT_CORE_FRACTION
) -> CoreMeasurement:
    """Measure a uint8 mask with foreground pixels set to 1 or 255."""
    if not 0 < core_fraction <= 1:
        raise ValueError("BIRD_CORE_FRACTION must be greater than 0 and at most 1.")

    if any(np.any(edge) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1])):
        raise MeasurementRejected("border_touch", "鸟的分割轮廓贴到图像边缘，身体可能被裁切。")
    mask_area = cv2.countNonZero(mask)
    if not 0.005 <= mask_area / mask.size <= 0.90:
        raise MeasurementRejected("mask_area", "鸟的分割区域过小或占据图像比例过大。")

    # Keep one background pixel around the bounding box for the distance transforms.
    x, y, width, height = cv2.boundingRect(mask)
    x0, y0 = x - 1, y - 1
    roi = mask[y0:y + height + 1, x0:x + width + 1].copy()

    distance = cv2.distanceTransform(roi, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dmax = np.percentile(distance[roi != 0], 99.5)
    radius = int(round(core_fraction * dmax))
    # Squared pixel distances are integers. The midpoint after r² keeps the
    # same closed disk while absorbing distance-transform roundoff at its edge.
    disk_limit = sqrt(radius * radius + 0.5)
    eroded_background = (distance <= disk_limit).astype(np.uint8)
    if eroded_background.all():
        raise MeasurementRejected("core_area", "提取到的身体核心面积过小。")
    distance_to_core = cv2.distanceTransform(
        eroded_background, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    core = ((distance_to_core <= disk_limit) & (roi != 0)).astype(np.uint8)
    core_area = cv2.countNonZero(core)
    if core_area < 0.25 * mask_area:
        raise MeasurementRejected("core_area", "提取到的身体核心面积过小。")
    if cv2.connectedComponents(core, connectivity=8)[0] != 2:
        raise MeasurementRejected("split_core", "身体核心分裂成多块。")

    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    core_solidity = _solidity(core, contours, core_area)
    # The opened torso should be nearly convex. Allow up to a quarter of its
    # convex hull to be empty for natural contour dents and mask imperfections.
    if core_solidity < MIN_CORE_SOLIDITY:
        raise MeasurementRejected("low_core_solidity", "提取到的身体核心轮廓凹陷过深或存在过大空洞。")

    moments = cv2.moments(core, binaryImage=True)
    area = moments["m00"]
    covariance = np.array([
        [moments["mu20"], moments["mu11"]],
        [moments["mu11"], moments["mu02"]],
    ]) / area
    (minor, major), directions = np.linalg.eigh(covariance)
    contour = contours[0]
    if minor <= 0 or len(contour) < 5:
        raise MeasurementRejected("invalid_core", "身体核心形状不足以计算等效椭圆。")

    roundness = sqrt(minor / major)
    _, (axis_a, axis_b), _ = cv2.fitEllipseAMS(contour)
    if not np.isfinite([axis_a, axis_b]).all() or min(axis_a, axis_b) <= 0:
        raise MeasurementRejected("invalid_core", "身体核心形状不足以拟合对照椭圆。")
    ams_roundness = min(axis_a, axis_b) / max(axis_a, axis_b)
    if abs(roundness - ams_roundness) > MAX_METHOD_DISAGREEMENT:
        raise MeasurementRejected("method_disagreement", "矩法与 AMS 拟合的轴比差异过大。")

    direction_x, direction_y = directions[:, 1]
    ellipse = (
        (moments["m10"] / area + x0, moments["m01"] / area + y0),
        (4 * sqrt(major), 4 * sqrt(minor)),
        degrees(atan2(direction_y, direction_x)),
    )
    raw_contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_solidity = _solidity(roi, raw_contours, mask_area)
    return CoreMeasurement(roundness, ams_roundness, ellipse, core, raw_solidity, core_solidity)
