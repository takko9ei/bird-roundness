#!/usr/bin/env python3
"""Reproduce the mask-geometry, photo repeatability and CPU benchmarks."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import fmean, median, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable
from urllib.request import Request, urlopen

import cv2
import numpy as np
import torch
from ultralytics import YOLO, __version__ as ultralytics_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from service.image_service import DEFAULT_MODEL, measure_bird
from service.roundness import DEFAULT_CORE_FRACTION, MIN_CORE_SOLIDITY, MeasurementRejected, measure_mask

LEGACY_MODEL = ROOT / "yolov8n-seg.pt"
VARIANTS = ("原图", "×0.5", "×2", "JPEG 90", "JPEG 70", "JPEG 50", "−5°", "+5°", "水平翻转", "90°")


@dataclass(frozen=True)
class Photo:
    key: str
    title: str
    credit: str
    commons_file: str
    upload_path: str
    digest: str


PHOTOS = (
    Photo(
        "annas-hummingbird", "Anna’s hummingbird（回归原图）",
        "Robert McMorran / USFWS，公有领域",
        "Anna%27s_hummingbird.jpg", "c/c4/Anna%27s_hummingbird.jpg",
        "ece2f5ad2871192a8b99c253d513fd425dc909fc785411be05fb38963525d899",
    ),
    Photo(
        "annas-washington", "Anna’s hummingbird in southwest Washington",
        "Jake Bonello / USFWS Pacific，公有领域",
        "Anna%27s_hummingbird_in_southwest_Washington_%2852991707849%29.jpg",
        "5/51/Anna%27s_hummingbird_in_southwest_Washington_%2852991707849%29.jpg",
        "fb446b30852bb01b065f6ebde0326d29560df524b788831b622efcb26d5337bc",
    ),
    Photo(
        "annas-female", "USFWS annas female", "Peter Pearsall / USFWS Pacific，CC BY 2.0",
        "USFWS_annas_female_%2823226563903%29.jpg",
        "f/f6/USFWS_annas_female_%2823226563903%29.jpg",
        "0065608335876f2213c9512c1c4b33544f722bb52164d67b36604f9d49b0a52e",
    ),
    Photo(
        "american-robin", "American robin perched on a tree branch", "Courtney Celley / USFWS，公有领域",
        "American_robin_perched_on_a_tree_branch_%2847001399374%29.jpg",
        "3/3b/American_robin_perched_on_a_tree_branch_%2847001399374%29.jpg",
        "5c766b3359596d88aa2326fb0b8b99396431931683bda2723b0f87355e2bc6b7",
    ),
    Photo(
        "black-capped-chickadee", "Black-capped chickadee", "Courtney Celley / USFWS，公有领域",
        "Black-capped_chickadee_%2853556125286%29.jpg",
        "b/b7/Black-capped_chickadee_%2853556125286%29.jpg",
        "b2bcd8c379ed7ec3f88952d3aedee056b8d2e16bba4aba03b83536504ae811b9",
    ),
)


@dataclass(frozen=True)
class Outcome:
    ratio: float | None
    reason: str = ""
    ams: float | None = None
    spread: float | None = None
    raw_solidity: float | None = None
    core_solidity: float | None = None

    def cell(self) -> str:
        return f"{self.ratio:.4f}" if self.ratio is not None else f"拒绝（{self.reason}）"


def load_photo(cache: Path, photo: Photo) -> np.ndarray:
    path = cache / f"{photo.key}.jpg"
    data = path.read_bytes() if path.exists() else b""
    if not data:
        request = Request(
            f"https://upload.wikimedia.org/wikipedia/commons/{photo.upload_path}",
            headers={"User-Agent": "bird-roundness-eval/1.0 (https://github.com/takko9ei/bird-roundness)"},
        )
        with urlopen(request, timeout=45) as response:
            data = response.read()
    if sha256(data).hexdigest() != photo.digest:
        raise ValueError(f"Photo checksum mismatch: {path}")
    if not path.exists():
        path.write_bytes(data)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode {path}")
    return image


def variants(image: np.ndarray, mask: np.ndarray | None = None):
    """Apply the same geometry to a photo and, when available, its oracle mask."""
    yield image, mask
    h, w = image.shape[:2]
    for scale in (0.5, 2):
        shape = (round(w * scale), round(h * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        yield (
            cv2.resize(image, shape, interpolation=interpolation),
            cv2.resize(mask, shape, interpolation=cv2.INTER_NEAREST_EXACT) if mask is not None else None,
        )
    for quality in (90, 70, 50):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError(f"JPEG encoding failed at quality {quality}")
        yield cv2.imdecode(encoded, cv2.IMREAD_COLOR), mask
    for angle in (-5, 5):
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
        yield (
            cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101),
            cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST) if mask is not None else None,
        )
    yield cv2.flip(image, 1), cv2.flip(mask, 1) if mask is not None else None
    yield (
        cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE) if mask is not None else None,
    )


def synthetic(background: np.ndarray, ratio: float, major: int, angle: int, appendages: bool):
    """Rasterize one ellipse and optional tail, legs, and head on a photo crop."""
    size = (max(240, 2 * major), max(210, round(16 * major / 9)))
    center = np.array(size) // 2
    a, b = major / 2, major * ratio / 2
    theta = np.deg2rad(angle)
    axes = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    def point(x: float, y: float) -> tuple[int, int]:
        return tuple(np.rint(center + axes @ [x, y]).astype(int))

    mask = np.zeros(size[::-1], np.uint8)
    cv2.ellipse(mask, tuple(center), (round(a), round(b)), angle, 0, 360, 1, cv2.FILLED)
    if appendages:
        tail = np.array([point(-0.88 * a, -0.18 * b), point(-1.47 * a, -0.10 * b),
                         point(-1.43 * a, 0.02 * b), point(-0.88 * a, 0.12 * b)])
        cv2.fillConvexPoly(mask, tail, 1)
        for x in (-0.21, 0.17):
            cv2.line(mask, point(x * a, 0.85 * b), point((x - 0.05) * a, 1.55 * b), 1,
                     max(1, round(0.08 * b)))
        cv2.line(mask, point(0.68 * a, -0.48 * b), point(0.95 * a, -1.12 * b), 1,
                 max(1, round(0.13 * b)))
        cv2.circle(mask, point(0.95 * a, -1.12 * b), max(1, round(0.23 * b)), 1, cv2.FILLED)

    crop = background[:background.shape[0] // 3, :background.shape[1] // 3]
    image = cv2.resize(crop, size)
    texture = cv2.GaussianBlur(image, (5, 5), 0)
    body = np.clip(0.35 * texture + [38, 62, 105], 0, 255).astype(np.uint8)
    image[mask != 0] = body[mask != 0]
    return image, mask


def legacy_geometry(mask: np.ndarray) -> Outcome:
    """The main branch's distance threshold, contour fit and axis compensation."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    shrink = 0.4 * float(dist.max())
    contours, _ = cv2.findContours((dist > shrink).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return Outcome(None, "empty_core")
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5 or cv2.contourArea(contour) < 0.10 * cv2.countNonZero(mask):
        return Outcome(None, "invalid_core")
    _, (a, b), _ = cv2.fitEllipse(contour)
    return Outcome((min(a, b) + 2 * shrink) / (max(a, b) + 2 * shrink))


def legacy_photo(image: np.ndarray, model: YOLO, retina: bool = False) -> Outcome:
    result = model.predict(image, imgsz=640, device="cpu", retina_masks=retina, verbose=False)[0]
    if result.boxes is not None and result.masks is not None:
        for index, cls in enumerate(result.boxes.cls.tolist()):
            if int(cls) == 14:
                raw = result.masks[index].data[0].cpu().numpy()
                if raw.shape != image.shape[:2]:
                    raw = cv2.resize(raw.astype(np.float32, copy=False), image.shape[1::-1],
                                     interpolation=cv2.INTER_LINEAR)
                return legacy_geometry((raw > 0.5).astype(np.uint8))
    return Outcome(None, "no_bird")


def capture(measure: Callable[[], Outcome]) -> Outcome:
    try:
        return measure()
    except MeasurementRejected as exc:
        return Outcome(None, exc.reason)


def new_geometry(mask: np.ndarray, fraction: float) -> Outcome:
    measurement = measure_mask(mask, fraction)
    return Outcome(measurement.roundness, ams=measurement.ams_roundness)


def new_photo(image: np.ndarray, model: YOLO, fraction: float) -> Outcome:
    result = measure_bird(image, model, fraction)
    core = result.core
    return Outcome(core.roundness, ams=core.ams_roundness, spread=result.uncertainty,
                   raw_solidity=core.raw_solidity, core_solidity=core.core_solidity)


def repeatability(outcomes: list[Outcome]):
    base = outcomes[0].ratio
    other = [o.ratio for o in outcomes[:8] if o.ratio is not None]
    sd = pstdev(other) if base is not None and len(other) > 1 else None
    symmetries = [abs(o.ratio - base) if base is not None and o.ratio is not None else None
                  for o in outcomes[8:]]
    return sd, len(other), *symmetries


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def scored(values: list[float], total: int, target: float) -> str:
    return f"{sum(v <= target for v in values)}/{total}"


def summary(lines: list[str], series: dict[str, list[list[Outcome]]]) -> None:
    lines += [
        "| 管线 | SD ≤0.02（八种输入均返回） | 有值的最大 SD | 翻转差 ≤0.005 | 90° 差 ≤0.005 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, cases in series.items():
        repeat = [repeatability(case) for case in cases]
        all_sd = [sd for sd, _, _, _ in repeat if sd is not None]
        complete = [sd for sd, count, _, _ in repeat if sd is not None and count == 8]
        flips = [flip for _, _, flip, _ in repeat if flip is not None]
        turns = [turn for _, _, _, turn in repeat if turn is not None]
        lines.append(f"| {label} | {scored(complete, len(cases), 0.02)} | "
                     f"{number(max(all_sd, default=None))} | {scored(flips, len(cases), 0.005)} | "
                     f"{scored(turns, len(cases), 0.005)} |")
    lines.append("")


def benchmark(model: YOLO, image: np.ndarray, retina: bool) -> tuple[float, float]:
    def predict():
        return model.predict(
            image, imgsz=640, device="cpu", retina_masks=retina, verbose=False,
            classes=[14] if retina else None,
        )[0]

    for _ in range(2):
        predict()
    elapsed, inference = [], []
    for _ in range(7):
        start = perf_counter()
        result = predict()
        elapsed.append((perf_counter() - start) * 1000)
        inference.append(result.speed["inference"])
    return median(inference), median(elapsed)


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def load_inputs(args: argparse.Namespace) -> list[np.ndarray]:
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    args.cache.mkdir(parents=True, exist_ok=True)
    images = [load_photo(args.cache, photo) for photo in PHOTOS]
    if images[0].shape[:2] != (1784, 2763):
        raise ValueError(f"Unexpected regression photo dimensions: {images[0].shape[:2]}")
    for index, image in enumerate(images[1:], start=1):
        h, w = image.shape[:2]
        scale = 1600 / max(h, w)
        images[index] = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return images


def measure_legacy(images: list[np.ndarray]) -> dict:
    legacy = YOLO(str(LEGACY_MODEL), task="segment").to("cpu")
    regression = images[0]
    rows = [[asdict(legacy_photo(altered, legacy)) for altered, _ in variants(image)]
            for image in images]
    return {
        "version": ultralytics_version,
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "threads": torch.get_num_threads(),
        "rows": rows,
        "retina": asdict(legacy_photo(regression, legacy, True)),
        "timings": benchmark(legacy, regression, False),
    }


def run(args: argparse.Namespace) -> None:
    images = load_inputs(args)
    regression = images[0]
    print("Measuring legacy predictions", flush=True)
    if args.legacy_python:
        with TemporaryDirectory(dir=args.cache) as scratch:
            output = Path(scratch) / "legacy.json"
            subprocess.run([
                args.legacy_python, __file__, "--legacy-only", "--cache", str(args.cache),
                "--output", str(output), "--threads", str(args.threads),
            ], check=True)
            legacy = json.loads(output.read_text(encoding="utf-8"))
    else:
        legacy = measure_legacy(images)
    old_rows = [[Outcome(**row) for row in photo] for photo in legacy["rows"]]
    baseline, native_baseline = old_rows[0][0], Outcome(**legacy["retina"])
    old_time = legacy["timings"]
    current = YOLO(args.model, task="segment").to("cpu")
    new_result = capture(lambda: new_photo(regression, current, args.core_fraction))
    new_time = benchmark(current, regression, True)

    lines = [
        "# bird-roundness 评估结果",
        "",
        f"环境为 Python {platform.python_version()}、Ultralytics {ultralytics_version}、"
        f"PyTorch {torch.__version__}、NumPy {np.__version__}、OpenCV {cv2.__version__}、"
        f"{cpu_name()}。OpenCV 线程数为 {cv2.getNumThreads()}，"
        f"PyTorch 预测器初始化后线程数为 {torch.get_num_threads()}，核心系数 f={args.core_fraction:g}。",
        f"旧管线环境为 Ultralytics {legacy['version']}、PyTorch {legacy['torch']}、"
        f"OpenCV {legacy['opencv']}、PyTorch {legacy['threads']} 线程。",
        "",
        "| 管线 | 权重 | SHA-256 |",
        "|---|---|---|",
        f"| 旧 | {LEGACY_MODEL.name} | `{sha256(LEGACY_MODEL.read_bytes()).hexdigest()}` |",
        f"| 新 | {Path(current.ckpt_path).name} | `{sha256(Path(current.ckpt_path).read_bytes()).hexdigest()}` |",
        "",
        "## 蜂鸟回归与单张 CPU 耗时",
        "",
        "| 原尺寸 2763×1784 | 旧管线 | 旧算法，只启用原图掩膜 | 新管线 |",
        "|---|---:|---:|---:|",
        f"| 短轴/长轴 | {baseline.cell()} | {native_baseline.cell()} | {new_result.cell()} |",
        f"| AMS 对照轴比 | — | — | {number(new_result.ams)} |",
        f"| 三次极差（不确定度） | — | — | {number(new_result.spread)} |",
        f"| 原始掩膜紧实度（中位读数对应掩膜） | — | — | {number(new_result.raw_solidity)} |",
        f"| 核心紧实度（中位读数对应掩膜） | — | — | {number(new_result.core_solidity)} |",
        "",
        f"核心紧实度门槛为 {MIN_CORE_SOLIDITY:.2f}，三次推理各自检查。"
        f"首轮的 0.90–0.92 区间以旧几何加原图掩膜的 {native_baseline.cell()} 为参照。"
        "旧几何对整鸟掩膜腐蚀后的轮廓拟合，再对两轴加回腐蚀距离补偿。"
        "新几何用开运算剥离细长的喙和尾羽后，测量躯干核心的投影轴比。"
        "开运算按局部厚度筛选，较宽的头部和翅膀可能部分保留。"
        "两列还使用了不同的分割权重，轴比差反映管线整体变化。",
        "",
        "同一原图以 640 单张 CPU 推理，预热 2 次后连续测 7 次，取中位数。"
        "推理列为 Ultralytics 计时，预测调用列含预处理与分割后处理。",
        "",
        "| 模型 | 推理（ms） | 完整单次预测调用（ms） |",
        "|---|---:|---:|",
        f"| {LEGACY_MODEL.name} | {old_time[0]:.1f} | {old_time[1]:.1f} |",
        f"| {Path(current.ckpt_path).name} | {new_time[0]:.1f} | {new_time[1]:.1f} |",
        "",
        "## 合成椭圆",
        "",
        "把已知轴比的椭圆贴到回归照片的一角，使用其真值掩膜测量几何误差。"
        "带附肢的样本包含窄尾、双腿及细颈连接的头。每组覆盖 7 种轴比、3 种尺寸与各自的旋转角度。"
        "JPEG 扰动只改变照片，真值掩膜保持原样。",
        "",
        "对照首轮代码时，相同掩膜的圆盘边界像素可因 OpenCV 4.11 的距离变换浮点波动而改变。"
        "本轮使用相邻平方距离的中点判定盘边界，保留原本的整数半径。"
        "[OpenCV 缺陷记录](https://github.com/opencv/opencv/issues/24082)",
        "",
    ]
    print("Measuring synthetic ellipses", flush=True)
    series = {"旧几何": [], "新几何": []}
    details = []
    error_rows = []
    for appendages, target in ((False, 0.02), (True, 0.03)):
        label = "附肢" if appendages else "干净"
        truth = []
        start = len(details)
        for tenth in range(4, 11):
            ratio = tenth / 10
            for major, angle in ((80, 0), (220, 37), (360, 73)):
                image, mask = synthetic(regression, ratio, major, angle, appendages)
                old, new = [], []
                for _, transformed in variants(image, mask):
                    old.append(legacy_geometry(transformed))
                    new.append(capture(lambda: new_geometry(transformed, args.core_fraction)))
                series["旧几何"].append(old)
                series["新几何"].append(new)
                truth.append(ratio)
                details.append(f"| {label} | {ratio:.1f} | {major} | {angle}° | {old[0].cell()} | {new[0].cell()} |")
        for method, outcomes in series.items():
            errors = [abs(case[0].ratio - ratio) for case, ratio in zip(outcomes[start:], truth)
                      if case[0].ratio is not None]
            error_rows.append(f"| {label} | {method} | {len(errors)}/{len(truth)} | "
                              f"{number(fmean(errors) if errors else None)} | {number(max(errors, default=None))} | "
                              f"{scored(errors, len(truth), target)}（≤{target:.2f}） |")
    lines += [
        "| 样本 | 管线 | 有效/总数 | MAE | 最大绝对误差 | 达标数 |",
        "|---|---|---:|---:|---:|---:|",
        *error_rows, "",
        "| 样本 | 真值 | 标称长轴（px） | 角度 | 旧几何 | 新几何 |",
        "|---|---:|---:|---:|---:|---:|",
        *details, "",
    ]
    summary(lines, series)

    lines += [
        "## 真实鸟照扰动",
        "",
        "对同一批照片跑完整旧、新管线。回归照片使用原始分辨率，其余照片先将长边缩至 1600 px。"
        "±5° 旋转保持原画布大小，空白边以反射填充。SD 为原图、两种缩放、三种 JPEG 和 ±5° 中"
        "所有有效读数的总体标准差。达标统计要求这八种输入均返回读数。翻转与 90° 单独对照原图，"
        "任一读数缺失计为未通过。",
        "",
    ]
    series = {"旧管线": [], "新管线": []}
    for photo, image, old in zip(PHOTOS, images, old_rows):
        print("Measuring photo:", photo.key, flush=True)
        new = [capture(lambda: new_photo(altered, current, args.core_fraction))
               for altered, _ in variants(image)]
        series["旧管线"].append(old)
        series["新管线"].append(new)
        lines += [
            f"### {photo.title}",
            "",
            f"{image.shape[1]}×{image.shape[0]}。{photo.credit}。"
            f"[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:{photo.commons_file})",
            "",
            "| 输入 | 旧轴比 | 新轴比 | 新 AMS | 新三次极差 |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, previous, now in zip(VARIANTS, old, new):
            lines.append(f"| {label} | {previous.cell()} | {now.cell()} | {number(now.ams)} | {number(now.spread)} |")
        lines += [
            "",
            "| 管线 | SD | SD 有效输入 | 翻转绝对差 | 90° 绝对差 |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, results in (("旧管线", old), ("新管线", new)):
            sd, count, flip, turn = repeatability(results)
            lines.append(f"| {label} | {number(sd)} | {count}/8 | {number(flip)} | {number(turn)} |")
        lines.append("")
    summary(lines, series)
    lines.append("合成结果覆盖几何测量误差。真实照片未标注躯干真值，因此真实样本用于比较重复性、拒绝行为和回归样本的轴比。")
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".eval-cache")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "RESULTS.md")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="New pipeline weights or local path")
    parser.add_argument("--core-fraction", type=float, default=DEFAULT_CORE_FRACTION)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--legacy-python", help="Python executable with the historical Ultralytics installed")
    parser.add_argument("--legacy-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.legacy_only:
        args.output.write_text(json.dumps(measure_legacy(load_inputs(args))), encoding="utf-8")
    else:
        run(args)
