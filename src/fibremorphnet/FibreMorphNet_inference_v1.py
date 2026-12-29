"""FibreMorphNet v1.1: full-image SEM inference and fitted GAM correction.

Set ROOT to the folder containing SEM images and run this script. Each input
must contain only the fibrous structure, with scale bars, information panels
and annotations removed beforehand. GAM corrects the diameter distribution.
"""
from __future__ import annotations
from . import fibremorphnet_histograms as histograms
from . import fibremorphnet_model_v1 as trainNN
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple
import csv
import heapq
import json
import os

import cv2
import numpy as np
import torch
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")


# ============================================================
# USER SETTINGS — paths, correction and output switches
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
# folder containing SEM images
ROOT = SCRIPT_DIR / "example"
CKPT_PATH = SCRIPT_DIR / "FibreMorphNet_v1.pt"    # bundled neural-network weights
OUT_ROOT = Path.cwd() / "FibreMorphNet_v1.1_results_run"

APPLY_GAM_CORRECTION = True
# Operating thresholds for centreline selection before NMS.
MEASURABILITY_THRESHOLD = 0.999
CENTERLINE_THRESHOLD = 0.90
MAX_ITEMS: Optional[int] = None

# Preview groups are independent; False means that group creates no PNGs.
SAVE_HEAD_MAPS = False                           # SEM/head montages
SAVE_SEPARATE_OVERLAY_IMAGES = False              # complete scalar-map overlays
# overlays on measurable regions
SAVE_MEASURABLE_HEAD_OVERLAYS = True
PREVIEW_DIAMETER = True
PREVIEW_ORIENTATION = True
PREVIEW_MEASURABILITY = True
PREVIEW_CENTERLINE = True
SAVE_HISTOGRAM_PREVIEWS = True
# optional unit counts in PNG/CSV/NPZ
SAVE_UNIT_NMS_HISTOGRAMS = False
SAVE_GAM_DIAGNOSTIC_PREVIEWS = False              # GAM retention-function plot

# Numerical outputs; pooled histograms use raw sums, never averages of curves.
# compressed per-image prediction maps
SAVE_PREDICTION_NPZ = False
SAVE_EMBEDDING_IN_NPZ = False
# histogram tables and statistics
SAVE_HISTOGRAM_CSV = True
SAVE_HISTOGRAM_NPZ = False                       # compressed histogram arrays
# plus the always-pooled result
SAVE_PER_IMAGE_HISTOGRAMS = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = True
AMP_DTYPE = "bf16"                               # "bf16" or "fp16"


# ============================================================
# ADVANCED SETTINGS — analysis grid, model contract and display
# ============================================================
PAD_TO_MULTIPLE = 32
PAD_MODE = cv2.BORDER_REFLECT_101
EXPECTED_TRAINING_SCRIPT_VERSION = "FibreMorphNet34_v45"
EXPECTED_MODEL_VARIANT = "UNetResNet34_v30_production_four_phase_task_specific_bottleneck_context_DOVCL_5head"
HISTOGRAM_SUPPORT_MODE = "centerline_nms"
DIAMETER_HIST_BIN_WIDTH_PX = 1.0
DIAMETER_HIST_XMIN_PX = 0.0
DIAMETER_HIST_XMAX_PX = 250.0
ORIENTATION_HIST_BIN_WIDTH_DEG = 1.0
ORIENTATION_HIST_XMIN_DEG = 0.0
ORIENTATION_HIST_XMAX_DEG = 180.0
# bar, bar_outline, step, step_filled, line
HISTOGRAM_STYLE_VARIANTS = ["bar"]
HISTOGRAM_COLOUR = "#0072B2"
HISTOGRAM_SHOW_GRID = True

# Recommended NMS settings based on validation.
CENTERLINE_NMS_RADIUS_PX = 1.0
CENTERLINE_NMS_SECOND_RADIUS_PX: Optional[float] = 2.0
CENTERLINE_NMS_SMOOTH_SIGMA_PX = 0.0
CENTERLINE_NMS_TIE_EPS = 1e-7
CENTERLINE_NMS_METHOD = "raster_priority_topology_v1"
GAM_ALLOWED_CENTERLINE_THRESHOLDS = (0.90, 0.30)

FIG_DPI = 150
DIAMETER_DISPLAY_PMIN = 1.0
DIAMETER_DISPLAY_PMAX = 99.0
DIAMETER_CMAP = "turbo"
ORIENTATION_CMAP = "hsv"
MEASURABILITY_CMAP = "Spectral_r"
CENTERLINE_PROB_CMAP = "magma"
OVERLAY_ALPHA_DIAMETER = 0.35
OVERLAY_ALPHA_ORIENTATION = 0.35
OVERLAY_ALPHA_MEASURABILITY = 0.35
OVERLAY_ALPHA_CENTERLINE = 0.55
COLORBAR_LABEL_FONTSIZE = 14
COLORBAR_TICK_FONTSIZE = 12
TITLE_FONTSIZE = 13
AXIS_LABEL_FONTSIZE = 14
AXIS_TICK_FONTSIZE = 12


def configure_output_paths() -> None:
    root = Path(OUT_ROOT)
    heads = root / "head_maps"
    overlays = root / "head_overlays"
    measurable_overlays = root / "measurable_head_overlays"
    paths = {"OUT_PREDICTIONS": root / "predictions_npz", "OUT_HEADS": heads,
             "OUT_OVERLAYS": overlays, "OUT_MEASURABLE_OVERLAYS": measurable_overlays,
             "OUT_SUMMARY": root / "prediction_summary.csv",
             "OUT_MANIFEST": root / "prediction_manifest.csv",
             "OUT_CONFIG": root / "inference_config.json",
             "OUT_HISTOGRAMS": root / "histograms"}
    for name in ("diameter", "orientation", "measurability", "centerline"):
        suffix = name.upper()
        paths[f"OUT_{suffix}"] = heads / name
        paths[f"OUT_OVERLAY_{suffix}"] = overlays / name
        paths[f"OUT_MEASURABLE_OVERLAY_{suffix}"] = measurable_overlays / name
    globals().update(paths)


def validate_training_contract() -> None:
    actual_version = str(getattr(trainNN, "SCRIPT_VERSION", "unknown"))
    actual_variant = str(getattr(trainNN, "MODEL_VARIANT", "unknown"))
    if actual_version != EXPECTED_TRAINING_SCRIPT_VERSION:
        raise RuntimeError(
            "The model module does not match this release: "
            f"SCRIPT_VERSION={actual_version!r}. Expected "
            f"{EXPECTED_TRAINING_SCRIPT_VERSION!r}. Keep this inference file beside "
            "fibremorphnet_model_v1.py."
        )
    if actual_variant != EXPECTED_MODEL_VARIANT:
        raise RuntimeError(
            "Model architecture mismatch: "
            f"MODEL_VARIANT={actual_variant!r}, expected {EXPECTED_MODEL_VARIANT!r}."
        )


# ============================================================
# DATACLASSES
# ============================================================
@dataclass
class Prediction:
    diameter_px: np.ndarray
    orientation_x: np.ndarray
    orientation_y: np.ndarray
    measurability: np.ndarray
    centerline_prob: np.ndarray
    centerline_nms: np.ndarray
    embedding: np.ndarray


# ============================================================
# IO
# ============================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def basename_no_ext(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def list_image_paths() -> List[str]:
    folder = Path(ROOT)
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    if not folder.is_dir():
        return []
    return sorted(str(path) for path in folder.iterdir()
                  if path.is_file() and path.suffix.lower() in extensions)


def load_gray_u8(path: str) -> np.ndarray:
    # Read through Python so Windows paths containing Unicode work with OpenCV.
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    if image.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        image = cv2.cvtColor(image, code)
    if image.ndim != 2:
        raise RuntimeError(
            f"Expected grayscale image, got shape {image.shape}: {path}")
    if image.dtype == np.uint8:
        return image

    values = image.astype(np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise RuntimeError(f"Image contains no finite values: {path}")
    lo, hi = np.percentile(finite, [0.1, 99.9])
    if hi <= lo + 1e-8:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


# ============================================================
# MODEL / INFERENCE
# ============================================================
def preprocess_image(image_u8: np.ndarray) -> torch.Tensor:
    image_f01 = trainNN.to_float01(image_u8)
    tensor = trainNN.preprocess_img_gray_to_tensor(image_f01)
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise RuntimeError(
            "trainNN preprocessing must return [3,H,W] = [gray,sobel_x,sobel_y]"
        )
    return tensor.unsqueeze(0)


def pad_image_to_multiple(image_u8: np.ndarray, multiple: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = image_u8.shape
    multiple = max(int(multiple), 1)
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return image_u8, (h, w)
    padded = cv2.copyMakeBorder(
        image_u8,
        0,
        pad_h,
        0,
        pad_w,
        borderType=PAD_MODE,
    )
    return padded, (h, w)


def _strip_uniform_prefix(state: Dict[str, torch.Tensor], prefix: str):
    if state and all(str(key).startswith(prefix) for key in state):
        return {str(key)[len(prefix):]: value for key, value in state.items()}
    return state


def extract_state_dict(checkpoint) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise RuntimeError("Checkpoint is not a non-empty dictionary")

    for key in ("model", "state_dict", "model_state_dict"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict) and candidate:
            state = candidate
            break
    else:
        state = checkpoint

    state = _strip_uniform_prefix(state, "module.")
    state = _strip_uniform_prefix(state, "_orig_mod.")
    state = _strip_uniform_prefix(state, "model.")

    if not state or not all(torch.is_tensor(value) for value in state.values()):
        raise RuntimeError(
            "Could not identify a tensor state_dict in checkpoint")
    return state


def load_model(path: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model = trainNN.build_model().to(DEVICE)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = extract_state_dict(checkpoint)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Strict checkpoint load failed: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.eval()
    print("FibreMorphNet five-head checkpoint loaded successfully.")
    return model


def resolve_amp_dtype() -> torch.dtype:
    mode = str(AMP_DTYPE).strip().lower()
    if mode in {"bf16", "bfloat16"}:
        if DEVICE.startswith("cuda") and not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "AMP_DTYPE='bf16' requires CUDA bfloat16 support")
        return torch.bfloat16
    if mode in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unsupported AMP_DTYPE={AMP_DTYPE!r}")


# Directional centreline non-maximum suppression.
NMS_METHOD = "raster_priority_topology_v1"
LEGACY_NMS_METHOD = "legacy_bilinear"
_RING = ((-1, -1), (-1, 0), (-1, 1), (0, 1),
         (1, 1), (1, 0), (1, -1), (0, -1))


def bilinear_sample_with_offset(image, normal_x, normal_y, offset_px):
    """Historical OpenCV INTER_LINEAR / BORDER_REFLECT_101 operation."""
    h, w = image.shape
    yy, xx = np.mgrid[:h, :w]
    return cv2.remap(
        np.asarray(image, dtype=np.float32),
        xx.astype(np.float32) + float(offset_px) * normal_x.astype(np.float32),
        yy.astype(np.float32) + float(offset_px) * normal_y.astype(np.float32),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
    )


def _components(points, connectivity):
    remaining = set(points)
    result = []
    while remaining:
        seed = remaining.pop()
        stack, group = [seed], {seed}
        while stack:
            y, x = stack.pop()
            neighbours = {
                q for q in remaining
                if (max(abs(q[0]-y), abs(q[1]-x)) == 1 if connectivity == 8
                    else abs(q[0]-y) + abs(q[1]-x) == 1)
            }
            remaining -= neighbours
            group |= neighbours
            stack.extend(neighbours)
        result.append(group)
    return result


@lru_cache(maxsize=1)
def _simple_point_lut():
    """256 local patterns for sequential (8 foreground, 4 background) deletion.

    A removable point has one foreground component in its 8-neighbourhood
    and one background component incident on its 4-neighbourhood. Isolated
    points and endpoints (<=1 foreground neighbour) are also protected.
    Background corner components not incident on the centre do not count.
    """
    lut = np.zeros(256, dtype=bool)
    for code in range(256):
        fg = {_RING[i] for i in range(8) if code & (1 << i)}
        bg = set(_RING) - fg
        incident_bg = sum(
            any(abs(y)+abs(x) == 1 for y, x in group)
            for group in _components(bg, 4)
        )
        lut[code] = (len(fg) > 1 and len(_components(fg, 8)) == 1
                     and incident_bg == 1)
    lut.flags.writeable = False
    return lut


def raster_transverse_maxima(profile, orientation_x, tie_eps=1e-7):
    """Preferred locations; compare actual adjacent pixels, not interpolation.

    cos(2 theta)>=0 means |cos(theta)|>=|sin(theta)|: for this tangent the
    transverse raster axis is y; otherwise it is x. The deterministic tie
    convention chooses the larger y/x coordinate. This preference is not
    itself applied as a destructive binary filter at turns or junctions.
    """
    p = np.pad(profile, 1, mode="constant", constant_values=-np.inf)
    eps = float(tie_eps)
    return np.where(
        orientation_x >= 0,
        (profile >= p[:-2, 1:-1]-eps) & (profile > p[2:, 1:-1]+eps),
        (profile >= p[1:-1, :-2]-eps) & (profile > p[1:-1, 2:]+eps),
    )


def thin_preserving_raster_maxima(mask, profile, preferred):
    """Sequential probability-priority thinning with protected ridge maxima.

    Recheck the local topology after each deletion. Simultaneous deletion of
    individually simple pixels would not provide the same guarantee.
    Lower-probability pixels are considered first; ties use y, then x.
    Every changed neighbour is revisited until no allowed deletion remains.
    """
    mask = np.asarray(mask, dtype=bool)
    work = np.pad(mask, 1).astype(np.uint8)
    protected = np.pad(mask & preferred, 1)
    score = np.pad(profile, 1)
    queued = work.astype(bool) & ~protected
    todo = [(float(score[y, x]), int(y), int(x))
            for y, x in np.argwhere(queued)]
    if not todo:
        return mask.copy()
    heapq.heapify(todo)
    lut = _simple_point_lut()
    while todo:
        _, y, x = heapq.heappop(todo)
        queued[y, x] = False
        if not work[y, x]:
            continue
        code = sum(int(work[y+dy, x+dx]) << i
                   for i, (dy, dx) in enumerate(_RING))
        if not lut[code]:
            continue
        work[y, x] = 0
        for dy, dx in _RING:
            a, b = y+dy, x+dx
            if work[a, b] and not protected[a, b] and not queued[a, b]:
                queued[a, b] = True
                heapq.heappush(todo, (float(score[a, b]), a, b))
    return work[1:-1, 1:-1].astype(bool)


def _directional_centerline_nms_impl(
    centerline_prob, measurability, orientation_x, orientation_y, *,
    centerline_threshold=CENTERLINE_THRESHOLD, measurability_threshold=MEASURABILITY_THRESHOLD,
    radius_px=1.0, second_radius_px=2.0, smooth_sigma_px=0.0,
    tie_eps=1e-7, method=NMS_METHOD,
):
    """Apply CL/M thresholds before profile smoothing, as in inference."""
    cl, meas, ox, oy = [np.asarray(a, dtype=np.float32) for a in
                        (centerline_prob, measurability, orientation_x, orientation_y)]
    if cl.ndim != 2 or not (cl.shape == meas.shape == ox.shape == oy.shape):
        raise ValueError(
            "CL, measurability and orientation must be equal 2-D arrays")
    if method not in {NMS_METHOD, LEGACY_NMS_METHOD}:
        raise ValueError(f"Unknown NMS method: {method!r}")
    for name, value in (("radius_px", radius_px), ("smooth_sigma_px", smooth_sigma_px),
                        ("tie_eps", tie_eps), ("centerline_threshold",
                                               centerline_threshold),
                        ("measurability_threshold", measurability_threshold)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if radius_px <= 0 or smooth_sigma_px < 0 or tie_eps < 0:
        raise ValueError("Use radius_px>0, smooth_sigma_px>=0, tie_eps>=0")
    if second_radius_px is not None and not np.isfinite(second_radius_px):
        raise ValueError("second_radius_px must be finite or None")
    candidate = (np.isfinite(cl) & np.isfinite(meas) & np.isfinite(ox) & np.isfinite(oy)
                 & (meas >= float(measurability_threshold))
                 & (cl >= float(centerline_threshold)))
    if not np.any(candidate):
        return np.zeros(cl.shape, dtype=bool)
    # Invalid probabilities have no support; do not spread NaNs through remap.
    safe_cl = np.where(np.isfinite(cl), cl, 0).astype(np.float32)
    profile = (cv2.GaussianBlur(
        safe_cl, (0, 0), sigmaX=float(smooth_sigma_px), sigmaY=float(smooth_sigma_px),
        borderType=cv2.BORDER_REFLECT_101,
    ) if smooth_sigma_px > 0 else safe_cl)
    theta = 0.5 * np.arctan2(np.where(np.isfinite(oy), oy, 0),
                             np.where(np.isfinite(ox), ox, 1))
    nx, ny = - \
        np.sin(theta).astype(np.float32), np.cos(theta).astype(np.float32)
    radii = [float(radius_px)]
    if (second_radius_px is not None and second_radius_px > 0
            and not np.isclose(second_radius_px, radii[0])):
        radii.append(float(second_radius_px))
    keep = candidate.copy()
    eps = float(tie_eps)
    for radius in radii:
        minus = bilinear_sample_with_offset(profile, nx, ny, -radius)
        plus = bilinear_sample_with_offset(profile, nx, ny, radius)
        keep &= (profile >= minus-eps) & (profile > plus+eps)
    if method == LEGACY_NMS_METHOD or not np.any(keep):
        return keep
    preferred = raster_transverse_maxima(profile, ox, tie_eps=eps)
    return thin_preserving_raster_maxima(keep, profile, preferred)


def directional_centerline_nms(
    centerline_prob: np.ndarray,
    measurability: np.ndarray,
    orientation_x: np.ndarray,
    orientation_y: np.ndarray,
) -> np.ndarray:
    # Histogram processing uses the NMS support obtained with these thresholds.
    return _directional_centerline_nms_impl(
        centerline_prob, measurability, orientation_x, orientation_y,
        centerline_threshold=CENTERLINE_THRESHOLD,
        measurability_threshold=MEASURABILITY_THRESHOLD,
        radius_px=CENTERLINE_NMS_RADIUS_PX,
        second_radius_px=CENTERLINE_NMS_SECOND_RADIUS_PX,
        smooth_sigma_px=CENTERLINE_NMS_SMOOTH_SIGMA_PX,
        tie_eps=CENTERLINE_NMS_TIE_EPS,
        method=CENTERLINE_NMS_METHOD,
    )


@torch.inference_mode()
def infer(model, image_u8: np.ndarray) -> Prediction:
    padded_u8, original_shape = pad_image_to_multiple(
        image_u8, PAD_TO_MULTIPLE)
    tensor = preprocess_image(padded_u8).to(DEVICE, non_blocking=True)
    amp_enabled = bool(USE_AMP and DEVICE.startswith("cuda"))

    with torch.autocast(
        device_type="cuda",
        enabled=amp_enabled,
        dtype=resolve_amp_dtype() if amp_enabled else None,
    ):
        outputs = model(tensor)

    if not isinstance(outputs, (tuple, list)) or len(outputs) != 5:
        length = len(outputs) if isinstance(
            outputs, (tuple, list)) else "not a sequence"
        raise RuntimeError(
            "Expected five outputs (diameter, orientation, measurability, centerline, embedding), "
            f"received {length}."
        )

    diameter_raw, orientation_raw, measurability_logits, centerline_logits, embedding = outputs
    # Decode without an upper cap. Values above the supported analysis domain
    # remain available for auditing and are excluded from numerical results.
    diameter = trainNN.decode_diameter_for_inference(diameter_raw)[0, 0]
    orientation = torch.tanh(orientation_raw)
    orientation = orientation / torch.sqrt(
        torch.sum(orientation * orientation, dim=1, keepdim=True)
    ).clamp_min(1e-8)
    orientation = orientation[0]
    measurability = torch.sigmoid(measurability_logits)[0, 0]
    centerline = torch.sigmoid(centerline_logits)[0, 0]
    embedding = embedding[0]

    h, w = original_shape
    diameter = diameter[:h, :w]
    orientation = orientation[:, :h, :w]
    measurability = measurability[:h, :w]
    centerline = centerline[:h, :w]
    embedding = embedding[:, :h, :w]

    expected = tuple(image_u8.shape)
    for name, value in (
        ("diameter", diameter),
        ("orientation_x", orientation[0]),
        ("measurability", measurability),
        ("centerline", centerline),
        ("embedding", embedding[0]),
    ):
        if tuple(value.shape) != expected:
            raise RuntimeError(
                f"{name} output shape {tuple(value.shape)} != input {expected}")

    diameter_np = diameter.float().cpu().numpy().astype(np.float32)
    orientation_x_np = orientation[0].float().cpu().numpy().astype(np.float32)
    orientation_y_np = orientation[1].float().cpu().numpy().astype(np.float32)
    measurability_np = measurability.float().cpu().numpy().astype(np.float32)
    centerline_prob_np = centerline.float().cpu().numpy().astype(np.float32)
    embedding_np = embedding.float().cpu().numpy().astype(np.float32)

    centerline_nms = directional_centerline_nms(
        centerline_prob=centerline_prob_np,
        measurability=measurability_np,
        orientation_x=orientation_x_np,
        orientation_y=orientation_y_np,
    )

    return Prediction(
        diameter_px=diameter_np,
        orientation_x=orientation_x_np,
        orientation_y=orientation_y_np,
        measurability=measurability_np,
        centerline_prob=centerline_prob_np,
        centerline_nms=centerline_nms.astype(np.uint8),
        embedding=embedding_np,
    )


# ============================================================
# VISUALIZATION HELPERS
# ============================================================


def orientation_deg(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.mod(0.5 * np.degrees(np.arctan2(y, x)), 180.0).astype(np.float32)


def make_masked_cmap(name: str):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(color="black")
    return cmap


def masked_for_display(values: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if mask is None:
        return arr
    return np.ma.array(arr, mask=~mask.astype(bool))


def robust_range(values: np.ndarray, mask: Optional[np.ndarray], pmin: float, pmax: float) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float32)
    if mask is not None:
        arr = arr[mask.astype(bool)]
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0
    lo = float(np.percentile(arr, pmin))
    hi = float(np.percentile(arr, pmax))
    if hi <= lo + 1e-8:
        hi = lo + 1.0
    return lo, hi


def _masked_float_for_preview(
    data: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32).copy()
    if mask is not None:
        arr[~np.asarray(mask, dtype=bool)] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _transparent_masked_cmap(cmap_name: str):
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(alpha=0.0)
    return cmap


def _draw_overlay_on_axis(
    ax,
    image_u8: np.ndarray,
    map_values: np.ndarray,
    mask: Optional[np.ndarray],
    cmap_name: str,
    vmin: float,
    vmax: float,
    alpha: float,
    title: Optional[str],
):
    arr = _masked_float_for_preview(map_values, mask)
    cmap = _transparent_masked_cmap(cmap_name)
    ax.imshow(image_u8, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    im = ax.imshow(
        arr,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        alpha=float(alpha),
        interpolation="nearest",
    )
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.set_axis_off()
    return im


def save_overlay_figure(
    output_path: str,
    image_u8: np.ndarray,
    map_values: np.ndarray,
    mask: Optional[np.ndarray],
    cmap_name: str,
    colorbar_label: str,
    vmin: float,
    vmax: float,
    alpha: float,
) -> None:
    """Save a standalone SEM overlay with a scalar colour scale.

    The exported figure intentionally has no title. It retains the grayscale
    SEM underlay, translucent scalar field, hidden axes and a colorbar.
    """
    ensure_dir(os.path.dirname(output_path))
    arr = _masked_float_for_preview(map_values, mask)
    cmap = _transparent_masked_cmap(cmap_name)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image_u8, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    im = ax.imshow(
        arr,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        alpha=float(alpha),
        interpolation="nearest",
    )
    ax.set_axis_off()
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(colorbar_label, fontsize=COLORBAR_LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONTSIZE)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_overlay_map_figure(
    output_path: str,
    image_u8: np.ndarray,
    map_values: np.ndarray,
    cmap_name: str,
    colorbar_label: str,
    vmin: float,
    vmax: float,
    alpha: float,
    right_title: str,
    mask: Optional[np.ndarray] = None,
    save_separate_overlay_path: Optional[str] = None,
) -> None:
    if SAVE_HEAD_MAPS:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(10.8, 5.2),
            dpi=FIG_DPI,
            constrained_layout=True,
        )
        axes[0].imshow(image_u8, cmap="gray",
                       interpolation="nearest", vmin=0, vmax=255)
        axes[0].set_title("SEM", fontsize=TITLE_FONTSIZE)
        axes[0].set_axis_off()

        im = _draw_overlay_on_axis(
            axes[1],
            image_u8=image_u8,
            map_values=map_values,
            mask=mask,
            cmap_name=cmap_name,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            title=right_title,
        )
        cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label(colorbar_label, fontsize=COLORBAR_LABEL_FONTSIZE)
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONTSIZE)

        fig.savefig(output_path, dpi=FIG_DPI,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)

    if save_separate_overlay_path is not None and SAVE_SEPARATE_OVERLAY_IMAGES:
        save_overlay_figure(
            output_path=save_separate_overlay_path,
            image_u8=image_u8,
            map_values=map_values,
            mask=mask,
            cmap_name=cmap_name,
            colorbar_label=colorbar_label,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
        )


def save_diameter_montage(
    output_path: str,
    separate_overlay_path: Optional[str],
    threshold_overlay_path: Optional[str],
    image_u8: np.ndarray,
    pred: Prediction,
    vmin: float,
    vmax: float,
) -> None:
    diameter_supported = histograms.supported_diameter_mask(pred.diameter_px)
    pred_measurable_mask = (
        (pred.measurability >= float(MEASURABILITY_THRESHOLD)) & diameter_supported)

    if SAVE_HEAD_MAPS:
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15.0, 5.2),
            dpi=FIG_DPI,
            constrained_layout=True,
        )

        axes[0].imshow(image_u8, cmap="gray",
                       interpolation="nearest", vmin=0, vmax=255)
        axes[0].set_title("SEM", fontsize=TITLE_FONTSIZE)
        axes[0].set_axis_off()

        overlay_full_im = _draw_overlay_on_axis(
            axes[1],
            image_u8=image_u8,
            map_values=pred.diameter_px,
            mask=diameter_supported,
            cmap_name=DIAMETER_CMAP,
            vmin=vmin,
            vmax=vmax,
            alpha=OVERLAY_ALPHA_DIAMETER,
            title="Predicted fibre diameter",
        )
        _draw_overlay_on_axis(
            axes[2],
            image_u8=image_u8,
            map_values=pred.diameter_px,
            mask=pred_measurable_mask,
            cmap_name=DIAMETER_CMAP,
            vmin=vmin,
            vmax=vmax,
            alpha=OVERLAY_ALPHA_DIAMETER,
            title=f"Predicted fibre diameter\n(measurability >= {MEASURABILITY_THRESHOLD:.3f})",
        )

        cbar = fig.colorbar(
            overlay_full_im, ax=axes[1:3], fraction=0.032, pad=0.03)
        cbar.set_label("Fibre diameter [px]", fontsize=COLORBAR_LABEL_FONTSIZE)
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONTSIZE)

        fig.savefig(output_path, dpi=FIG_DPI,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)

    if separate_overlay_path is not None and SAVE_SEPARATE_OVERLAY_IMAGES:
        save_overlay_figure(
            output_path=separate_overlay_path,
            image_u8=image_u8,
            map_values=pred.diameter_px,
            mask=diameter_supported,
            cmap_name=DIAMETER_CMAP,
            colorbar_label="Fibre diameter [px]",
            vmin=vmin,
            vmax=vmax,
            alpha=OVERLAY_ALPHA_DIAMETER,
        )

    if threshold_overlay_path is not None and SAVE_MEASURABLE_HEAD_OVERLAYS:
        save_overlay_figure(
            output_path=threshold_overlay_path,
            image_u8=image_u8,
            map_values=pred.diameter_px,
            mask=pred_measurable_mask,
            cmap_name=DIAMETER_CMAP,
            colorbar_label="Fibre diameter [px]",
            vmin=vmin,
            vmax=vmax,
            alpha=OVERLAY_ALPHA_DIAMETER,
        )


def save_orientation_montage(
    output_path: str,
    separate_overlay_path: Optional[str],
    threshold_overlay_path: Optional[str],
    image_u8: np.ndarray,
    pred: Prediction,
) -> None:
    pred_measurable_mask = pred.measurability >= float(MEASURABILITY_THRESHOLD)
    pred_angle_deg = orientation_deg(pred.orientation_x, pred.orientation_y)

    if SAVE_HEAD_MAPS:
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15.0, 5.2),
            dpi=FIG_DPI,
            constrained_layout=True,
        )

        axes[0].imshow(image_u8, cmap="gray",
                       interpolation="nearest", vmin=0, vmax=255)
        axes[0].set_title("SEM", fontsize=TITLE_FONTSIZE)
        axes[0].set_axis_off()

        overlay_full_im = _draw_overlay_on_axis(
            axes[1],
            image_u8=image_u8,
            map_values=pred_angle_deg,
            mask=None,
            cmap_name=ORIENTATION_CMAP,
            vmin=0.0,
            vmax=180.0,
            alpha=OVERLAY_ALPHA_ORIENTATION,
            title="Predicted axial orientation",
        )
        _draw_overlay_on_axis(
            axes[2],
            image_u8=image_u8,
            map_values=pred_angle_deg,
            mask=pred_measurable_mask,
            cmap_name=ORIENTATION_CMAP,
            vmin=0.0,
            vmax=180.0,
            alpha=OVERLAY_ALPHA_ORIENTATION,
            title=f"Predicted axial orientation\n(measurability >= {MEASURABILITY_THRESHOLD:.3f})",
        )

        cbar = fig.colorbar(
            overlay_full_im, ax=axes[1:3], fraction=0.032, pad=0.03)
        cbar.set_label("Fibre orientation [deg]",
                       fontsize=COLORBAR_LABEL_FONTSIZE)
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONTSIZE)

        fig.savefig(output_path, dpi=FIG_DPI,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)

    if separate_overlay_path is not None and SAVE_SEPARATE_OVERLAY_IMAGES:
        save_overlay_figure(
            output_path=separate_overlay_path,
            image_u8=image_u8,
            map_values=pred_angle_deg,
            mask=None,
            cmap_name=ORIENTATION_CMAP,
            colorbar_label="Fibre orientation [deg]",
            vmin=0.0,
            vmax=180.0,
            alpha=OVERLAY_ALPHA_ORIENTATION,
        )

    if threshold_overlay_path is not None and SAVE_MEASURABLE_HEAD_OVERLAYS:
        save_overlay_figure(
            output_path=threshold_overlay_path,
            image_u8=image_u8,
            map_values=pred_angle_deg,
            mask=pred_measurable_mask,
            cmap_name=ORIENTATION_CMAP,
            colorbar_label="Fibre orientation [deg]",
            vmin=0.0,
            vmax=180.0,
            alpha=OVERLAY_ALPHA_ORIENTATION,
        )


def save_centerline_figure(output_path: str, image_u8: np.ndarray, pred: Prediction) -> None:
    pred_measurable = pred.measurability >= float(MEASURABILITY_THRESHOLD)
    centerline_prob = masked_for_display(pred.centerline_prob, pred_measurable)

    fig, axes = plt.subplots(1, 3, figsize=(
        15.2, 5.1), dpi=FIG_DPI, constrained_layout=True)

    axes[0].imshow(image_u8, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("SEM", fontsize=TITLE_FONTSIZE)
    axes[0].axis("off")

    cmap = make_masked_cmap(CENTERLINE_PROB_CMAP)
    im = axes[1].imshow(centerline_prob, cmap=cmap, vmin=0.0, vmax=1.0)
    axes[1].set_title(
        f"Centreline probability\n(measurability >= {MEASURABILITY_THRESHOLD:.3f})")
    axes[1].axis("off")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label(
        "Centreline probability [-]", fontsize=COLORBAR_LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONTSIZE)

    axes[2].imshow(image_u8, cmap="gray", vmin=0, vmax=255)
    nms_mask = pred.centerline_nms.astype(bool)
    overlay = np.zeros((*image_u8.shape, 4), dtype=np.float32)
    overlay[..., 0] = 1.0   # R
    overlay[..., 1] = 0.55  # G
    overlay[..., 2] = 0.0   # B
    overlay[..., 3] = nms_mask.astype(np.float32) * 0.95
    axes[2].imshow(overlay)
    axes[2].set_title("NMS centreline")
    axes[2].axis("off")
    axes[2].legend(
        handles=[Line2D([0], [0], color=(1.0, 0.55, 0.0),
                        lw=3, label="NMS centreline")],
        loc="lower right",
        framealpha=0.95,
        handlelength=3.5,
        fontsize=11,
    )

    fig.savefig(output_path, dpi=FIG_DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_diameter_figure(
    base: str,
    image_u8: np.ndarray,
    pred: Prediction,
) -> None:
    diameter_supported = histograms.supported_diameter_mask(pred.diameter_px)
    pred_measurable_mask = (
        (pred.measurability >= float(MEASURABILITY_THRESHOLD)) & diameter_supported)
    display_mask = pred_measurable_mask if np.any(
        pred_measurable_mask) else diameter_supported
    vmin, vmax = robust_range(
        pred.diameter_px,
        display_mask,
        DIAMETER_DISPLAY_PMIN,
        DIAMETER_DISPLAY_PMAX,
    )
    save_diameter_montage(
        output_path=os.path.join(OUT_DIAMETER, f"{base}_diameter.png"),
        separate_overlay_path=os.path.join(
            OUT_OVERLAY_DIAMETER,
            f"{base}_diameter_overlay.png",
        ),
        threshold_overlay_path=os.path.join(
            OUT_MEASURABLE_OVERLAY_DIAMETER,
            f"{base}_diameter_measurable_overlay.png",
        ),
        image_u8=image_u8,
        pred=pred,
        vmin=vmin,
        vmax=vmax,
    )


def save_orientation_figure(
    base: str,
    image_u8: np.ndarray,
    pred: Prediction,
) -> None:
    save_orientation_montage(
        output_path=os.path.join(OUT_ORIENTATION, f"{base}_orientation.png"),
        separate_overlay_path=os.path.join(
            OUT_OVERLAY_ORIENTATION,
            f"{base}_orientation_overlay.png",
        ),
        threshold_overlay_path=os.path.join(
            OUT_MEASURABLE_OVERLAY_ORIENTATION,
            f"{base}_orientation_measurable_overlay.png",
        ),
        image_u8=image_u8,
        pred=pred,
    )


def save_measurability_figure(base: str, image_u8: np.ndarray, pred: Prediction) -> None:
    save_overlay_map_figure(
        output_path=os.path.join(
            OUT_MEASURABILITY, f"{base}_measurability.png"),
        image_u8=image_u8,
        map_values=pred.measurability,
        cmap_name=MEASURABILITY_CMAP,
        colorbar_label="Measurability [-]",
        vmin=0.0,
        vmax=1.0,
        alpha=OVERLAY_ALPHA_MEASURABILITY,
        right_title="Predicted measurability",
        mask=None,
        save_separate_overlay_path=os.path.join(
            OUT_OVERLAY_MEASURABILITY,
            f"{base}_measurability_overlay.png",
        ),
    )

    if SAVE_MEASURABLE_HEAD_OVERLAYS:
        pred_measurable_mask = pred.measurability >= float(
            MEASURABILITY_THRESHOLD)
        save_overlay_figure(
            output_path=os.path.join(
                OUT_MEASURABLE_OVERLAY_MEASURABILITY,
                f"{base}_measurability_measurable_overlay.png",
            ),
            image_u8=image_u8,
            map_values=pred.measurability,
            mask=pred_measurable_mask,
            cmap_name=MEASURABILITY_CMAP,
            colorbar_label="Measurability [-]",
            vmin=0.0,
            vmax=1.0,
            alpha=OVERLAY_ALPHA_MEASURABILITY,
        )


def save_centerline_head(base: str, image_u8: np.ndarray, pred: Prediction) -> None:
    if SAVE_HEAD_MAPS:
        save_centerline_figure(
            output_path=os.path.join(OUT_CENTERLINE, f"{base}_centerline.png"),
            image_u8=image_u8,
            pred=pred,
        )

    if SAVE_SEPARATE_OVERLAY_IMAGES:
        save_overlay_figure(
            output_path=os.path.join(
                OUT_OVERLAY_CENTERLINE,
                f"{base}_centerline_overlay.png",
            ),
            image_u8=image_u8,
            map_values=pred.centerline_prob,
            mask=None,
            cmap_name=CENTERLINE_PROB_CMAP,
            colorbar_label="Centreline probability [-]",
            vmin=0.0,
            vmax=1.0,
            alpha=OVERLAY_ALPHA_CENTERLINE,
        )

    if SAVE_MEASURABLE_HEAD_OVERLAYS:
        pred_measurable_mask = pred.measurability >= float(
            MEASURABILITY_THRESHOLD)
        save_overlay_figure(
            output_path=os.path.join(
                OUT_MEASURABLE_OVERLAY_CENTERLINE,
                f"{base}_centerline_measurable_overlay.png",
            ),
            image_u8=image_u8,
            map_values=pred.centerline_prob,
            mask=pred_measurable_mask,
            cmap_name=CENTERLINE_PROB_CMAP,
            colorbar_label="Centreline probability [-]",
            vmin=0.0,
            vmax=1.0,
            alpha=OVERLAY_ALPHA_CENTERLINE,
        )


def _draw_histogram(ax, edges, mass, *, label, colour, style):
    p = histograms.probability(mass)
    style = str(style).lower()
    centres = edges[:-1] + 0.5*np.diff(edges)
    if style == "bar":
        ax.bar(edges[:-1], p, width=np.diff(edges),
               align="edge", color=colour, label=label)
    elif style == "bar_outline":
        ax.bar(edges[:-1], p, width=np.diff(edges), align="edge",
               fill=False, edgecolor=colour, label=label)
    elif style == "step":
        ax.stairs(p, edges, color=colour, linewidth=1.6, label=label)
    elif style == "step_filled":
        ax.stairs(p, edges, color=colour,
                  linewidth=1.5, fill=True, label=label)
    elif style == "line":
        ax.plot(centres, p, color=colour, linewidth=1.6, label=label)
    else:
        raise ValueError(f"Unsupported histogram style: {style}")


def _finish_histogram(ax, xlabel, xmax):
    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Relative frequency", fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(labelsize=AXIS_TICK_FONTSIZE)
    ax.set_xlim(0, xmax)
    ax.set_ylim(bottom=0)
    if HISTOGRAM_SHOW_GRID:
        ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def save_histogram_previews(output_dir: Path, result: dict, *, formats=None,
                            include_native=True) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gam = result["gam_result"]
    # CLI keeps its original PNG behaviour. The GUI explicitly requests formats.
    if formats is None:
        formats = ('png',)
        ordinary = SAVE_HISTOGRAM_PREVIEWS
    else:
        ordinary = bool(formats) and include_native
    if not formats:
        return
    if ordinary or (SAVE_UNIT_NMS_HISTOGRAMS and not include_native):
        plots = [
            ("Length_diameter_distribution", histograms.DIAMETER_EDGES_PX,
             result["diameter_length"], "Observed projected length", "Fibre diameter (px)", 250),
            ("ORI_axial_orientation_distribution", histograms.ORIENTATION_EDGES_DEG,
             result["orientation_length"], "FibreMorphNet orientation",
             "Axial fibre orientation (deg)", 180),
        ]
        if gam is not None:
            plots.insert(1, (
                "GAM_diameter_distribution", histograms.DIAMETER_EDGES_PX,
                gam["Hcorrected_histogram_1px_unscaled"], "FibreMorphNet NMS (GAM-corrected)",
                "Fibre diameter (px)", 250))
        if not ordinary:
            plots = []
        if SAVE_UNIT_NMS_HISTOGRAMS:
            plots.insert(0, (
                "NMS_diameter_distribution", histograms.DIAMETER_EDGES_PX,
                result["diameter_count"], "FibreMorphNet NMS", "Fibre diameter (px)", 250))
        for style in HISTOGRAM_STYLE_VARIANTS:
            for filename, edges, mass, label, xlabel, xmax in plots:
                fig, ax = plt.subplots(
                    figsize=(8.5, 5.0), dpi=FIG_DPI, constrained_layout=True)
                _draw_histogram(ax, edges, mass, label=label,
                                colour=HISTOGRAM_COLOUR, style=style)
                _finish_histogram(ax, xlabel, xmax)
                with plt.rc_context({'svg.fonttype': 'none'}):
                    for suffix in formats:
                        fig.savefig(output_dir / f"{filename}_{style}.{suffix}",
                                    dpi=FIG_DPI, facecolor="white")
                plt.close(fig)
    if SAVE_GAM_DIAGNOSTIC_PREVIEWS and gam is not None:
        fig, ax = plt.subplots(
            figsize=(8.5, 5.0), dpi=FIG_DPI, constrained_layout=True)
        curve = gam["curve_table"]
        ax.plot(curve["diameter_mid_px"],
                curve["predicted_relative_retention_shape"], color="#0072B2")
        ax.set_xlabel("Fibre diameter (px)")
        ax.set_ylabel("GAM relative retention factor")
        ax.set_xlim(0, 250)
        ax.set_ylim(bottom=0)
        if HISTOGRAM_SHOW_GRID:
            ax.grid(alpha=0.25)
        with plt.rc_context({'svg.fonttype': 'none'}):
            for suffix in formats:
                fig.savefig(output_dir / f"GAM_relative_retention.{suffix}",
                            dpi=FIG_DPI, facecolor="white")
        plt.close(fig)


def prediction_maps(pred: Prediction) -> dict:
    return {name: getattr(pred, name) for name in (
        "diameter_px", "orientation_x", "orientation_y", "measurability", "centerline_nms")}


def save_result(output_dir: Path, result: dict) -> None:
    if SAVE_HISTOGRAM_CSV or SAVE_HISTOGRAM_NPZ:
        histograms.save_data(output_dir, result,
                             save_csv=SAVE_HISTOGRAM_CSV, save_npz=SAVE_HISTOGRAM_NPZ,
                             include_unit_nms=SAVE_UNIT_NMS_HISTOGRAMS)
    if SAVE_HISTOGRAM_PREVIEWS or SAVE_GAM_DIAGNOSTIC_PREVIEWS:
        save_histogram_previews(output_dir, result)


# ============================================================
# NON-GT PREDICTION SUMMARY
# ============================================================
def finite_summary(values: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    vals = np.asarray(values[mask.astype(bool)], dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "min": np.nan,
            "max": np.nan,
        }
    return {
        "n": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "q1": float(np.percentile(vals, 25.0)),
        "q3": float(np.percentile(vals, 75.0)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def compute_prediction_summary(base: str, pred: Prediction) -> Dict[str, object]:
    pred_measurable = pred.measurability >= float(MEASURABILITY_THRESHOLD)
    centerline_candidate = (
        pred_measurable
        & (pred.centerline_prob >= float(CENTERLINE_THRESHOLD))
    )
    centerline_nms = pred.centerline_nms.astype(bool)

    diameter_supported = histograms.supported_diameter_mask(pred.diameter_px)
    diameter_measurable = finite_summary(
        pred.diameter_px, pred_measurable & diameter_supported)
    diameter_nms = finite_summary(
        pred.diameter_px, centerline_nms & diameter_supported)

    return {
        "base": base,
        "height_px": int(pred.diameter_px.shape[0]),
        "width_px": int(pred.diameter_px.shape[1]),
        "measurability_threshold": float(MEASURABILITY_THRESHOLD),
        "centerline_threshold": float(CENTERLINE_THRESHOLD),
        "pred_measurability_ge_threshold_fraction": float(np.mean(pred_measurable)),
        "pred_centerline_candidate_fraction": float(np.mean(centerline_candidate)),
        "pred_centerline_nms_fraction": float(np.mean(centerline_nms)),
        "pred_centerline_candidate_pixels": int(np.sum(centerline_candidate)),
        "pred_centerline_nms_pixels": int(np.sum(centerline_nms)),
        "diameter_measurable_n": diameter_measurable["n"],
        "diameter_measurable_mean_px": diameter_measurable["mean"],
        "diameter_measurable_median_px": diameter_measurable["median"],
        "diameter_measurable_q1_px": diameter_measurable["q1"],
        "diameter_measurable_q3_px": diameter_measurable["q3"],
        "diameter_measurable_min_px": diameter_measurable["min"],
        "diameter_measurable_max_px": diameter_measurable["max"],
        "diameter_nms_n": diameter_nms["n"],
        "diameter_nms_mean_px": diameter_nms["mean"],
        "diameter_nms_median_px": diameter_nms["median"],
        "diameter_nms_q1_px": diameter_nms["q1"],
        "diameter_nms_q3_px": diameter_nms["q3"],
        "diameter_nms_min_px": diameter_nms["min"],
        "diameter_nms_max_px": diameter_nms["max"],
    }


# ============================================================
# OUTPUT WRITERS
# ============================================================
def save_prediction_npz(base: str, pred: Prediction) -> str:
    path = os.path.join(OUT_PREDICTIONS, f"{base}_predictions.npz")
    arrays = {
        # Uncapped diagnostic output; use the explicit support masks for analysis.
        "diameter_px": pred.diameter_px.astype(np.float32),
        "diameter_in_supported_range": histograms.supported_diameter_mask(pred.diameter_px),
        "orientation_x": pred.orientation_x.astype(np.float32),
        "orientation_y": pred.orientation_y.astype(np.float32),
        "measurability": pred.measurability.astype(np.float32),
        "centerline_prob": pred.centerline_prob.astype(np.float32),
        "centerline_nms": pred.centerline_nms.astype(np.uint8),
        "centerline_nms_in_supported_range": (
            pred.centerline_nms.astype(
                bool) & histograms.supported_diameter_mask(pred.diameter_px)
        ).astype(np.uint8),
        "centerline_nms_method": np.asarray(CENTERLINE_NMS_METHOD),
        "centerline_threshold": np.asarray(CENTERLINE_THRESHOLD, dtype=np.float64),
        "measurability_threshold": np.asarray(MEASURABILITY_THRESHOLD, dtype=np.float64),
        "max_supported_diameter_px": np.asarray(histograms.MAX_SUPPORTED_DIAMETER_PX),
        "diameter_domain_policy": np.asarray("finite 0 < d <= 250 px; discard outside domain; no upper clipping"),
    }
    if SAVE_EMBEDDING_IN_NPZ:
        arrays["embedding"] = pred.embedding.astype(np.float16)
    np.savez_compressed(path, **arrays)
    return path


def write_dict_rows(path: str, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_settings() -> None:
    for name, value in (("MEASURABILITY_THRESHOLD", MEASURABILITY_THRESHOLD),
                        ("CENTERLINE_THRESHOLD", CENTERLINE_THRESHOLD)):
        if not np.isfinite(value) or not 0 <= float(value) <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if MAX_ITEMS is not None and (int(MAX_ITEMS) != MAX_ITEMS or MAX_ITEMS <= 0):
        raise ValueError("MAX_ITEMS must be a positive integer or None")
    styles = {"bar", "bar_outline", "step", "step_filled", "line"}
    if not HISTOGRAM_STYLE_VARIANTS or any(s not in styles for s in HISTOGRAM_STYLE_VARIANTS):
        raise ValueError(f"Choose histogram styles from {sorted(styles)}")
    if APPLY_GAM_CORRECTION and not np.isclose(MEASURABILITY_THRESHOLD, 0.999, rtol=0, atol=1e-12):
        raise ValueError(
            "GAM requires MEASURABILITY_THRESHOLD=0.999; disable GAM for a different threshold")
    if APPLY_GAM_CORRECTION and (not any(np.isclose(CENTERLINE_THRESHOLD, value, rtol=0, atol=1e-12)
                                         for value in GAM_ALLOWED_CENTERLINE_THRESHOLDS) or
                                 CENTERLINE_NMS_METHOD != "raster_priority_topology_v1" or
                                 CENTERLINE_NMS_RADIUS_PX != 1.0 or CENTERLINE_NMS_SECOND_RADIUS_PX != 2.0 or
                                 CENTERLINE_NMS_SMOOTH_SIGMA_PX != 0.0 or CENTERLINE_NMS_TIE_EPS != 1e-7):
        raise ValueError(
            "GAM requires CENTERLINE_THRESHOLD=0.90 (or legacy 0.30) and the original advanced NMS settings; "
            "disable GAM for a different NMS policy")
    grid = (DIAMETER_HIST_BIN_WIDTH_PX, DIAMETER_HIST_XMIN_PX, DIAMETER_HIST_XMAX_PX,
            ORIENTATION_HIST_BIN_WIDTH_DEG, ORIENTATION_HIST_XMIN_DEG, ORIENTATION_HIST_XMAX_DEG)
    if grid != (1.0, 0.0, 250.0, 1.0, 0.0, 180.0) or HISTOGRAM_SUPPORT_MODE != "centerline_nms":
        raise ValueError(
            "The histogram grid is fixed: NMS, 0–250 px / 1 px, 0–180 deg / 1 deg")


def prepare_outputs() -> None:
    ensure_dir(OUT_ROOT)
    if SAVE_PREDICTION_NPZ:
        ensure_dir(OUT_PREDICTIONS)
    for name, enabled in (("diameter", PREVIEW_DIAMETER), ("orientation", PREVIEW_ORIENTATION),
                          ("measurability", PREVIEW_MEASURABILITY), ("centerline", PREVIEW_CENTERLINE)):
        if enabled:
            if SAVE_HEAD_MAPS:
                ensure_dir(globals()["OUT_"+name.upper()])
            if SAVE_SEPARATE_OVERLAY_IMAGES:
                ensure_dir(globals()["OUT_OVERLAY_"+name.upper()])
            if SAVE_MEASURABLE_HEAD_OVERLAYS:
                ensure_dir(globals()["OUT_MEASURABLE_OVERLAY_"+name.upper()])


def save_config(gam_bundle=None) -> None:
    config = {
        "root": str(ROOT), "images": str(ROOT), "checkpoint": str(CKPT_PATH),
        "output_root": str(OUT_ROOT), "inference_script_version": "FibreMorphNet_v1.1",
        "input_requires_gt": False, "device": DEVICE, "use_amp": bool(USE_AMP),
        "amp_dtype": AMP_DTYPE, "inference_mode": "full_image", "pad_to_multiple": PAD_TO_MULTIPLE,
        "training_script_version": trainNN.SCRIPT_VERSION, "model_variant": trainNN.MODEL_VARIANT,
        "measurability_threshold": MEASURABILITY_THRESHOLD, "centerline_threshold": CENTERLINE_THRESHOLD,
        "diameter_prediction_clipping_px": None,
        "diameter_domain_policy": "discard d > 250 px; never reassign to 250 px",
        "diameter_exclusion_report": ["diameter_exclusion_report.csv", "diameter_exclusion_report.txt"],
        "diameter_exclusion_length": "observed projected NMS length before GAM, in image pixels",
        "centerline_nms": {"method": CENTERLINE_NMS_METHOD, "radius_px": CENTERLINE_NMS_RADIUS_PX,
                           "second_radius_px": CENTERLINE_NMS_SECOND_RADIUS_PX,
                           "smooth_sigma_px": CENTERLINE_NMS_SMOOTH_SIGMA_PX, "tie_eps": CENTERLINE_NMS_TIE_EPS},
        "save_prediction_npz": SAVE_PREDICTION_NPZ, "save_embedding_in_npz": SAVE_EMBEDDING_IN_NPZ,
        "previews": {"head_montages": SAVE_HEAD_MAPS, "full_overlays": SAVE_SEPARATE_OVERLAY_IMAGES,
                     "measurable_head_overlays": SAVE_MEASURABLE_HEAD_OVERLAYS, "diameter": PREVIEW_DIAMETER,
                     "orientation": PREVIEW_ORIENTATION, "measurability": PREVIEW_MEASURABILITY,
                     "centerline": PREVIEW_CENTERLINE, "histograms": SAVE_HISTOGRAM_PREVIEWS,
                     "GAM_diagnostics": SAVE_GAM_DIAGNOSTIC_PREVIEWS},
        "save_histogram_csv": SAVE_HISTOGRAM_CSV, "save_histogram_npz": SAVE_HISTOGRAM_NPZ,
        "save_unit_nms_histograms": SAVE_UNIT_NMS_HISTOGRAMS,
        "save_per_image_histograms": SAVE_PER_IMAGE_HISTOGRAMS,
        "histogram_support_mode": "centerline_nms", "histogram_smoothing": None,
        "diameter_histogram": {"bin_width_px": 1.0, "x_min_px": 0.0, "x_max_px": 250.0},
        "orientation_histogram": {"bin_width_deg": 1.0, "x_min_deg": 0.0, "x_max_deg": 180.0},
        "ordinary_NMS_diameter_weights": "unit per exported NMS pixel",
        "geometric_conversion_applied_times": 1,
        "orientation_histogram_weights": "observed geometric projected length; no GAM reweighting",
        "GAM_enabled": APPLY_GAM_CORRECTION,
        "GAM_model_sha256": gam_bundle["model_sha256"] if gam_bundle is not None else None,
        "GAM_model_path": str(gam_bundle["model_path"]) if gam_bundle is not None else None,
        "GAM_model_storage_format": gam_bundle["manifest"]["storage_format"] if gam_bundle is not None else None,
        "GAM_correction_mode": "geometry_once_then_fitted_GAM_diameter_only",
        "GAM_pooled_application": "sum raw joint NMS counts across all images, then apply once",
        "histogram_style_variants": HISTOGRAM_STYLE_VARIANTS,
        "histogram_colour": HISTOGRAM_COLOUR,
    }
    Path(OUT_CONFIG).write_text(json.dumps(
        config, indent=2, ensure_ascii=False), encoding="utf-8")


def load_cached_prediction(path: Path, *, include_embedding=False) -> Prediction:
    """Restore scalar maps without re-running inference; read embeddings only if needed."""
    with np.load(path, allow_pickle=False) as arrays:
        return Prediction(**{name: arrays[name] for name in (
            'diameter_px', 'orientation_x', 'orientation_y', 'measurability',
            'centerline_prob', 'centerline_nms')},
            embedding=arrays['embedding'] if include_embedding else np.empty((0,), dtype=np.float16))


def process_image(image_path: str, image_u8: np.ndarray, model, gam_bundle=None, *,
                  diameter_samples_path: Path | None = None,
                  prediction_cache_path: Path | None = None) -> tuple[dict, dict, dict]:
    """Run the same per-image inference and exports for CLI and GUI callers."""
    base = basename_no_ext(image_path)
    pred = infer(model, image_u8)
    if prediction_cache_path is not None:
        # Private, temporary GUI cache; embeddings use exactly the precision of
        # the established public prediction export. Scalar maps remain unchanged.
        np.savez_compressed(prediction_cache_path,
            **{name: getattr(pred, name) for name in (
                'diameter_px', 'orientation_x', 'orientation_y', 'measurability',
                'centerline_prob', 'centerline_nms')},
            embedding=pred.embedding.astype(np.float16))
    if SAVE_HEAD_MAPS or SAVE_SEPARATE_OVERLAY_IMAGES or SAVE_MEASURABLE_HEAD_OVERLAYS:
        for enabled, save in ((PREVIEW_DIAMETER, save_diameter_figure),
                              (PREVIEW_ORIENTATION, save_orientation_figure),
                              (PREVIEW_MEASURABILITY, save_measurability_figure),
                              (PREVIEW_CENTERLINE, save_centerline_head)):
            if enabled:
                save(base, image_u8, pred)
    observable = histograms.extract_observables(
        prediction_maps(pred), MEASURABILITY_THRESHOLD,
        include_diameter_samples=diameter_samples_path is not None)
    if diameter_samples_path is not None:
        d, theta_bin, theta, x, y = observable.pop("_diameter_samples")
        np.savez(diameter_samples_path, diameter_px=d, orientation_bin=theta_bin,
                 orientation_deg=theta, x_px=x, y_px=y)
    observable["base"] = base
    result = None
    if SAVE_PER_IMAGE_HISTOGRAMS:
        result = histograms.make_result(observable["Hmeas_nms_count_1px_1deg"],
                                        histograms.pool_observables([observable]), gam_bundle=gam_bundle)
        save_result(Path(OUT_HISTOGRAMS) / "per_image" / base, result)
    prediction_path = save_prediction_npz(base, pred) if SAVE_PREDICTION_NPZ else ""
    summary = compute_prediction_summary(base, pred)
    summary.update({key: value for key, value in observable.items() if key != "Hmeas_nms_count_1px_1deg"})
    summary["individual_GAM_status"] = result["gam_status"] if result is not None else "not_requested"
    manifest = {"base": base, "image_path": str(Path(image_path).resolve()),
                "prediction_npz_path": str(Path(prediction_path).resolve()) if prediction_path else "",
                "height_px": image_u8.shape[0], "width_px": image_u8.shape[1]}
    return observable, summary, manifest


def main() -> None:
    validate_settings()
    validate_training_contract()
    configure_output_paths()
    image_paths = list_image_paths()
    if MAX_ITEMS is not None:
        image_paths = image_paths[:int(MAX_ITEMS)]
    if not image_paths:
        raise RuntimeError(
            f"No SEM image files found in {ROOT}; set ROOT in USER SETTINGS")
    names = [basename_no_ext(p).casefold() for p in image_paths]
    if len(names) != len(set(names)):
        raise ValueError(
            "Input image basenames must be unique, including across file extensions")
    if not Path(CKPT_PATH).is_file():
        raise FileNotFoundError(
            f"Neural-network weights are missing; check CKPT_PATH: {CKPT_PATH}")
    gam_bundle = None
    if APPLY_GAM_CORRECTION:
        from .fibre_morphnet_gam_engine import load_frozen_retention_bundle
        gam_bundle = load_frozen_retention_bundle()
    model = load_model(str(CKPT_PATH))
    prepare_outputs()
    save_config(gam_bundle)
    print("Images:", ROOT)
    print("Weights:", CKPT_PATH)
    print("Output:", OUT_ROOT)
    print("Device:", DEVICE)
    print("GAM diameter correction:", "ON" if APPLY_GAM_CORRECTION else "OFF")
    print(
        f"NMS thresholds: CL >= {CENTERLINE_THRESHOLD:g}; measurability >= {MEASURABILITY_THRESHOLD:g}")
    print("Histogram bins: diameter 0–250 px / 1 px; axial orientation 0–180 deg / 1 deg")
    print("Diameter decoder: no upper clipping; discard d > 250 px from analysis")
    accumulator = histograms.HistogramAccumulator()
    summary_rows, manifest_rows = [], []
    for index, image_path in enumerate(tqdm(image_paths, desc="FibreMorphNet v1.1"), start=1):
        image_u8 = load_gray_u8(image_path)
        observable, summary, manifest = process_image(image_path, image_u8, model, gam_bundle)
        accumulator.add(observable)
        summary_rows.append(summary)
        manifest_rows.append(manifest)
        base = observable["base"]
        share = observable["excluded_NMS_diameter_gt_250_projected_length_percent"]
        share_text = f"{share:.4f}%" if np.isfinite(share) else "n/a"
        print(f"[{index}/{len(image_paths)}] {base}: NMS={observable['saved_nms_count']}, "
              f"histogram NMS={observable['gam_input_nms_count']}, "
              f"excluded >250 px={observable['excluded_NMS_diameter_gt_250']} "
              f"({observable['excluded_NMS_diameter_gt_250_projected_length_px']:.4f} px projected length; {share_text})")
    pooled = histograms.make_result(
        accumulator.joint_count, accumulator.context(), gam_bundle=gam_bundle)
    save_result(Path(OUT_HISTOGRAMS) / "pooled", pooled)
    histograms.save_diameter_exclusion_report(Path(OUT_ROOT), accumulator.rows)
    write_dict_rows(OUT_SUMMARY, summary_rows)
    write_dict_rows(OUT_MANIFEST, manifest_rows)
    print("DONE:", OUT_ROOT)
    print("Pooled GAM:", pooled["gam_status"])
    context = pooled["context"]
    share = context["excluded_NMS_diameter_gt_250_projected_length_percent"]
    share_text = f"{share:.4f}%" if np.isfinite(share) else "n/a"
    print(f"Pooled excluded d > 250 px: {context['excluded_NMS_diameter_gt_250']} NMS pixels; "
          f"{context['excluded_NMS_diameter_gt_250_projected_length_px']:.4f} px projected length ({share_text})")
    if pooled["gam_status"] == "no_supported_nms":
        print("No supported NMS pixels: exported empty histograms; no GAM correction can be calculated.")


if __name__ == "__main__":
    main()
