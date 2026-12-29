"""NMS histogram construction and pooled frozen-GAM deployment.

The observed histogram uses one count per exported NMS pixel. Its 1-px by
1-degree joint histogram is converted to projected length exactly once for
the fitted GAM. GAM corrects diameter only; orientation is the observed
projected-length marginal. Pooled correction always starts from pooled counts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DIAMETER_EDGES_PX = np.arange(251, dtype=np.float64)
MAX_SUPPORTED_DIAMETER_PX = float(DIAMETER_EDGES_PX[-1])
ORIENTATION_EDGES_DEG = np.arange(181, dtype=np.float64)
THETA_MID_RAD = np.deg2rad(np.arange(180, dtype=np.float64) + 0.5)
GEOMETRIC_LENGTH_FACTOR = 1.0 / np.maximum(
    np.abs(np.cos(THETA_MID_RAD)), np.abs(np.sin(THETA_MID_RAD)))

NMS_LENGTH_FIELDS = (
    "NMS_projected_length_before_diameter_filter_px",
    "retained_NMS_projected_length_px",
    "excluded_NMS_diameter_gt_250_projected_length_px",
    "excluded_NMS_invalid_diameter_projected_length_px",
)


def supported_diameter_mask(diameter_px: np.ndarray) -> np.ndarray:
    d = np.asarray(diameter_px)
    return np.isfinite(d) & (d > 0) & (d <= MAX_SUPPORTED_DIAMETER_PX)


def _exclusion_percentages(row: dict) -> dict:
    count = row["saved_nms_count"]
    length = row["NMS_projected_length_before_diameter_filter_px"]
    return {
        "excluded_NMS_diameter_gt_250_count_percent": (
            100.0 * row["excluded_NMS_diameter_gt_250"] / count if count else np.nan),
        "excluded_NMS_diameter_gt_250_projected_length_percent": (
            100.0 * row["excluded_NMS_diameter_gt_250_projected_length_px"] / length
            if length else np.nan),
    }


def probability(mass: np.ndarray) -> np.ndarray:
    mass = np.asarray(mass, dtype=np.float64)
    if not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError("Histogram masses must be finite and nonnegative")
    total = float(mass.sum())
    return mass / total if total > 0 else np.zeros_like(mass)


def extract_observables(maps: dict, measurability_threshold: float, *,
                        include_diameter_samples: bool = False) -> dict:
    """Extract NMS counts, supported diameters and axial orientations."""
    d = np.asarray(maps["diameter_px"], dtype=np.float64)
    ox = np.asarray(maps["orientation_x"], dtype=np.float64)
    oy = np.asarray(maps["orientation_y"], dtype=np.float64)
    v = np.asarray(maps["measurability"], dtype=np.float64)
    nms = np.asarray(maps["centerline_nms"]) > 0
    if d.ndim != 2 or not (d.shape == ox.shape == oy.shape == v.shape == nms.shape):
        raise ValueError("Prediction maps must have the same two-dimensional shape")
    norm = np.hypot(ox, oy)
    good = np.isfinite(ox) & np.isfinite(oy) & np.isfinite(norm) & (norm > 1e-8)
    c = np.divide(ox, norm, out=np.zeros_like(ox), where=good)
    s = np.divide(oy, norm, out=np.zeros_like(oy), where=good)
    valid_nms = nms & np.isfinite(d) & (d > 0)
    support = nms & supported_diameter_mask(d)
    above_range = valid_nms & (d > MAX_SUPPORTED_DIAMETER_PX)
    invalid_angles = int(np.count_nonzero(support & ~good))
    if invalid_angles:
        raise ValueError(f"{invalid_angles} in-domain NMS pixels have invalid axial orientations")
    theta_all = np.mod(0.5 * np.degrees(np.arctan2(s, c)), 180.0)
    theta = theta_all[support]
    # Use the same 1-degree bin-centre geometry as the histogram and GAM.
    # Invalid orientations have unknown length and are counted separately.
    length = np.zeros_like(d)
    angle_bins = np.minimum(np.floor(theta_all[good]).astype(np.int64), 179)
    length[good] = GEOMETRIC_LENGTH_FACTOR[angle_bins]
    joint = np.histogram2d(d[support], theta,
                          bins=(DIAMETER_EDGES_PX, ORIENTATION_EDGES_DEG))[0]
    reference = np.histogram(d[support], bins=DIAMETER_EDGES_PX)[0]
    if not np.array_equal(joint.sum(axis=1), reference):
        raise RuntimeError("Joint NMS diameter marginal differs from the ordinary NMS histogram")
    count = int(np.count_nonzero(support))
    c2, s2 = c[support], s[support]
    s2_order = float(np.hypot(c2.sum(), s2.sum()) / count) if count else np.nan
    s4_order = float(np.hypot((c2*c2-s2*s2).sum(), (2*c2*s2).sum()) / count) if count else np.nan
    row = {
        "Hmeas_nms_count_1px_1deg": joint,
        "image_area_px2": int(d.size),
        "measurable_area_count": int(np.count_nonzero(np.isfinite(v) & (v >= measurability_threshold))),
        "measurable_cl_count": count,
        "orientation_count": count,
        "S2_measurable": s2_order,
        "S4_measurable": s4_order,
        "saved_nms_count": int(np.count_nonzero(nms)),
        "gam_input_nms_count": count,
        "excluded_NMS_diameter_gt_250": int(np.count_nonzero(above_range)),
        "excluded_NMS_invalid_diameter": int(np.count_nonzero(nms & ~valid_nms)),
        "NMS_invalid_orientation_count": int(np.count_nonzero(nms & ~good)),
        "NMS_projected_length_before_diameter_filter_px": float(length[nms].sum()),
        "retained_NMS_projected_length_px": float(length[support].sum()),
        "excluded_NMS_diameter_gt_250_projected_length_px": float(length[above_range].sum()),
        "excluded_NMS_invalid_diameter_projected_length_px": float(length[nms & ~valid_nms].sum()),
    }
    row.update(_exclusion_percentages(row))
    if include_diameter_samples:
        # Preserve the actual angle, native bin and zero-based image coordinates.
        y, x = np.nonzero(support)
        row["_diameter_samples"] = (d[support],
            np.minimum(np.floor(theta).astype(np.int64), 179).astype(np.uint8),
            theta, x.astype(np.int32), y.astype(np.int32))
    return row


def pool_observables(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No images supplied for histogram pooling")
    area = float(sum(r["image_area_px2"] for r in rows))
    measurable_area = float(sum(r["measurable_area_count"] for r in rows))
    count = float(sum(r["measurable_cl_count"] for r in rows))
    if area <= 0:
        raise ValueError("Pooled image area must be positive")
    weights = np.asarray([r["orientation_count"] for r in rows], dtype=float)
    def average_order(key):
        values = np.asarray([r[key] for r in rows], dtype=float)
        good = np.isfinite(values) & (weights > 0)
        return float(np.average(values[good], weights=weights[good])) if np.any(good) else np.nan
    pooled = {
        "measurable_area_fraction": measurable_area / area,
        "measurable_centerline_density_px_inv": count / area,
        "S2_measurable": average_order("S2_measurable"),
        "S4_measurable": average_order("S4_measurable"),
        "total_measurable_cl_count": int(count),
        "total_image_area_px2": int(area),
        "n_images": len(rows),
        "gam_histogram_weights": "unit_count_per_NMS_pixel",
        "saved_nms_count": sum(r["saved_nms_count"] for r in rows),
        "excluded_NMS_diameter_gt_250": sum(r["excluded_NMS_diameter_gt_250"] for r in rows),
        "excluded_NMS_invalid_diameter": sum(r["excluded_NMS_invalid_diameter"] for r in rows),
        "NMS_invalid_orientation_count": sum(r["NMS_invalid_orientation_count"] for r in rows),
        **{key: float(sum(r[key] for r in rows)) for key in NMS_LENGTH_FIELDS},
    }
    # Pool lengths first; a mean of per-image percentages would be biased.
    pooled.update(_exclusion_percentages(pooled))
    return pooled


@dataclass
class HistogramAccumulator:
    joint_count: np.ndarray = field(default_factory=lambda: np.zeros((250, 180), dtype=np.float64))
    rows: list[dict] = field(default_factory=list)

    def add(self, observables: dict) -> None:
        joint = np.asarray(observables["Hmeas_nms_count_1px_1deg"], dtype=np.float64)
        if joint.shape != self.joint_count.shape:
            raise ValueError("Unexpected joint-histogram shape")
        self.joint_count += joint
        self.rows.append({k: v for k, v in observables.items() if k != "Hmeas_nms_count_1px_1deg"})

    def context(self) -> dict:
        return pool_observables(self.rows)


def make_result(joint_count: np.ndarray, context: dict,
                *, gam_bundle: dict | None = None) -> dict:
    """Compute observed marginals and optionally apply the unmodified GAM engine."""
    counts = np.asarray(joint_count, dtype=np.float64)
    if counts.shape != (250, 180) or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Expected finite nonnegative 250 by 180 NMS counts")
    if not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-9):
        raise ValueError("Input must be unit NMS counts, not preweighted length")
    geometry = counts * GEOMETRIC_LENGTH_FACTOR[None, :]
    result = {
        "joint_count": counts,
        "joint_length": geometry,
        "diameter_count": counts.sum(axis=1),
        "diameter_length": geometry.sum(axis=1),
        "orientation_count": counts.sum(axis=0),
        "orientation_length": geometry.sum(axis=0),
        "context": context,
        "gam_result": None,
        "gam_status": "disabled" if gam_bundle is None else "no_supported_nms",
    }
    if gam_bundle is not None and counts.sum() > 0:
        from .fibre_morphnet_gam_engine import apply_frozen_retention_gam
        gam = apply_frozen_retention_gam(gam_bundle, counts, context, DIAMETER_EDGES_PX)
        if not np.allclose(gam["Hgeometry_joint_d1_t1"], geometry, rtol=0, atol=1e-10):
            raise RuntimeError("Geometric count-to-length conversion differs from the GAM engine")
        result["gam_result"] = gam
        result["gam_status"] = "applied"
    return result


def diameter_statistics(mass: np.ndarray) -> dict:
    """Calculate the bin-centre mean and first-crossing quantiles."""
    values = np.asarray(mass, dtype=np.float64)
    total = float(values.sum())
    if total <= 0:
        return {"total_histogram_weight": 0.0, "mean_px": np.nan,
                "sd_px": np.nan, "median_px": np.nan, "q1_px": np.nan, "q3_px": np.nan, "iqr_px": np.nan,
                "mode_px": np.nan}
    p = probability(values)
    centres = DIAMETER_EDGES_PX[:-1] + 0.5
    cdf = np.cumsum(p)
    def quantile(q):
        return float(centres[min(int(np.searchsorted(cdf, q, side="left")), 249)])
    q1, median, q3 = quantile(0.25), quantile(0.5), quantile(0.75)
    mean = float(np.sum(p * centres))
    return {"total_histogram_weight": total, "mean_px": mean,
            "sd_px": float(np.sqrt(np.sum(p * (centres - mean)**2))),
            "median_px": median, "q1_px": q1, "q3_px": q3, "iqr_px": q3-q1,
            "mode_px": float(centres[int(np.argmax(values))])}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save_diameter_exclusion_report(output_dir: Path, rows: list[dict]) -> None:
    """Always export per-image and pooled exclusions, before any GAM correction."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pooled = pool_observables(rows)
    fields = ("saved_nms_count", "excluded_NMS_diameter_gt_250",
              "excluded_NMS_invalid_diameter", "NMS_invalid_orientation_count",
              *NMS_LENGTH_FIELDS,
              "excluded_NMS_diameter_gt_250_count_percent",
              "excluded_NMS_diameter_gt_250_projected_length_percent")
    records = [{"scope": "per_image", "base": row["base"],
                "retained_NMS_count": row["gam_input_nms_count"],
                **{key: row[key] for key in fields}} for row in rows]
    records.append({"scope": "pooled", "base": "ALL_IMAGES",
                    "retained_NMS_count": pooled["total_measurable_cl_count"],
                    **{key: pooled[key] for key in fields}})
    pd.DataFrame(records).to_csv(output_dir / "diameter_exclusion_report.csv",
        index=False, sep=";", encoding="utf-8-sig", float_format="%.17g")
    lines = [
        "NMS diameter-domain exclusion report",
        "Decoder: no upper clipping. Retained diameter: finite 0 < d <= 250 px.",
        "Excluded diameters are discarded, never reassigned to 250 px.",
        "Length: observed projected NMS length in image pixels, before GAM.",
        "Geometry: 1/max(|cos(theta)|, |sin(theta)|) at 1-degree bin centres.",
        "This is sampled measurable centreline length, not complete 3D fibre length.",
        "Length percentage denominator: all pre-filter NMS pixels with valid orientation.",
        "Invalid orientations have unknown length; their count is reported separately.",
        "Undefined percentages (empty denominator) are reported as n/a.", "",
    ]
    for row in records:
        share = row["excluded_NMS_diameter_gt_250_projected_length_percent"]
        share_text = f"{share:.6f}%" if np.isfinite(share) else "n/a"
        lines.extend([
            f"{row['scope']}: {row['base']}",
            f"  NMS before filter: {row['saved_nms_count']}; retained: {row['retained_NMS_count']}",
            f"  Excluded d > 250 px: {row['excluded_NMS_diameter_gt_250']} NMS pixels; "
            f"{row['excluded_NMS_diameter_gt_250_projected_length_px']:.6f} px ({share_text})",
            f"  Total pre-filter projected length: {row['NMS_projected_length_before_diameter_filter_px']:.6f} px",
            f"  Retained projected length: {row['retained_NMS_projected_length_px']:.6f} px",
            f"  Invalid diameters: {row['excluded_NMS_invalid_diameter']}; "
            f"invalid orientations: {row['NMS_invalid_orientation_count']}", "",
        ])
    (output_dir / "diameter_exclusion_report.txt").write_text("\n".join(lines), encoding="utf-8")


def save_data(output_dir: Path, result: dict, *, save_csv: bool = True,
              save_npz: bool = True, include_unit_nms: bool = False,
              save_statistics: bool = True) -> None:
    """Export histogram data in the selected formats and a JSON manifest."""
    if not (save_csv or save_npz):
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gam = result["gam_result"]
    payload = {
        "diameter_edges_px": DIAMETER_EDGES_PX,
        "orientation_edges_deg": ORIENTATION_EDGES_DEG,
        "Geometry_length_joint_native": result["joint_length"],
        "Geometry_length_diameter_1px_probability": probability(result["diameter_length"]),
        "Observed_length_orientation_1deg_probability": probability(result["orientation_length"]),
        "geometry_applied_times": np.asarray(1, dtype=np.int32),
        "gam_applied": np.asarray(gam is not None, dtype=np.bool_),
        "is_absolute_total_length": np.asarray(False, dtype=np.bool_),
    }
    diameter = {
        "diameter_start_px": DIAMETER_EDGES_PX[:-1],
        "diameter_end_px": DIAMETER_EDGES_PX[1:],
        "diameter_mid_px": DIAMETER_EDGES_PX[:-1] + 0.5,
        "Geometry_length_relative_frequency": probability(result["diameter_length"]),
    }
    stages = [("Observed projected length", result["diameter_length"])]
    if include_unit_nms:
        payload["NMS_count_joint_native"] = result["joint_count"]
        payload["NMS_count_diameter_1px_probability"] = probability(result["diameter_count"])
        diameter["NMS_count_relative_frequency"] = probability(result["diameter_count"])
        stages.insert(0, ("FibreMorphNet NMS", result["diameter_count"]))
    metadata = {
        "gam_status": result["gam_status"], "pooled_observables": result["context"],
        "diameter_domain_px": [0, 250], "diameter_bin_px": 1, "orientation_bin_deg": 1,
        "input": "one count per exported NMS pixel; finite diameter 0 < d <= 250 px",
        "ordinary_NMS_diameter_weights": "unit counts",
        "geometric_conversion": "1/max(abs(cos(theta)), abs(sin(theta))) at 1-degree bin centres, once",
        "diameter_correction_only": True, "orientation_correction_applied": False,
        "corrected_2D_joint_defined": False, "physical_total_3D_length_estimated": False,
        "statistics": "unsmoothed histogram masses at bin centres; population SD; first-crossing quantiles",
        "diameter_decoder_upper_clipping": None,
        "above_domain_policy": "discard d > 250 px; never move to the final bin",
        "exclusion_length": "observed projected NMS length before GAM, in image pixels",
        "export_formats": {"csv": bool(save_csv), "npz": bool(save_npz)},
        "include_unit_nms_histograms": bool(include_unit_nms),
    }
    if gam is not None:
        corrected = np.asarray(gam["Hcorrected_histogram_1px_unscaled"], dtype=float)
        payload["GAM_corrected_diameter_1px_native"] = corrected
        payload["GAM_corrected_diameter_1px_probability"] = probability(corrected)
        payload["model_sha256"] = np.asarray(gam["model_sha256"])
        diameter["GAM_corrected_diameter_relative_frequency"] = probability(corrected)
        stages.append(("GAM-corrected projected length", corrected))
        metadata.update({"model_sha256": gam["model_sha256"],
                         "model_storage_format": gam["model_storage_format"],
                         "original_joblib_sha256": gam["original_joblib_sha256"],
                         "format_version": gam["format_version"],
                         "candidate_id": gam["candidate_id"],
                         "pca_scores": gam["pca_scores"],
                         "GAM_context": gam["pooled_observables"]})
        if save_csv:
            gam["curve_table"].to_csv(output_dir / "GAM_retention_curve_1px.csv",
                index=False, sep=";", encoding="utf-8-sig", float_format="%.17g")
    if save_npz:
        np.savez_compressed(output_dir / "histograms_1px_1deg.npz", **payload)
    if save_csv:
        pd.DataFrame(diameter).to_csv(output_dir / "diameter_histograms_1px.csv",
            index=False, sep=";", encoding="utf-8-sig", float_format="%.17g")
        orientation = {
            "orientation_start_deg": ORIENTATION_EDGES_DEG[:-1],
            "orientation_end_deg": ORIENTATION_EDGES_DEG[1:],
            "orientation_mid_deg": ORIENTATION_EDGES_DEG[:-1] + 0.5,
            "Observed_length_relative_frequency": probability(result["orientation_length"]),
        }
        if include_unit_nms:
            orientation["NMS_count_relative_frequency"] = probability(result["orientation_count"])
        pd.DataFrame(orientation).to_csv(output_dir / "orientation_histograms_1deg.csv", index=False,
                   sep=";", encoding="utf-8-sig", float_format="%.17g")
        if save_statistics:
            pd.DataFrame([{"distribution": name, **diameter_statistics(mass)} for name, mass in stages]).to_csv(
                output_dir / "diameter_distribution_statistics.csv", index=False,
                sep=";", encoding="utf-8-sig", float_format="%.17g")
    (output_dir / "histogram_manifest.json").write_text(
        json.dumps(_json_safe(metadata), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
