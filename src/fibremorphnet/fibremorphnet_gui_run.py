"""Run and export a reviewed batch with the FibreMorphNet v1.1 inference engine."""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Callable

from PIL import Image

from .fibremorphnet_display_histogram import DisplaySettings

HERE = Path(__file__).resolve().parent
HEADS = ("diameter", "orientation", "measurability", "centerline")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
GIB = 1024**3
AUTO_MIN_CUDA_BYTES = 3 * GIB

# User-facing export switches are evaluated when Save results is clicked.
EXPORT_OPTIONS = (
    ("SAVE_HISTOGRAM_PREVIEWS", "Histogram plots (PNG)", True),
    ("SAVE_HISTOGRAM_SVG", "Histogram plots (editable SVG)", False),
    ("SAVE_HISTOGRAM_CSV", "Histogram tables (CSV)", True),
    ("SAVE_NATIVE_HISTOGRAM_CSV", "Native 1 px / 1 degree tables (CSV)", False),
    ("SAVE_NATIVE_HISTOGRAM_PLOTS", "Additional native histogram plots", False),
    ("SAVE_HISTOGRAM_NPZ", "Native and user-selected histogram arrays (NPZ)", False),
    ("SAVE_DIAMETER_SAMPLES", "Raw diameter and orientation measurements + weights (CSV)", False),
    ("SAVE_PER_IMAGE_HISTOGRAMS", "Also export histograms and statistics for individual images", False),
    ("SAVE_UNIT_NMS_HISTOGRAMS", "Additional NMS point-count distribution", False),
    ("SAVE_GAM_DIAGNOSTIC_PREVIEWS", "GAM retention-factor plot", False),
    ("SAVE_MEASURABLE_HEAD_OVERLAYS", "Measurable-region overlays (PNG)", True),
    ("SAVE_HEAD_MAPS", "Full prediction-map montages (PNG)", False),
    ("SAVE_SEPARATE_OVERLAY_IMAGES", "Full prediction-map overlays (PNG)", False),
    ("SAVE_PREDICTION_NPZ", "Full prediction maps (NPZ)", False),
    ("SAVE_EMBEDDING_IN_NPZ", "Include embeddings in prediction NPZ", False),
)
REVIEW_EXPORTS = {key: key == "SAVE_MEASURABLE_HEAD_OVERLAYS" for key, _, _ in EXPORT_OPTIONS}


def export_choices(options=None):
    options = options or {}
    result = {key: bool(options.get(key, default)) for key, _, default in EXPORT_OPTIONS}
    result['SAVE_EMBEDDING_IN_NPZ'] &= result['SAVE_PREDICTION_NPZ']
    if not (result['SAVE_HISTOGRAM_PREVIEWS'] or result['SAVE_HISTOGRAM_SVG']):
        if result['SAVE_NATIVE_HISTOGRAM_PLOTS'] or result['SAVE_GAM_DIAGNOSTIC_PREVIEWS']:
            raise ValueError('Choose PNG or SVG to export native or GAM diagnostic plots.')
    if result['SAVE_UNIT_NMS_HISTOGRAMS'] and not any(result[k] for k in (
        'SAVE_HISTOGRAM_PREVIEWS', 'SAVE_HISTOGRAM_SVG', 'SAVE_NATIVE_HISTOGRAM_CSV', 'SAVE_HISTOGRAM_NPZ')):
        raise ValueError('Choose a plot format, native CSV or NPZ for the NMS point-count distribution.')
    return result



def list_input_images(folder: Path) -> list[Path]:
    return sorted(
        (path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()),
        key=str,
    )


def auto_cpu_reason(cuda) -> str:
    """Explain an Auto-mode CPU selection given an available CUDA device."""
    try:
        free, total = cuda.mem_get_info()
        # PyTorch's unused cache is available to this process even when absent from global free memory.
        cached = max(0, cuda.memory_reserved() - cuda.memory_allocated())
    except (RuntimeError, OSError):
        return "Available CUDA memory could not be checked."
    available = min(total, free + cached)
    if available < AUTO_MIN_CUDA_BYTES:
        return f"{available / GIB:.2f} GiB GPU memory available. Auto requires {AUTO_MIN_CUDA_BYTES / GIB:g} GiB."
    return ""


@dataclass(frozen=True)
class Settings:
    source: Path
    checkpoint: Path
    measurability: float = 0.999
    centerline: float = 0.90
    gam: bool = True
    device: str = "auto"
    precision: str = "auto"
    max_items: int | None = None
    exports: dict[str, bool] = field(
        default_factory=lambda: {key: default for key, _, default in EXPORT_OPTIONS}
    )


@dataclass
class ImageResult:
    path: Path
    work: Path
    state: str = "unprocessed"
    error: str = ""
    summary: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    observables: dict = field(default_factory=dict)

    def preview(self, head: str) -> Path:
        if head == "original":
            return self.work / "original.png"
        return (self.work / "measurable_head_overlays" / head
                / f"{self.path.stem}_{head}_measurable_overlay.png")


class InferenceRun:
    """Owned by one worker at a time. Review reads the results after analysis."""

    def __init__(self, settings: Settings, *, image_paths: tuple[Path, ...] | None = None):
        # Keep the application responsive while importing PyTorch.
        from . import FibreMorphNet_inference_v1 as engine
        from .fibre_morphnet_gam_engine import load_frozen_retention_bundle

        self.engine = engine
        self.settings = settings
        self.gam = None
        self.cuda_oom_fallback = False
        self.initial_device = settings.device
        self.auto_cpu_reason = ""
        if settings.device == "auto":
            cuda = engine.torch.cuda
            if cuda.is_available():
                self.auto_cpu_reason = auto_cpu_reason(cuda)
                self.initial_device = "cpu" if self.auto_cpu_reason else "cuda"
            else:
                self.initial_device = "cpu"
        self._pooled_cache = None
        self.configure()
        engine.validate_settings()
        engine.validate_training_contract()
        if not settings.source.is_dir():
            raise ValueError(f"Image folder not found ({settings.source}).")
        paths = list_input_images(settings.source) if image_paths is None else image_paths
        paths = paths[:settings.max_items]
        if not paths:
            raise ValueError("No PNG, JPG, JPEG, TIF, TIFF or BMP files found in the selected folder.")
        if len({path.stem.casefold() for path in paths}) != len(paths):
            raise ValueError("Image basenames must be unique, even across different extensions.")
        if not settings.checkpoint.is_file():
            raise FileNotFoundError(f"Model weights not found ({settings.checkpoint}).")
        if settings.gam:
            self.gam = load_frozen_retention_bundle()

        self.cache = tempfile.TemporaryDirectory(prefix="FibreMorphNet_")
        self.work = Path(self.cache.name)
        self.images = [ImageResult(path, self.work / f"image_{i:05d}")
                       for i, path in enumerate(paths)]

    def configure(self, exports=None):
        engine = self.engine
        settings = self.settings
        engine.ROOT = settings.source
        engine.CKPT_PATH = settings.checkpoint
        engine.MEASURABILITY_THRESHOLD = settings.measurability
        engine.CENTERLINE_THRESHOLD = settings.centerline
        engine.APPLY_GAM_CORRECTION = settings.gam
        engine.MAX_ITEMS = settings.max_items
        engine.DEVICE = "cpu" if self.cuda_oom_fallback else self.initial_device
        if engine.DEVICE == "cuda" and not engine.torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch installation. Select CPU or Auto.")
        precision = settings.precision
        if precision == "auto":
            precision = "bf16" if engine.DEVICE == "cuda" and engine.torch.cuda.is_bf16_supported() else "fp32"
        if engine.DEVICE == "cuda" and precision == "bf16" and not engine.torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support BF16. Select Auto, FP16 or FP32.")
        engine.USE_AMP = engine.DEVICE == "cuda" and precision != "fp32"
        engine.AMP_DTYPE = precision if engine.USE_AMP else "bf16"
        for key, value in export_choices(settings.exports if exports is None else exports).items():
            setattr(engine, key, value)
        (engine.PREVIEW_DIAMETER, engine.PREVIEW_ORIENTATION,
         engine.PREVIEW_MEASURABILITY, engine.PREVIEW_CENTERLINE) = (True,) * 4

    def analyse(self, notify: Callable, stop: Event):
        engine = self.engine
        total = len(self.images)
        if stop.is_set():
            return
        self.configure(REVIEW_EXPORTS)
        try:
            status = f"Loading weights · {engine.DEVICE.upper()}"
            if self.auto_cpu_reason:
                status += f" · {self.auto_cpu_reason}"
            notify(0, total, status)
            try:
                model = engine.load_model(str(self.settings.checkpoint))
            except RuntimeError as exc:
                if not self._is_cuda_oom(exc):
                    raise
                model = None
            if model is None:
                if stop.is_set():
                    return
                model = self._load_cpu_model(notify, 0)

            for index, record in enumerate(self.images):
                if stop.is_set():
                    break
                notify(index, total, f"{index + 1}/{total} · {record.path.name} · {engine.DEVICE.upper()}")
                if self._analyse_image(record, model):
                    del model
                    if stop.is_set():
                        break
                    try:
                        model = self._load_cpu_model(notify, index)
                    except Exception as exc:
                        record.state = "failed"
                        record.error = f"Could not start CPU fallback: {exc}"
                        break
                    notify(index, total, f"Retrying on CPU · {record.path.name}")
                    self._analyse_image(record, model)
        finally:
            self.configure()

    def _is_cuda_oom(self, exc):
        if self.engine.DEVICE != "cuda":
            return False
        if isinstance(exc, self.engine.torch.cuda.OutOfMemoryError):
            return True
        return isinstance(exc, RuntimeError) and any(
            message in str(exc).lower()
            for message in ("cuda out of memory", "cuda error: out of memory")
        )

    def _load_cpu_model(self, notify, done):
        self.cuda_oom_fallback = True
        notify(done, len(self.images), "CUDA out of memory · switching to CPU for the remaining images")
        # The failed call and its traceback have unwound before releasing the CUDA cache.
        try:
            self.engine.torch.cuda.empty_cache()
        except RuntimeError as exc:
            print(f"Could not release unused CUDA memory: {exc}")
        self.configure(REVIEW_EXPORTS)
        return self.engine.load_model(str(self.settings.checkpoint))

    def _analyse_image(self, record, model):
        """Process one image and signal when it needs a CPU retry after CUDA OOM."""
        engine = self.engine
        try:
            engine.OUT_ROOT = record.work
            engine.configure_output_paths()
            engine.prepare_outputs()
            gray = engine.load_gray_u8(str(record.path))
            observables, summary, manifest = engine.process_image(
                str(record.path), gray, model, self.gam,
                diameter_samples_path=record.work / "diameter_samples.npz",
                prediction_cache_path=record.work / "prediction_cache.npz",
            )
            Image.fromarray(gray).save(record.preview("original"))
        except Exception as exc:
            shutil.rmtree(record.work, ignore_errors=True)
            if self._is_cuda_oom(exc):
                return True
            record.state = "failed"
            record.error = str(exc) or exc.__class__.__name__
        else:
            manifest["inference_device"] = engine.DEVICE
            manifest["inference_precision"] = engine.AMP_DTYPE if engine.USE_AMP else "fp32"
            record.observables, record.summary, record.manifest = observables, summary, manifest
            record.state = "included"
            record.error = ""
        finally:
            # Close any figure still open after a plotting failure.
            engine.plt.close("all")
        return False

    def close(self):
        self.cache.cleanup()

    def pooled(self, selected: tuple[int, ...]):
        engine = self.engine
        accumulator = engine.histograms.HistogramAccumulator()
        for index in selected:
            record = self.images[index]
            if record.state != "included":
                raise ValueError("Only successfully processed images can be pooled.")
            accumulator.add(record.observables)
        result = engine.histograms.make_result(
            accumulator.joint_count, accumulator.context(), gam_bundle=self.gam
        )
        return result, accumulator.rows

    def preview_pool(self, selected: tuple[int, ...]):
        """Compute GAM once per reviewed selection; retain native and display data."""
        import numpy as np
        from .fibremorphnet_display_histogram import DiameterDistribution

        if self._pooled_cache is not None and self._pooled_cache[0] == selected:
            return self._pooled_cache[1]
        result, rows = self.pooled(selected)
        diameters, angles, theta = [], [], []
        for index in selected:
            with np.load(self.images[index].work / "diameter_samples.npz", allow_pickle=False) as data:
                diameters.append(data["diameter_px"])
                angles.append(data["orientation_bin"])
                theta.append(data["orientation_deg"])
        distribution = DiameterDistribution(np.concatenate(diameters), np.concatenate(angles), result,
                                            orientation_deg=np.concatenate(theta))
        data = (result, rows, distribution)
        self._pooled_cache = (selected, data)
        return data

    def export(self, selected: tuple[int, ...], parent: Path,
               display: DisplaySettings = DisplaySettings(), *, exports=None) -> Path:
        from dataclasses import replace
        import numpy as np
        from .fibremorphnet_display_histogram import (
            DiameterDistribution, export_display, plot_orientation, export_orientation_table,
            export_raw_measurements, statistics_rows, write_statistics_tables,
        )
        choices = export_choices(self.settings.exports if exports is None else exports)
        self.configure(choices)
        engine = self.engine
        result, rows, distribution = self.preview_pool(selected)
        if not distribution.gam_available:
            display = replace(display, gam=False)
        keep = set(selected)
        formats = tuple(suffix for key, suffix in (
            ('SAVE_HISTOGRAM_PREVIEWS', 'png'), ('SAVE_HISTOGRAM_SVG', 'svg')) if choices[key])

        def histogram_outputs(path, native, dist, settings):
            # Native files are optional and never create duplicate statistics CSVs.
            if choices['SAVE_NATIVE_HISTOGRAM_CSV'] or choices['SAVE_HISTOGRAM_NPZ']:
                engine.histograms.save_data(path, native,
                    save_csv=choices['SAVE_NATIVE_HISTOGRAM_CSV'],
                    save_npz=choices['SAVE_HISTOGRAM_NPZ'],
                    include_unit_nms=choices['SAVE_UNIT_NMS_HISTOGRAMS'], save_statistics=False)
                for old_name, new_name in (('diameter_histograms_1px.csv', 'diameter_histogram_1px.csv'),
                                           ('orientation_histograms_1deg.csv', 'orientation_histogram_1deg.csv')):
                    if (path / old_name).exists():
                        (path / old_name).rename(path / new_name)
            if formats and (choices['SAVE_NATIVE_HISTOGRAM_PLOTS'] or
                            choices['SAVE_UNIT_NMS_HISTOGRAMS'] or choices['SAVE_GAM_DIAGNOSTIC_PREVIEWS']):
                engine.save_histogram_previews(path, native, formats=formats,
                    include_native=choices['SAVE_NATIVE_HISTOGRAM_PLOTS'])
            export_display(path, dist, settings, save_png='png' in formats, save_svg='svg' in formats,
                save_csv=choices['SAVE_HISTOGRAM_CSV'], save_npz=choices['SAVE_HISTOGRAM_NPZ'],
                save_statistics=False)
            if formats or choices['SAVE_HISTOGRAM_CSV'] or choices['SAVE_HISTOGRAM_NPZ']:
                orientation = dist.orientation_histogram(settings.orientation_bin_width_deg)
                for suffix in formats:
                    plot_orientation(native, path / f'orientation_histogram.{suffix}',
                                     y_max=settings.orientation_y_max, hist=orientation, plot_type=settings.orientation_plot_type)
                if choices['SAVE_HISTOGRAM_CSV']:
                    export_orientation_table(path / 'orientation_histogram.csv', native, hist=orientation)
                if choices['SAVE_HISTOGRAM_NPZ']:
                    np.savez_compressed(path / 'orientation_histogram.npz',
                        edges_deg=orientation['edges'], probability=orientation['probability'],
                        bin_width_deg=settings.orientation_bin_width_deg,
                        y_max=np.nan if settings.orientation_y_max is None else settings.orientation_y_max,
                        plot_type=settings.orientation_plot_type)

        # Write the entire export beside its destination and publish it by rename.
        with tempfile.TemporaryDirectory(prefix=".FibreMorphNet_", dir=parent) as temp:
            staging = Path(temp) / "results"
            staging.mkdir()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            destination = parent / f"FibreMorphNet_{timestamp}_{Path(temp).name[-8:]}"
            summary_rows, manifest_rows, selection_rows = [], [], []
            stats = statistics_rows(result, display, include_unit_nms=choices['SAVE_UNIT_NMS_HISTOGRAMS'])
            engine.OUT_ROOT = staging
            engine.configure_output_paths()
            engine.prepare_outputs()
            # Review overlays already exist. Never render them a second time.
            engine.SAVE_MEASURABLE_HEAD_OVERLAYS = False
            try:
                for index, record in enumerate(self.images):
                    included = index in keep
                    status = ("excluded" if record.state == "included" and not included else record.state)
                    selection_rows.append({"image_path": str(record.path), "status": status,
                        "included_in_pool": included, "error": record.error})
                    if record.state != "included":
                        continue
                    summary = {**record.summary, "included_in_pool": included}
                    manifest = {**record.manifest, "included_in_pool": included, "prediction_npz_path": ""}
                    base = record.path.stem
                    if choices['SAVE_MEASURABLE_HEAD_OVERLAYS']:
                        shutil.copytree(record.work / 'measurable_head_overlays',
                            staging / 'measurable_head_overlays', dirs_exist_ok=True)
                    if any(choices[k] for k in ('SAVE_HEAD_MAPS', 'SAVE_SEPARATE_OVERLAY_IMAGES', 'SAVE_PREDICTION_NPZ')):
                        pred = engine.load_cached_prediction(record.work / 'prediction_cache.npz',
                            include_embedding=choices['SAVE_EMBEDDING_IN_NPZ'])
                        if choices['SAVE_HEAD_MAPS'] or choices['SAVE_SEPARATE_OVERLAY_IMAGES']:
                            with Image.open(record.preview('original')) as im:
                                gray = np.asarray(im.convert('L'))
                            for save in (engine.save_diameter_figure, engine.save_orientation_figure,
                                         engine.save_measurability_figure, engine.save_centerline_head):
                                save(base, gray, pred)
                        if choices['SAVE_PREDICTION_NPZ']:
                            pred_path = Path(engine.save_prediction_npz(base, pred))
                            manifest['prediction_npz_path'] = str(destination / pred_path.relative_to(staging))
                        del pred
                    if choices['SAVE_PER_IMAGE_HISTOGRAMS']:
                        native = engine.histograms.make_result(record.observables['Hmeas_nms_count_1px_1deg'],
                            engine.histograms.pool_observables([record.observables]), gam_bundle=self.gam)
                        with np.load(record.work / 'diameter_samples.npz', allow_pickle=False) as data:
                            dist = DiameterDistribution(data['diameter_px'], data['orientation_bin'], native,
                                                        orientation_deg=data['orientation_deg'])
                        individual = replace(display, gam=display.gam and dist.gam_available)
                        histogram_outputs(staging / 'histograms' / 'per_image' / base, native, dist, individual)
                        stats.extend(statistics_rows(native, individual, scope='image', source_image=record.path.name,
                            included_in_pool=included, include_unit_nms=choices['SAVE_UNIT_NMS_HISTOGRAMS']))
                        summary['individual_GAM_status'] = native['gam_status']
                    summary_rows.append(summary)
                    manifest_rows.append(manifest)
            finally:
                engine.SAVE_MEASURABLE_HEAD_OVERLAYS = choices['SAVE_MEASURABLE_HEAD_OVERLAYS']
                engine.plt.close('all')

            pooled_path = staging / 'histograms' / 'pooled'
            histogram_outputs(pooled_path, result, distribution, display)
            write_statistics_tables(pooled_path, stats)
            if choices['SAVE_DIAMETER_SAMPLES']:
                export_raw_measurements(pooled_path / 'raw_measurements.csv',
                    ((self.images[i].path.name, self.images[i].work / 'diameter_samples.npz') for i in selected),
                    result, display)
            engine.histograms.save_diameter_exclusion_report(staging, rows)
            engine.write_dict_rows(staging / 'prediction_summary.csv', summary_rows)
            engine.write_dict_rows(staging / 'prediction_manifest.csv', manifest_rows)
            engine.write_dict_rows(staging / 'image_selection.csv', selection_rows)

            engine.OUT_ROOT = staging
            engine.configure_output_paths()
            engine.save_config(self.gam)
            config_path = staging / 'inference_config.json'
            config = json.loads(config_path.read_text(encoding='utf-8'))
            config['output_root'] = str(destination)
            config['GAM_pooled_application'] = 'sum raw joint NMS counts across included images, then apply once'
            config['gui_review'] = {
                'selection_manifest': 'image_selection.csv', 'included_images': len(keep),
                'listed_images': len(self.images), 'pooled_gam_status': result['gam_status'],
                'cuda_oom_fallback': self.cuda_oom_fallback,
                'auto_cpu_reason': self.auto_cpu_reason or None,
                'inference_devices': sorted({row['inference_device'] for row in manifest_rows
                                             if 'inference_device' in row}),
                'display_GAM_enabled': display.gam, 'display_diameter_unit': display.unit,
                'display_pixel_size_nm': display.pixel_size_nm, 'display_y_max': display.y_max,
                'display_orientation_bin_width_deg': display.orientation_bin_width_deg,
                'orientation_plot_type': display.orientation_plot_type,
                'orientation_y_max': display.orientation_y_max,
                'export_options': choices,
                'statistics_tables': {
                    'diameter': 'histograms/pooled/diameter_statistics.csv',
                    'orientation': 'histograms/pooled/orientation_statistics.csv',
                },
                'statistics_scope': 'pooled; optional individual image rows, GAM evaluated separately for each image',
                'raw_measurements_table': ('histograms/pooled/raw_measurements.csv'
                                           if choices['SAVE_DIAMETER_SAMPLES'] else None),
                'raw_measurements_scope': 'included images only; all supported NMS points, pooled weights, independent of display limits',
                'raw_measurements_orientation': 'unrounded axial angle in degrees; orientation_probability uses geometry only, never GAM',
                'raw_measurements_coordinates': 'zero-based image pixel indices, x=column, y=row',
            }
            config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            staging.rename(destination)
        return destination
