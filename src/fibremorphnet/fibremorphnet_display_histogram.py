"""User-selected diameter and orientation bins without changing the frozen native GAM grid.

All coordinates are stored in px. Raw NMS diameters retain subpixel precision.
The base weight is the original 1-degree projected-length factor, multiplied
by the native GAM mass ratio for the diameter class when correction is on.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fibremorphnet_histograms import (
    DIAMETER_EDGES_PX, GEOMETRIC_LENGTH_FACTOR, MAX_SUPPORTED_DIAMETER_PX,
    probability, supported_diameter_mask, diameter_statistics,
)

MAX_BINS = 5000  # Protect the GUI from accidental microscopic bin widths.
UNITS = ('px', 'nm', '\u00b5m')
STAT_KEYS = ('mean', 'sd', 'median', 'q1', 'q3', 'iqr')
ORIENTATION_STAT_KEYS = ('s2', 's4', 'preferred_orientation_deg', 'fourth_order_orientation_deg')
ORIENTATION_STATISTICS_METHOD = 'full native 1-degree projected-length probability histogram; axial Fourier moments at bin centres; no GAM'
STATISTICS_METHOD = 'full native 1px probability histogram; bin-centre mean and population SD; first-crossing quantiles'


def probability_ymax(y_max, peak):
    if y_max is not None:
        if not np.isfinite(y_max) or not 0 < y_max <= 1:
            raise ValueError('Y max must be Auto or a number greater than 0 and at most 1.')
        return float(y_max)
    return min(1.0, max(0.01, 1.12 * float(peak)))


def unit_factor(unit: str, pixel_size_nm: float | None) -> float:
    if unit not in UNITS:
        raise ValueError('Unknown diameter unit.')
    if pixel_size_nm is not None and (not np.isfinite(pixel_size_nm) or pixel_size_nm <= 0
                                      or not np.isfinite(250 * pixel_size_nm)):
        raise ValueError('Pixel size must be a positive, finite value.')
    if unit == 'px':
        return 1.0
    if pixel_size_nm is None:
        raise ValueError('Enter the pixel size before selecting physical units.')
    factor = pixel_size_nm if unit == 'nm' else pixel_size_nm / 1000.0
    if not np.isfinite(factor) or factor <= 0 or 250 * factor <= 0:
        raise ValueError('Pixel size is outside the numerical range.')
    return factor


@dataclass(frozen=True)
class DisplaySettings:
    pixel_size_nm: float | None = None
    unit: str = 'px'
    xmin_px: float = 0.0
    xmax_px: float = 250.0
    bin_width_px: float = 1.0
    overflow: bool = True
    gam: bool = True
    y_max: float | None = None  # None = automatic probability-axis scaling.
    orientation_bin_width_deg: float = 5.0  # Display only, native geometry stays at 1 degree.
    orientation_plot_type: str = 'rose'
    orientation_y_max: float | None = None

    @property
    def factor(self):
        return unit_factor(self.unit, self.pixel_size_nm)

    def edges_px(self):
        self.factor
        probability_ymax(self.y_max, 0)
        orientation_edges(self.orientation_bin_width_deg)
        probability_ymax(self.orientation_y_max, 0)
        if self.orientation_plot_type not in ('rose', 'histogram'):
            raise ValueError('Unknown orientation plot type.')
        lo, hi, width = self.xmin_px, self.xmax_px, self.bin_width_px
        if not np.isfinite([lo, hi, width]).all() or not (0 <= lo < hi <= 250) or width <= 0:
            raise ValueError('Require 0 <= X min < X max <= 250 px and a positive bin width.')
        span = hi - lo
        if width > span and not np.isclose(width, span, rtol=1e-12, atol=0):
            raise ValueError('Bin width cannot exceed X max minus X min.')
        width = min(width, span)  # Allow only round-off at the exact limit.
        n = span / width
        if not np.isfinite(n) or n > MAX_BINS + 1e-10:
            raise ValueError(f'Choose a wider bin: at most {MAX_BINS} bins are supported.')
        # Treat floating-point multiples as exact and permit a shorter last bin.
        nearest = round(n)
        n = nearest if abs(n - nearest) <= 1e-10 else n
        count = max(1, int(np.ceil(n)))
        edges = np.r_[lo + width * np.arange(count, dtype=float), hi]
        if np.any(np.diff(edges) <= 0) or not np.isfinite(edges * self.factor).all() or np.any(np.diff(edges * self.factor) <= 0):
            raise ValueError('Bin width is too small for the selected range and scale.')
        return edges


def orientation_edges(width: float = 1.0):
    """Display edges on the complete axial interval [0, 180] degrees."""
    if not np.isfinite(width) or not 0 < width <= 180:
        raise ValueError('Orientation bin width must be greater than 0 and at most 180 degrees.')
    n = 180.0 / width
    if not np.isfinite(n) or n > MAX_BINS + 1e-10:
        raise ValueError(f'Choose a wider orientation bin: at most {MAX_BINS} bins are supported.')
    nearest = round(n)
    count = max(1, int(np.ceil(nearest if abs(n-nearest) <= 1e-10 else n)))
    edges = np.r_[width * np.arange(count, dtype=float), 180.0]
    if np.any(np.diff(edges) <= 0):
        raise ValueError('Orientation bin width is too small.')
    return edges


def native_orientation_histogram(result, edges=None):
    """Combine whole native 1-degree bins, without changing geometry weights."""
    edges = orientation_edges() if edges is None else edges
    indices = np.rint(edges).astype(np.int64)
    if not np.allclose(edges, indices, rtol=0, atol=1e-10):
        raise ValueError('Non-integer orientation edges require the unrounded angle samples.')
    mass = np.asarray(result['orientation_length'], dtype=float)
    return dict(edges=edges, probability=probability(np.add.reduceat(mass, indices[:-1])))


def diameter_bin_indices(d):
    # np.histogram includes 250 exactly in the final [249, 250] bin.
    return np.minimum(np.floor(d).astype(np.int64), 249)


class DiameterDistribution:
    """One cached, sorted pooled distribution with both cumulative weight sets."""

    def __init__(self, diameters_px, orientation_bins, native_result, *, orientation_deg=None):
        d = np.asarray(diameters_px, dtype=np.float64)
        a = np.asarray(orientation_bins)
        if d.ndim != 1 or a.shape != d.shape or not supported_diameter_mask(d).all():
            raise ValueError('Invalid cached diameter samples.')
        if not np.issubdtype(a.dtype, np.integer) or np.any((a < 0) | (a >= 180)):
            raise ValueError('Invalid cached orientation bins.')
        self._orientation_deg = None
        self._orientation_cdf = None
        if orientation_deg is not None:
            theta = np.asarray(orientation_deg, dtype=np.float64)
            if (theta.shape != d.shape or not np.isfinite(theta).all()
                    or np.any((theta < 0) | (theta > 180))
                    or not np.array_equal(np.minimum(np.floor(theta).astype(np.int64), 179), a)):
                raise ValueError('Invalid cached unrounded orientation samples.')
            self._orientation_deg = theta
        k = diameter_bin_indices(d)
        joint = np.bincount(k * 180 + a.astype(np.int64), minlength=250*180).reshape(250, 180)
        if not np.array_equal(joint, native_result['joint_count']):
            raise RuntimeError('Cached samples do not reproduce the native NMS joint histogram.')
        order = np.argsort(d, kind='stable')
        self.diameters_px = d[order]
        base = GEOMETRIC_LENGTH_FACTOR[a]
        self._cdf = {False: self._cumulative(base[order])}
        self._statistics = {False: self._stats(native_result['diameter_length'])}
        self.native_result = native_result
        self.gam_status = native_result['gam_status']
        gam = native_result['gam_result']
        if gam is not None:
            measured = native_result['diameter_length']
            corrected = np.asarray(gam['Hcorrected_histogram_1px_unscaled'], dtype=float)
            ratio = np.divide(corrected, measured, out=np.zeros_like(corrected), where=measured > 0)
            w = (base * ratio[k])[order]
            self._cdf[True] = self._cumulative(w)
            self._statistics[True] = self._stats(corrected)
        # Enforce the core compatibility contract on every pooled selection.
        for mode, target in [(False, native_result['diameter_length'])] + (
                [(True, gam['Hcorrected_histogram_1px_unscaled'])] if gam is not None else []):
            actual = self.histogram(DisplaySettings(gam=mode))['probability']
            if not np.allclose(actual, probability(target), rtol=1e-8, atol=1e-10):
                raise RuntimeError('Display samples do not reproduce the validated native histogram.')

    @staticmethod
    def _cumulative(w):
        return np.r_[0., np.cumsum(w, dtype=np.float64)]

    @property
    def gam_available(self):
        return True in self._cdf

    @staticmethod
    def _stats(mass):
        # The article's validated statistics use native bin centres, not the
        # user's display bins or unrounded sample values. Share the same code.
        native = diameter_statistics(mass)
        return {k: float(native[k+'_px']) if np.isfinite(native[k+'_px']) else None
                for k in STAT_KEYS}

    def orientation_histogram(self, width_deg=1.0):
        edges = orientation_edges(width_deg)
        # For aligned edges this reproduces the validated 1-degree marginal
        # exactly, including its native geometry factors. Fractional edges
        # split the original bins using actual angles, not assumed uniformity.
        if np.allclose(edges, np.rint(edges), rtol=0, atol=1e-10):
            return native_orientation_histogram(self.native_result, edges)
        if self._orientation_cdf is None:
            if self._orientation_deg is None:
                raise ValueError('Unrounded orientation samples are unavailable; analyse the images again.')
            theta = np.sort(self._orientation_deg)
            bins = np.minimum(np.floor(theta).astype(np.int64), 179)
            cdf = self._cumulative(GEOMETRIC_LENGTH_FACTOR[bins])
            self._orientation_cdf = (theta, cdf)
            self._orientation_deg = None
        theta, cdf = self._orientation_cdf
        positions = np.searchsorted(theta, edges, side='left')
        # Like the native histogram, include a floating-point 180 endpoint.
        positions[-1] = len(theta)
        mass = np.maximum(0., np.diff(cdf[positions]))
        return dict(edges=edges, probability=probability(mass))


    def histogram(self, settings: DisplaySettings):
        edges = settings.edges_px()
        if settings.gam and not self.gam_available:
            raise ValueError('GAM is unavailable for the current selection/settings.')
        cdf = self._cdf[settings.gam]
        total = float(cdf[-1])
        positions = np.searchsorted(self.diameters_px, edges, side='left')
        # Only the full support endpoint is right-inclusive, like np.histogram.
        if edges[-1] == MAX_SUPPORTED_DIAMETER_PX:
            positions[-1] = len(self.diameters_px)
        p = np.maximum(0., np.diff(cdf[positions])) / total if total else np.zeros(len(edges)-1)
        below = float(cdf[positions[0]] / total) if total else 0.
        above = float((total - cdf[positions[-1]]) / total) if total else 0.
        show_overflow = bool(settings.overflow and edges[-1] < MAX_SUPPORTED_DIAMETER_PX)
        visible = float(p.sum() + (above if show_overflow else 0.))
        hidden = below + (0. if show_overflow else above)
        stats = {k: v * settings.factor if v is not None else None
                 for k, v in self._statistics[settings.gam].items()}
        return dict(edges=edges*settings.factor, probability=p,
                    overflow_probability=above, underflow_probability=below,
                    show_overflow=show_overflow, displayed_probability=visible,
                    hidden_probability=hidden, total_weight=total, statistics=stats)


def plot_diameter(hist, settings, path, *, figsize=(8.5, 5), dpi=150):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator
    fig = Figure(figsize=figsize, dpi=dpi, layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    e, p = hist['edges'], hist['probability']
    # The overflow is one categorical bin appended to the ordinary histogram.
    # Its visual width is one regular bin, not the width of the excluded tail.
    # The last ordinary bin can be shorter when the range is not divisible by
    # the requested width. The numeric domain still ends at e[-1].
    plot_edges, plot_p = e, p
    if hist['show_overflow']:
        overflow_width = float(e[1] - e[0])
        plot_edges = np.r_[e, e[-1] + overflow_width]
        plot_p = np.r_[p, hist['overflow_probability']]
    if len(plot_p) <= 100:
        ax.bar(plot_edges[:-1], plot_p, width=np.diff(plot_edges), align='edge',
               color='#0072B2', edgecolor='white', linewidth=.45)
    else:
        ax.stairs(p, e, fill=True, color='#0072B2', linewidth=.6)
        if hist['show_overflow']:
            ax.bar(e[-1], hist['overflow_probability'], width=overflow_width,
                   align='edge', color='#0072B2', edgecolor='white', linewidth=.45)
    peak = float(plot_p.max(initial=0))
    ax.set(xlim=(plot_edges[0], plot_edges[-1]), ylim=(0, probability_ymax(settings.y_max, peak)),
        xlabel=f'Fibre diameter ({settings.unit})', ylabel='Probability')
    locator = MaxNLocator(nbins=7)
    if hist['show_overflow']:
        # Do not put numerical ticks inside the categorical overflow slot.
        # Reserve enough room for its threshold label beside the numeric ticks.
        tail_center = e[-1] + .5 * overflow_width
        span = plot_edges[-1] - e[0]
        ticks = locator.tick_values(e[0], e[-1])
        ticks = [float(t) for t in ticks if e[0] <= t <= e[-1]
                 and tail_center - t >= .10 * span]
        labels = [f'{t:.6g}' for t in ticks]
        labels.append(f'\u2265 {e[-1]:.6g}')
        ax.set_xticks([*ticks, tail_center], labels)
    else:
        ax.xaxis.set_major_locator(locator)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    if settings.y_max is not None and peak > settings.y_max:
        ax.set_ylabel('Probability (Y axis clipped)')
    # Editable text and fully vector bars/axes in SVG; the PNG is unchanged.
    from matplotlib import rc_context
    with rc_context({'svg.fonttype': 'none'}):
        fig.savefig(path, facecolor='white')
    fig.clear()


def orientation_statistics(result):
    """Pooled length-weighted axial moments on the frozen 1-degree grid."""
    mass = np.asarray(result['orientation_length'], dtype=float)
    if mass.sum() <= 0:
        return dict.fromkeys(ORIENTATION_STAT_KEYS)
    p = probability(mass)
    theta = np.deg2rad(np.arange(180, dtype=float) + .5)
    stats = {}
    for order, axis_key in ((2, 'preferred_orientation_deg'), (4, 'fourth_order_orientation_deg')):
        moment = np.dot(p, np.exp(1j * order * theta))
        strength = min(1., float(abs(moment)))
        stats[f's{order}'] = strength
        if strength <= 1e-12:
            stats[axis_key] = None  # phase is undefined at zero resultant
        else:
            period = 360. / order
            angle = float((np.degrees(np.angle(moment)) / order) % period)
            stats[axis_key] = 0. if np.isclose(angle, period, atol=1e-10, rtol=0) else angle
    return stats


def rose_geometry(hist):
    """Mirrored axial sectors, areas proportional to bin mass, even for a short last bin.

    Radial coordinates are sqrt(probability per nominal-width bin). The
    probability ticks are in mass-equivalent units, not square-root units.
    Duplication is graphical only: source probabilities sum to one on 0..180.
    """
    e, p = np.asarray(hist['edges']), np.asarray(hist['probability'])
    widths = np.diff(e)
    nominal = float(widths[0])
    equivalent_mass = p * nominal / widths
    starts = np.deg2rad(np.r_[e[:-1], e[:-1]+180.])
    return starts, np.tile(np.deg2rad(widths), 2), np.sqrt(np.tile(equivalent_mass, 2)), nominal


def plot_orientation(result, path, *, y_max=None, hist=None, plot_type='rose', figsize=(8.5, 5), dpi=150):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    fig = Figure(figsize=figsize, dpi=dpi, layout='constrained')
    FigureCanvasAgg(fig)
    hist = native_orientation_histogram(result) if hist is None else hist
    e, p = hist['edges'], hist['probability']
    if plot_type == 'rose':
        ax = fig.subplots(subplot_kw={'projection': 'polar'})
        starts, widths, radii, nominal = rose_geometry(hist)
        peak = float(np.max(radii, initial=0)**2)
        # Equal sector areas represent equal probabilities. A short last bin
        # is area-adjusted; auto scale may exceed 1 in equivalent-mass units.
        rmax = probability_ymax(y_max, peak) if y_max is not None or peak <= 1 else 1.12*peak
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(-1)  # positive y points down in the SEM image
        ax.bar(starts, radii, width=widths, align='edge', color='#0072B2',
               edgecolor='white' if len(p)<=100 else '#0072B2',
               linewidth=.45 if len(p)<=100 else 0, zorder=1)
        ax.set_ylim(0, np.sqrt(rmax))
        ax.set_thetagrids(np.arange(0,360,45))
        ticks = MaxNLocator(nbins=4).tick_values(0, rmax)
        ticks = ticks[(ticks > 0) & (ticks <= rmax)]
        ax.set_yticks(np.sqrt(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda r, _: f'{r*r:.3g}'))
        ax.set_rlabel_position(22.5)
        # Matplotlib draws ticks as part of the Axis artist; raising just the
        # tick labels is insufficient if the entire Axis is behind the bars.
        ax.set_axisbelow(False)
        ax.grid(color='#AAB4BF', alpha=.65, linewidth=.7)
        for tick_label in ax.get_yticklabels():
            tick_label.set_zorder(10)
            tick_label.set_color('#222222')
            # A compact, translucent backing keeps the radial values legible
            # over blue sectors, while retaining editable SVG text (unlike
            # text-outline path effects, which convert glyphs to paths).
            tick_label.set_bbox(dict(boxstyle='round,pad=0.12',
                                     facecolor='white', edgecolor='none', alpha=.88))
        label = 'Probability (area scale)' if np.allclose(np.diff(e), nominal) else f'Probability per {nominal:g}° (area scale)'
        if y_max is not None and peak > y_max:
            label += ' — clipped'
        ax.set_xlabel(label, labelpad=12)
    elif plot_type == 'histogram':
        ax = fig.subplots()
        peak = float(p.max(initial=0))
        if len(p) <= 100:
            ax.bar(e[:-1], p, width=np.diff(e), align='edge',
                   color='#0072B2', edgecolor='white', linewidth=.45)
        else:
            ax.stairs(p, e, fill=True, color='#0072B2', linewidth=.6)
        ax.set(xlim=(0, 180), ylim=(0, probability_ymax(y_max, peak)), xlabel='Axial fibre orientation (deg)', ylabel='Probability')
        if y_max is not None and peak > y_max:
            ax.set_ylabel('Probability (Y axis clipped)')
        ax.grid(axis='y', alpha=.2)
    else:
        raise ValueError('Unknown orientation plot type.')
    from matplotlib import rc_context
    with rc_context({'svg.fonttype': 'none'}):
        fig.savefig(path, facecolor='white')
    fig.clear()


def statistics_rows(result, settings: DisplaySettings, *, scope='pooled',
                    source_image='', included_in_pool=True, include_unit_nms=False):
    """Only the active diameter distribution, in px and selected unit, plus orientation once."""
    gam = bool(settings.gam and result['gam_result'] is not None)
    name = 'GAM-corrected projected length' if gam else 'Observed projected length'
    mass = result['gam_result']['Hcorrected_histogram_1px_unscaled'] if gam else result['diameter_length']
    native = diameter_statistics(mass)
    common = dict(scope=scope, source_image=source_image, included_in_pool=included_in_pool,
                  pixel_size_nm=settings.pixel_size_nm, gam_status=result['gam_status'])
    units = ['px'] if settings.unit == 'px' else ['px', settings.unit]
    rows = []
    for unit in units:
        factor = unit_factor(unit, settings.pixel_size_nm)
        row = dict(**common, measurement='diameter', distribution=name, unit=unit,
                   gam_corrected=gam, statistics_method=STATISTICS_METHOD)
        row.update({k: native[k+'_px'] * factor for k in STAT_KEYS})
        rows.append(row)
    rows.append(dict(**common, measurement='orientation', distribution='Observed projected length',
                     unit='deg', gam_corrected=False, statistics_method=ORIENTATION_STATISTICS_METHOD,
                     **orientation_statistics(result)))
    return rows


def write_statistics_tables(path: Path, rows):
    """Export separate diameter and orientation statistics without mixed columns."""
    path.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    for measurement in ('diameter', 'orientation'):
        table = pd.DataFrame([row for row in rows if row['measurement'] == measurement])
        table.to_csv(path / f'{measurement}_statistics.csv', index=False, sep=';',
                     encoding='utf-8-sig', float_format='%.17g')


def export_orientation_table(path: Path, result, *, hist=None):
    hist = native_orientation_histogram(result) if hist is None else hist
    edges = hist['edges']
    pd.DataFrame({'start_deg': edges[:-1], 'end_deg': edges[1:],
                  'probability': hist['probability']}).to_csv(
        path, index=False, sep=';', encoding='utf-8-sig', float_format='%.17g')


def export_raw_measurements(path: Path, samples, result, settings: DisplaySettings, *, chunk_size=100_000):
    """One row per supported NMS point in the reviewed pool; no display-range filtering.

    samples is an iterable of (image identifier, native sample NPZ path). Both
    geometry and pooled GAM weights reproduce the native diameter histogram exactly.
    Axial orientation uses observed geometry weights only, never GAM.
    No artificial GAM weight is returned if the model was unavailable.
    """
    observed = np.asarray(result['diameter_length'], dtype=float)
    observed_total = float(observed.sum())
    gam = result['gam_result']
    ratio, corrected_total = None, 0.
    if gam is not None:
        corrected = np.asarray(gam['Hcorrected_histogram_1px_unscaled'], dtype=float)
        ratio = np.divide(corrected, observed, out=np.zeros_like(corrected), where=observed > 0)
        corrected_total = float(corrected.sum())
    if settings.gam and ratio is None:
        raise ValueError('GAM is unavailable for individual sample export.')
    physical_column = {'nm': 'diameter_nm', '\u00b5m': 'diameter_um'}.get(settings.unit)
    columns = ['source_image', 'sample_index', 'x_px', 'y_px', 'diameter_px']
    if physical_column:
        columns.append(physical_column)
    columns += ['native_diameter_bin_start_px', 'orientation_deg', 'orientation_bin_start_deg',
                'geometry_weight', 'orientation_probability', 'gam_mass_ratio', 'gam_corrected_weight',
                'observed_probability', 'gam_corrected_probability',
                'active_weight', 'active_probability', 'active_gam']
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        pd.DataFrame(columns=columns).to_csv(out, index=False, sep=';')
        for image, sample_path in samples:
            with np.load(sample_path, allow_pickle=False) as data:
                d, a = data['diameter_px'], data['orientation_bin']
                theta, x, y = data['orientation_deg'], data['x_px'], data['y_px']
            for start in range(0, len(d), chunk_size):
                diameter = np.asarray(d[start:start+chunk_size], dtype=np.float64)
                angle = a[start:start+chunk_size]
                k = diameter_bin_indices(diameter)
                base = GEOMETRIC_LENGTH_FACTOR[angle]
                obs_p = base / observed_total if observed_total else np.zeros_like(base)
                g = ratio[k] if ratio is not None else np.full_like(base, np.nan)
                corr_w = base * g
                corr_p = corr_w / corrected_total if corrected_total else np.full_like(base, np.nan)
                sample_slice = slice(start, start+len(diameter))
                row = dict(source_image=image, sample_index=np.arange(start, start+len(diameter)),
                           x_px=x[sample_slice], y_px=y[sample_slice],
                           diameter_px=diameter, native_diameter_bin_start_px=k,
                           orientation_deg=theta[sample_slice], orientation_bin_start_deg=angle,
                           geometry_weight=base, orientation_probability=obs_p, gam_mass_ratio=g,
                           gam_corrected_weight=corr_w, observed_probability=obs_p,
                           gam_corrected_probability=corr_p,
                           active_weight=corr_w if settings.gam else base,
                           active_probability=corr_p if settings.gam else obs_p,
                           active_gam=settings.gam)
                if physical_column:
                    row[physical_column] = diameter * settings.factor
                pd.DataFrame(row, columns=columns).to_csv(out, index=False, sep=';',
                    header=False, float_format='%.17g')


def export_display(path: Path, distribution: DiameterDistribution, settings: DisplaySettings,
                   *, save_csv=True, save_npz=False, save_png=True, save_svg=False,
                   save_statistics=True):
    path.mkdir(parents=True, exist_ok=True)
    hist = distribution.histogram(settings)
    e, p = hist['edges'], hist['probability']
    for enabled, suffix in ((save_png, 'png'), (save_svg, 'svg')):
        if enabled:
            plot_diameter(hist, settings, path/f'diameter_histogram.{suffix}')
    if save_csv:
        rows = [dict(bin_type='regular', start=e[i], end=e[i+1], probability=x, unit=settings.unit, gam_corrected=settings.gam)
                for i, x in enumerate(p)]
        if hist['show_overflow']:
            rows.append(dict(bin_type='overflow', start=e[-1], end=250*settings.factor,
                             probability=hist['overflow_probability'], unit=settings.unit, gam_corrected=settings.gam))
        pd.DataFrame(rows).to_csv(path/'diameter_histogram.csv', index=False, sep=';',
                                 encoding='utf-8-sig', float_format='%.17g')
    if save_statistics:
        write_statistics_tables(path,
                         statistics_rows(distribution.native_result, settings))
    if save_npz:
        np.savez_compressed(path/'diameter_histogram.npz', edges=e, probability=p,
            unit=settings.unit, gam_corrected=settings.gam, overflow_shown=hist['show_overflow'],
            overflow_probability=hist['overflow_probability'], hidden_probability=hist['hidden_probability'],
            below_range_probability=hist['underflow_probability'],
            y_max=np.nan if settings.y_max is None else settings.y_max,
            statistics_method=STATISTICS_METHOD,
            **{f'stat_{k}': np.nan if v is None else v for k,v in hist['statistics'].items()})
    metadata = {**asdict(settings), 'gam_status': distribution.gam_status,
                'normalisation': 'all supported pooled projected-length mass, before display limits',
                'regular_bins': '[left,right), except the full-support 250 px endpoint is included',
                'weighting': 'native 1-degree geometry factor times native 1px GAM mass ratio when enabled',
                'statistics_method': STATISTICS_METHOD,
                'orientation_statistics_method': ORIENTATION_STATISTICS_METHOD,
                'orientation_statistics': orientation_statistics(distribution.native_result),
                'orientation_plot_convention': 'clockwise from image x axis; mirrored 360 degree rose; sector area proportional to axial bin probability; radial ticks are probability per nominal bin width',
                'overflow_shown': hist['show_overflow'],
                **{k: hist[k] for k in ('displayed_probability', 'hidden_probability', 'overflow_probability', 'underflow_probability', 'statistics')}}
    manifest_path = path/'histogram_manifest.json'
    if manifest_path.exists():
        metadata['native_export'] = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
