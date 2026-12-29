"""Qt presentation for the same validated distributions used by the exporter."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from io import BytesIO

from PyQt6.QtCore import Qt, QTimer, QSignalBlocker, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QSizePolicy, QVBoxLayout, QWidget,
)

from .fibremorphnet_display_histogram import (
    DisplaySettings, UNITS, orientation_statistics, plot_diameter, plot_orientation, unit_factor,
)
from .qt_widgets import Combo, button, fmt, label, number, numeric_field, scroll_area


@dataclass(frozen=True)
class PlotRequest:
    settings: DisplaySettings
    diameter: bool
    width: int
    height: int
    dpi: int


@dataclass(frozen=True)
class PlotResult:
    png: bytes
    statistics: dict
    note: str
    gam_available: bool


def draw_plot(run, selected, request):
    """Run on the same serial worker queue as export. Never touch Qt from here."""
    native, _, dist = run.preview_pool(selected)
    s = replace(request.settings, gam=request.settings.gam and dist.gam_available)
    stream = BytesIO()
    style = dict(figsize=(request.width/100, request.height/100), dpi=request.dpi)
    if request.diameter:
        h = dist.histogram(s)
        plot_diameter(h, s, stream, **style)
        stats = h['statistics']
        mode = 'GAM-corrected' if s.gam else 'Observed projected length'
        if not dist.gam_available:
            mode += ' (GAM unavailable)'
        note = (f"{mode}  ·  Displayed {100*h['displayed_probability']:.2f}%"
                f"  ·  Outside range {100*h['hidden_probability']:.2f}%")
        if not h['total_weight']:
            note = 'No supported diameter measurements.'
    else:
        hist = dist.orientation_histogram(s.orientation_bin_width_deg)
        plot_orientation(native, stream, hist=hist, y_max=s.orientation_y_max,
                         plot_type=s.orientation_plot_type, **style)
        stats = orientation_statistics(native)
        note = 'Observed projected length (no GAM)'
        if stats['s2'] is None:
            note = 'No supported orientation measurements.'
        if stats['s2'] is not None and stats['s2'] < .1:
            note += '  ·  Weak S₂, preferred axis may be unstable.'
        if stats['s4'] is not None and stats['s4'] < .1:
            note += '  ·  Weak S₄, fourth-order axis may be unstable.'
    return PlotResult(stream.getvalue(), stats, f'Included images: {len(selected)}  ·  {note}', dist.gam_available)


class Chart(QLabel):
    resized = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(125, 100)
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setStyleSheet('color: #506b80; background: white;')
        self.image = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refit()
        self.resized.emit()

    def placeholder(self, message):
        self.image = None
        self.setText(message)

    def put(self, png):
        pix = QPixmap()
        if not pix.loadFromData(png, 'PNG'):
            self.placeholder('Could not decode the histogram preview.')
            return
        self.image = pix
        self.refit()

    def refit(self):
        if self.image is not None and not self.size().isEmpty():
            ratio = self.devicePixelRatioF()
            pix = self.image.scaled(self.size()*ratio, Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
            pix.setDevicePixelRatio(ratio)
            self.setPixmap(pix)


class Statistics(QFrame):
    def __init__(self, names, cols):
        super().__init__()
        self.setObjectName('tools')
        grid = QGridLayout(self)
        grid.setContentsMargins(10, 7, 10, 8)
        grid.setSpacing(4)
        self.caption = label('', 'title', True)
        grid.addWidget(self.caption, 0, 0, 1, cols)
        self.values = {}
        for i, (key, title) in enumerate(names):
            box = QVBoxLayout()
            box.setSpacing(1)
            text = label(title, 'muted')
            text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            text.setToolTip(title)
            box.addWidget(text)
            val = QLineEdit('—')
            val.setReadOnly(True)
            val.setObjectName('result')
            val.setAccessibleName(title)
            val.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.values[key] = val
            box.addWidget(val)
            grid.addLayout(box, i//cols+1, i%cols)
            grid.setColumnStretch(i%cols, 1)

    def update_values(self, data=None):
        for k, field in self.values.items():
            value = (data or {}).get(k)
            field.setText('—' if value is None else format(value, '.8g'))
            field.setCursorPosition(0)
            field.setToolTip(field.text())


class HistogramPanel(QWidget):
    previewRequested = pyqtSignal()
    settingsChanged = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.settings = DisplaySettings()
        self._calibration = 'nm/px'
        self._syncing = False
        self._live = QTimer(self)
        self._live.setSingleShot(True)
        self._live.setInterval(400)
        self._live.timeout.connect(self.live_edit)
        self._numbers = {}
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)
        self.form = QFrame()
        self.form.setObjectName('tools')
        form = QVBoxLayout(self.form)
        form.setContentsMargins(11, 12, 11, 10)
        form.setSpacing(8)
        form.addWidget(label('Distribution', 'title'))
        self.kind = Combo(['Diameter', 'Orientation'])
        form.addWidget(self.kind)
        self.diam_box, self.ori_box = QWidget(), QWidget()
        form.addWidget(self.diam_box)
        form.addWidget(self.ori_box)

        def grid(container):
            g = QGridLayout(container)
            g.setContentsMargins(0, 3, 0, 0)
            g.setHorizontalSpacing(8)
            g.setVerticalSpacing(7)
            g.setColumnStretch(1, 1)
            return g

        def add(layout, row, name, widget):
            title = label(name)
            title.setBuddy(widget)
            layout.addWidget(title, row, 0)
            layout.addWidget(widget, row, 1)
            widget.setAccessibleName(name)
            return widget

        def numeric(layout, row, title, key, hint=''):
            w = add(layout, row, title, numeric_field(hint=hint))
            self._numbers[key] = w
            w.textEdited.connect(lambda _text: self._live.start())
            w.editingFinished.connect(lambda k=key: self.finish_entry(k))
            return w

        d, o = grid(self.diam_box), grid(self.ori_box)
        self.pixel_size = numeric(d, 0, 'Pixel size', 'pixel_size_nm', 'Optional')
        self.calibration = add(d, 1, 'Calibration', Combo(['nm/px', 'µm/px']))
        self.unit = add(d, 2, 'Display units', Combo(UNITS))
        self.xmin = numeric(d, 3, 'X min', 'xmin_px')
        self.xmax = numeric(d, 4, 'X max', 'xmax_px')
        self.bin_width = numeric(d, 5, 'Bin width', 'bin_width_px')
        self.ymax = numeric(d, 6, 'Y max', 'y_max', 'Auto')
        self.overflow = QCheckBox('Overflow bin')
        self.overflow.setChecked(True)
        self.overflow.setToolTip('Append one bin for the supported tail at or above X max.')
        self.gam = QCheckBox('Apply GAM correction')
        self.gam.setChecked(True)
        d.addWidget(self.overflow, 7, 0, 1, 2)
        d.addWidget(self.gam, 8, 0, 1, 2)
        self.limits = label('', 'muted', True)
        d.addWidget(self.limits, 9, 0, 1, 2)
        o.addWidget(label('Plot type', 'muted'), 0, 0, 1, 2)
        self.plot_type = Combo(['Rose diagram', 'Histogram'])
        o.addWidget(self.plot_type, 1, 0, 1, 2)
        self.ori_width = numeric(o, 2, 'Bin width (°)', 'orientation_bin_width_deg')
        self.ori_max = numeric(o, 3, 'Radial / Y max', 'orientation_y_max', 'Auto')
        o.addWidget(label('Axial range 0–180°\nLeave the limit blank for automatic scaling.', 'muted', True),
                    4, 0, 1, 2)
        self.error = label('', 'alert', True)
        self.error.hide()
        form.addWidget(self.error)
        self.refresh = button('Update preview', self.manual_refresh)
        form.addWidget(self.refresh)
        form.addStretch(1)
        self.scroll = scroll_area(self.form)
        self.scroll.setFixedWidth(max(236, self.fontMetrics().horizontalAdvance('Radial / Y max') + 145))
        root.addWidget(self.scroll)
        panel = QVBoxLayout()
        root.addLayout(panel, 1)
        self.chart = Chart()
        self.note = label('', 'muted', True)
        self.dstats = Statistics([('mean', 'Mean'), ('sd', 'SD'), ('median', 'Median'),
                                  ('q1', 'Q1 (25%)'), ('q3', 'Q3 (75%)'), ('iqr', 'IQR')], 3)
        self.ostats = Statistics([('s2', 'S₂'), ('s4', 'S₄'),
                                  ('preferred_orientation_deg', 'Preferred axis (°)'),
                                  ('fourth_order_orientation_deg', 'Fourth-order axis (°)')], 2)
        self.ostats.caption.setText('Orientation statistics  ·  Full distribution, 1° bins')
        panel.addWidget(self.chart, 1)
        panel.addWidget(self.note)
        panel.addWidget(self.dstats)
        panel.addWidget(self.ostats)
        self.sync_fields()
        self.switch_view()
        self.kind.currentIndexChanged.connect(self.switch_view)
        self.calibration.currentTextChanged.connect(self.change_calibration)
        for widget in [self.unit, self.plot_type]:
            widget.currentIndexChanged.connect(lambda _: self.commit())
        for check in [self.overflow, self.gam]:
            check.clicked.connect(lambda _: self.commit())
        self.chart.resized.connect(self.previewRequested.emit)

    @property
    def diameter(self):
        return self.kind.currentIndex() == 0

    def switch_view(self):
        self.diam_box.setVisible(self.diameter)
        self.dstats.setVisible(self.diameter)
        self.ori_box.setVisible(not self.diameter)
        self.ostats.setVisible(not self.diameter)
        self.clear('Run the analysis to see pooled histograms.')
        self.previewRequested.emit()

    def clear(self, message):
        self.note.clear()
        self.dstats.update_values()
        self.ostats.update_values()
        self.chart.placeholder(message)

    def allow_gam(self, possible):
        self.gam.setEnabled(possible)
        self.gam.setChecked(self.settings.gam and possible)
        self.gam.setToolTip('Correct the diameter distribution using the frozen GAM.'
                            if possible else 'GAM is unavailable for this selection or these thresholds.')

    def field_text(self, key):
        value = getattr(self.settings, key)
        if value is None:
            return ''
        if key == 'pixel_size_nm' and self._calibration == 'µm/px':
            value /= 1000
        if key in ('xmin_px', 'xmax_px', 'bin_width_px'):
            value *= self.settings.factor
        return fmt(value)

    def sync_fields(self, preserve=()):
        self._syncing = True
        try:
            s = self.settings
            self.unit.setCurrentText(s.unit)
            self.calibration.setCurrentText(self._calibration)
            self.plot_type.setCurrentIndex(int(s.orientation_plot_type == 'histogram'))
            self.gam.setChecked(s.gam and self.gam.isEnabled())
            self.overflow.setChecked(s.overflow)
            for key, field in self._numbers.items():
                text = self.field_text(key)
                if key not in preserve and field.text() != text:
                    field.setText(text)
            maximum = f'{fmt(250*s.factor)} {s.unit}'
            if s.unit != 'px':
                maximum += ' (250 px)'
            self.limits.setText(f'Maximum: {maximum}\nMax bin width: {fmt((s.xmax_px-s.xmin_px)*s.factor)} {s.unit}'
                                '\nPixel size is optional in px mode.')
            self.dstats.caption.setText(f'Diameter statistics [{s.unit}]  ·  Full distribution, 1 px bins')
        finally:
            self._syncing = False

    def change_calibration(self, new):
        if self._syncing or new == self._calibration:
            return
        if not self.commit():
            self.sync_fields()
            return
        self._calibration = new
        self.sync_fields()

    def finish_entry(self, key):
        if self._syncing:
            return
        if not self.commit():
            self._numbers[key].setText(self.field_text(key))
            self.commit()

    def manual_refresh(self):
        if self.commit():
            self.chart.placeholder('Updating pooled histograms…')
            self.previewRequested.emit()

    def live_edit(self):
        if self.form.isEnabled():
            self.commit(live=True)

    def commit(self, *, live=False):
        if self._syncing:
            return True
        self._live.stop()
        old = self.settings
        if live:
            for field in self._numbers.values():
                if field.hasFocus() and field.text() in ('', '.', ','):
                    self.error.hide()
                    return False
        try:
            def read(key):
                raw = self._numbers[key].text().strip()
                optional = key in ('pixel_size_nm', 'y_max', 'orientation_y_max')
                if not raw and optional:
                    return None
                if not raw or raw in ('.', ','):
                    raise ValueError('Enter a number.')
                val = number(raw)
                if not math.isfinite(val):
                    raise ValueError('Use finite numbers.')
                # Keep the original value across repetitions of px → nm → µm → px.
                canonical = self.field_text(key)
                if canonical and val == number(canonical):
                    return getattr(old, key)
                if key == 'pixel_size_nm' and self._calibration == 'µm/px':
                    val *= 1000
                if key in ('xmin_px', 'xmax_px', 'bin_width_px'):
                    val /= old.factor
                return val

            size = read('pixel_size_nm')
            unit = self.unit.currentText()
            unit_factor(unit, size)
            lo, hi, width = (read(k) for k in ('xmin_px', 'xmax_px', 'bin_width_px'))
            if abs(hi-250) <= 1e-10:
                hi = 250.
            if hi > 250:
                raise ValueError(f'X max cannot exceed {fmt(250*old.factor)} {old.unit}.')
            angle = read('orientation_bin_width_deg')
            s = DisplaySettings(size, unit, lo, hi, min(width, hi-lo), self.overflow.isChecked(),
                                self.gam.isChecked() if self.gam.isEnabled() else old.gam,
                                read('y_max'), min(180., angle),
                                'rose' if self.plot_type.currentIndex() == 0 else 'histogram',
                                read('orientation_y_max'))
            s.edges_px()
        except (ValueError, ArithmeticError) as exc:
            with QSignalBlocker(self.unit):
                self.unit.setCurrentText(old.unit)
            self.error.setText(str(exc) or 'Check the histogram settings.')
            self.error.show()
            return False
        self.settings = s
        self.error.hide()
        preserve = {key for key, field in self._numbers.items() if live and field.hasFocus()}
        if width > hi-lo:
            preserve.discard('bin_width_px')
        if angle > 180:
            preserve.discard('orientation_bin_width_deg')
        self.sync_fields(preserve)
        if old != s:
            self.settingsChanged.emit()
            self.previewRequested.emit()
        return True

    def request(self):
        return PlotRequest(self.settings, self.diameter, max(475, self.chart.width()),
                           max(290, self.chart.height()), round(100*min(2, self.devicePixelRatioF())))

    def display(self, result):
        self.allow_gam(result.gam_available)
        self.note.setText(result.note)
        (self.dstats if self.diameter else self.ostats).update_values(result.statistics)
        self.chart.put(result.png)

