"""Qt controls shared by the GUI, without a neural-network dependency."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt, QDir, QRegularExpression, QSize, QStandardPaths, pyqtSignal
from PyQt6.QtGui import (
    QIcon, QImage, QPainter, QPixmap, QRegularExpressionValidator, QColor,
)
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from .fibremorphnet_gui_run import EXPORT_OPTIONS, HERE, Settings, export_choices
from .macos_launcher import create_macos_launcher
from .windows_shortcut import create_desktop_shortcut

QDir.addSearchPath('fmnui', str(HERE / 'qt_icons'))

STYLE = """
QWidget { color: #172f46; selection-background-color: #166ba3; selection-color: white; }
QMainWindow, QDialog { background: #edf2f7; }
QFrame#card, QFrame#mast, QTabWidget::pane { background: white; border: 1px solid #d3dee8; border-radius: 8px; }
QFrame#mast { border: none; border-bottom: 1px solid #d6e0e9; border-radius: 0; }
QFrame#tools { background: #f3f7fb; border: 1px solid #dce5ec; border-radius: 6px; }
QLabel { background: transparent; border: none; }
QLabel#brand { font-size: 21px; font-weight: 700; color: #10283f; }
QLabel#title { font-weight: 600; color: #163957; }
QLabel#muted { color: #4a6379; }
QLabel#alert { color: #b12229; font-weight: 600; }
QLabel#badge { color: #135c8a; background: #e4f2fb; padding: 3px 8px; border-radius: 7px; font-weight: 600; }
QPushButton { background: #ffffff; border: 1px solid #c0cfdd; border-radius: 6px; padding: 6px 12px; min-height: 18px; font-weight: 500; }
QPushButton:hover { background: #eff8ff; border-color: #679ac1; }
QPushButton:pressed { background: #e1eef9; }
QPushButton:focus { border-color: #1983bc; }
QPushButton#primary { color: #ffffff; background: #076da5; border-color: #076da5; font-weight: 600; }
QPushButton#primary:hover { background: #055984; }
QPushButton#stop { color: #a32a29; background: #fff3f1; border-color: #e7b4af; }
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#stop:disabled { background: #e8eef4; color: #718496; border-color: #d7e0e8; }
QLineEdit, QComboBox { border: 1px solid #c7d4e0; padding: 4px 7px; min-height: 19px; background: white; border-radius: 5px; }
QLineEdit:focus, QComboBox:focus { border: 1px solid #1485b8; }
QComboBox, QComboBox QAbstractItemView { background: white; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { border: none; width: 22px; subcontrol-position: center right; }
QComboBox::down-arrow { image: url(fmnui:arrow.svg); width: 10px; height: 7px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #90a9bc; background: white; border-radius: 3px; }
QCheckBox::indicator:checked { background: #0b70a8; border-color: #0b70a8; image: url(fmnui:check.svg); }
QCheckBox::indicator:disabled { border-color: #c4cfda; background: #dce5eb; }
QCheckBox::indicator:checked:disabled { background: #7f98ad; }
QCheckBox::indicator:hover { border-color: #1473a0; }
QScrollBar:vertical { width: 12px; background: #eaf0f6; border-radius: 4px; }
QScrollBar::handle:vertical { background: #b2c5d5; border-radius: 4px; min-height: 28px; margin: 2px; }
QScrollBar::handle:vertical:hover { background: #84a1b7; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QLineEdit:disabled, QComboBox:disabled { background: #eef2f6; color: #7a8a99; }
QLineEdit#result { color: #0c4066; background: #f1f6fa; border: none; font-weight: 600; padding: 2px 6px; min-height: 18px; }
QTabWidget::pane { top: -1px; border-top-left-radius: 0; }
QTabBar::tab { background: #e4ebf2; color: #415e77; padding: 9px 16px; margin-right: 3px; border: 1px solid #d3dee8; border-top-left-radius: 6px; border-top-right-radius: 6px; font-weight: 500; }
QTabBar::tab:selected { background: #ffffff; color: #075e93; border-bottom-color: #fff; font-weight: 600; }
QTabBar::tab:hover:!selected { background: #f3f8fc; }
QTreeWidget { border: none; outline: 0; background: #ffffff; color: #172f46; }
QTreeWidget::item { padding: 6px 3px; border: none; }
QTreeWidget::item:selected { background: #dbeefa; color: #064b75; }
QTreeWidget::item:hover:!selected { background: #f2f7fb; }
QHeaderView::section { border: none; border-bottom: 1px solid #d7e3ed; background: #f3f7fb; color: #47627b; padding: 6px; font-weight: 500; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QSplitter::handle { background: transparent; }
QGroupBox { background: #fff; border: 1px solid #d2dfeb; border-radius: 6px; margin-top: 11px; padding: 12px 6px 5px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0px 4px; color: #18476a; font-weight: 600; }
QCheckBox { spacing: 7px; padding: 2px 0; background: transparent; }
QCheckBox:disabled { color: #758699; }
QProgressBar { background: #d9e3ed; border: none; border-radius: 4px; }
QProgressBar::chunk { background: #0b84b3; border-radius: 4px; }
QToolTip { color: #eef7ff; background: #102b44; padding: 6px; border: none; }
"""

ICONS = {
    'open': '<path d="M3 19V5h6l2 3h10v3M3 19l3-8h16l-3 8Z"/>',
    'run': '<path fill="currentColor" d="M6 4l13 8-13 8Z"/>',
    'save': '<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
    'settings': '<path d="M3 6h5m5 0h8M3 12h10m5 0h3M3 18h3m5 0h10"/><circle cx="10.5" cy="6" r="2.3"/><circle cx="15.5" cy="12" r="2.3"/><circle cx="8.5" cy="18" r="2.3"/>',
    'preview': '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="9.5" r="1.5"/><path d="m4 18 5-5 3 3 4-5 5 6"/>',
    'plot': '<path d="M3 3v18h18M7 17v-6h2v6m3 0V5h2v12m3 0V8h2v9"/>',
    'minus': '<path d="M3 12h18"/>',
    'plus': '<path d="M3 12h18m-9-9v18"/>',
}


def icon(name, colour='#225675'):
    data = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            f'stroke="{colour}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round">'
            + ICONS[name].replace('currentColor', colour) + '</svg>')
    painter_icon = QSvgRenderer(data.encode())
    result = QIcon()
    for d in (16, 24, 32, 48):
        pix = QPixmap(d, d)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        painter_icon.render(p)
        p.end()
        result.addPixmap(pix)
    return result


def app_icon():
    result = QIcon(str(HERE / 'FibreMorphNet.ico'))
    result.addFile(str(HERE / 'FibreMorphNet_256.png'), QSize(256, 256))
    return result


def label(text='', role='', wrap=False):
    item = QLabel()
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setText(text)
    if role:
        item.setObjectName(role)
    if wrap:
        item.setWordWrap(True)
        item.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return item


def button(text, callback=None, symbol='', role=''):
    btn = QPushButton(text)
    if callback:
        btn.clicked.connect(callback)
    if symbol:
        btn.setIcon(icon(symbol, '#ffffff' if role == 'primary' else '#225675'))
    if role:
        btn.setObjectName(role)
    return btn


class Combo(QComboBox):
    """Do not edit a control inadvertently while scrolling a form."""
    def __init__(self, values, current=None):
        super().__init__()
        self.addItems(values)
        if current is not None:
            self.setCurrentText(current)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def wheelEvent(self, event):
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


def number(text):
    return float(text.strip().replace(',', '.'))


def fmt(value):
    return format(Decimal(format(value, '.15g')), 'f')


def numeric_field(value='', *, integer=False, hint=''):
    edit = QLineEdit(value)
    expr = r'[0-9]*' if integer else r'[0-9]*(?:[.,][0-9]*)?'
    edit.setValidator(QRegularExpressionValidator(QRegularExpression(expr), edit))
    edit.setPlaceholderText(hint)
    edit.setMaxLength(40)
    edit.setMinimumWidth(60)
    edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    return edit


def scroll_area(widget):
    scroll = QScrollArea()
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    return scroll


class ImagePane(QGraphicsView):
    """Keep one source pixmap. QGraphicsView transforms only the visible area."""
    zoomChanged = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        scene = QGraphicsScene(self)
        self.setScene(scene)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMinimumSize(120, 110)
        self.setBackgroundBrush(QColor('#112030'))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.item = scene.addPixmap(QPixmap())
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.note = label('', wrap=True)
        self.note.setParent(self.viewport())
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.setStyleSheet('color: #c4d6e5; padding: 18px;')
        self.note.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.path = None
        self.fit_mode = True

    def load(self, path=None):
        if path is not None and path == self.path:
            return
        pix = QPixmap()
        error = 'Choose a folder or open the example to preview a SEM image.'
        if path:
            try:
                with Image.open(path) as im:
                    if im.mode in ('I', 'F') or im.mode.startswith('I;16'):
                        data = np.asarray(im, dtype=np.float32)
                        ok = np.isfinite(data)
                        grey = np.zeros_like(data, dtype=np.uint8)
                        if ok.any():
                            low, high = np.percentile(data[ok], [0.1, 99.9])
                            if high > low + 1e-8:
                                grey[ok] = np.clip((data[ok]-low)*255/(high-low), 0, 255)
                        im = Image.fromarray(grey)
                    if im.mode not in ('L', 'RGB', 'RGBA'):
                        im = im.convert('RGBA' if 'transparency' in im.info else 'RGB')
                    form, stride = {
                        'L': (QImage.Format.Format_Grayscale8, 1),
                        'RGB': (QImage.Format.Format_RGB888, 3),
                        'RGBA': (QImage.Format.Format_RGBA8888, 4),
                    }[im.mode]
                    raw = im.tobytes()
                    img = QImage(raw, im.width, im.height, im.width*stride, form)
                    pix = QPixmap.fromImage(img.copy())
                if pix.isNull():
                    raise ValueError('Unsupported image or insufficient memory.')
            except (OSError, ValueError, MemoryError, Image.DecompressionBombError) as exc:
                error = f'Could not open the preview.\n{exc}'
        self.path = path if not pix.isNull() else None
        self.item.setPixmap(pix)
        self.setSceneRect(self.item.boundingRect())
        self.note.setText(error if pix.isNull() else '')
        self.note.setGeometry(self.viewport().rect())
        self.note.setVisible(pix.isNull())
        if self.fit_mode or pix.isNull():
            self.fit()
        else:
            self.centerOn(self.sceneRect().center())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'note'):
            self.note.setGeometry(self.viewport().rect())
            if self.fit_mode:
                self.fit()

    def fit(self):
        self.fit_mode = True
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.resetTransform()
        if self.path:
            self._scale_about(self.fit_ratio(), None)
        self.zoomChanged.emit('Fit to window')

    def fit_ratio(self):
        size = self.item.boundingRect()
        return min(max(1, self.viewport().width()) / max(1, size.width()),
                   max(1, self.viewport().height()) / max(1, size.height()))

    def _scale_about(self, scale, pos):
        anchor = self.mapToScene(pos) if pos is not None else self.sceneRect().center()
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(anchor)
        if pos is not None:
            diff = anchor - self.mapToScene(pos)
            self.centerOn(self.mapToScene(self.viewport().rect().center()) + diff)

    def set_scale(self, factor, pos=None):
        if self.path is None:
            return
        self.fit_mode = False
        if pos is None:
            pos = self.viewport().rect().center()
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scale_about(factor, pos)
        self.zoomChanged.emit(f'{factor:.0%}')

    def zoom_steps(self, steps, pos=None):
        fit = self.fit_ratio()
        scale = self.transform().m11() * 1.2**max(-5, min(5, steps))
        self.set_scale(max(min(fit, 1)/2, min(max(8, 2*fit), scale)), pos)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta:
            self.zoom_steps(delta/120, event.position().toPoint())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.fit_mode:
                self.set_scale(1, event.position().toPoint())
            else:
                self.fit()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        arrows = {Qt.Key.Key_Left: (-48, 0), Qt.Key.Key_Right: (48, 0),
                  Qt.Key.Key_Up: (0, -48), Qt.Key.Key_Down: (0, 48)}
        if event.key() in arrows:
            dx, dy = arrows[event.key()]
            for bar, distance in ((self.horizontalScrollBar(), dx), (self.verticalScrollBar(), dy)):
                bar.setValue(bar.value()+distance)
            event.accept()
        else:
            super().keyPressEvent(event)


class FormDialog(QDialog):
    def __init__(self, parent, title, size):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        space = self.screen().availableGeometry()
        self.resize(min(size[0], int(space.width()*.92)), min(size[1], int(space.height()*.91)))
        container = QVBoxLayout(self)
        container.setContentsMargins(14, 14, 14, 12)
        self.form = QWidget()
        self.body = QVBoxLayout(self.form)
        self.body.setContentsMargins(2, 2, 10, 4)
        self.body.setSpacing(10)
        container.addWidget(scroll_area(self.form), 1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('Cancel')
        self.buttons.rejected.connect(self.reject)
        container.addWidget(self.buttons)

    def confirm(self, title):
        ok = self.buttons.addButton(title, QDialogButtonBox.ButtonRole.AcceptRole)
        ok.setObjectName('primary')
        ok.style().unpolish(ok)
        ok.style().polish(ok)
        ok.setDefault(True)
        ok.clicked.connect(self.accept)


class SettingsDialog(FormDialog):
    def __init__(self, parent, settings):
        super().__init__(parent, 'Analysis settings', (615, 455))
        self.settings = settings
        self.body.addWidget(label('Model and inference', 'title'))
        f = QFormLayout()
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        f.setVerticalSpacing(9)
        self.body.addLayout(f)
        self.weights = QLineEdit(str(settings.checkpoint))
        self.weights.setCursorPosition(len(self.weights.text()))
        w = QHBoxLayout()
        w.setSpacing(6)
        w.addWidget(self.weights)
        w.addWidget(button('Browse', self.pick))
        f.addRow('Weights', w)
        self.meas = numeric_field(fmt(settings.measurability))
        self.cl = numeric_field('0.90' if settings.centerline == .9 else fmt(settings.centerline))
        self.device = Combo(['Auto', 'CPU', 'CUDA'], 'Auto' if settings.device == 'auto' else settings.device.upper())
        self.precision = Combo(['Auto', 'BF16', 'FP16', 'FP32'],
                               'Auto' if settings.precision == 'auto' else settings.precision.upper())
        self.limit = numeric_field(str(settings.max_items or ''), integer=True, hint='All images')
        for name, widget in (('Measurability threshold', self.meas), ('Centreline threshold', self.cl),
                             ('Device', self.device), ('Precision', self.precision), ('Maximum images', self.limit)):
            f.addRow(name, widget)
        for editor in (self.meas, self.cl, self.limit):
            editor.setProperty('lastNumber', editor.text())
            editor.editingFinished.connect(lambda field=editor: self.finish_field(field))
        self.body.addWidget(label('GAM is available at measurability 0.999 and centreline 0.90 or 0.30. '
                                  'Select the correction in Histograms.', 'muted', True))
        self.body.addWidget(label('Choose export formats when saving results.', 'muted', True))
        if sys.platform == 'win32':
            self.body.addWidget(button('Create desktop shortcut', self.create_shortcut),
                                alignment=Qt.AlignmentFlag.AlignLeft)
        elif sys.platform == 'darwin':
            self.body.addWidget(button('Create app launcher', self.create_shortcut),
                                alignment=Qt.AlignmentFlag.AlignLeft)
        self.body.addStretch()
        self.confirm('Apply')

    def create_shortcut(self):
        title = 'Application launcher' if sys.platform == 'darwin' else 'Desktop shortcut'
        try:
            if sys.platform == 'darwin':
                shortcut = create_macos_launcher()
            else:
                desktop = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
                if not desktop:
                    raise RuntimeError('The Windows desktop folder is unavailable.')
                shortcut = create_desktop_shortcut(Path(desktop))
        except (OSError, RuntimeError) as exc:
            QMessageBox.warning(self, title, str(exc))
        else:
            QMessageBox.information(self, title, f'Created {shortcut}.')

    def finish_field(self, field):
        text = field.text()
        try:
            if field is self.limit:
                if text and int(text) < 1:
                    raise ValueError
            elif not 0 <= number(text) <= 1:
                raise ValueError
        except (ValueError, OverflowError):
            text = field.property('lastNumber')
        text = text.replace(',', '.')
        field.setText(text)
        field.setProperty('lastNumber', text)

    def pick(self):
        p, _ = QFileDialog.getOpenFileName(self, 'Select model weights', self.weights.text(),
                                           'PyTorch weights (*.pt *.pth);;All files (*)')
        if p:
            self.weights.setText(p)

    def accept(self):
        try:
            path = Path(self.weights.text().strip()).expanduser()
            if not path.is_file():
                raise ValueError('Select the FibreMorphNet_v1.pt weights file.')
            meas, cl = number(self.meas.text()), number(self.cl.text())
            limit = int(self.limit.text()) if self.limit.text() else None
            if not 0 <= meas <= 1 or not 0 <= cl <= 1 or (limit is not None and limit < 1):
                raise ValueError('Use thresholds from 0 to 1 and a positive image limit.')
            supported = (abs(meas-.999) <= 1e-12 and min(abs(cl-.9), abs(cl-.3)) <= 1e-12)
            self.settings = Settings(self.settings.source, path.resolve(), meas, cl, supported,
                                     self.device.currentText().lower(), self.precision.currentText().lower(), limit)
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()


class ExportDialog(FormDialog):
    def __init__(self, parent, options):
        super().__init__(parent, 'Save results', (615, 683))
        self.options = options.copy()
        self.fields = {}
        self.body.addWidget(label('Statistics and analysis reports are always saved.', 'title', True))
        for title, entries in [('Histograms and measurements', EXPORT_OPTIONS[:10]),
                               ('Image outputs', EXPORT_OPTIONS[10:])]:
            group = QGroupBox(title)
            layout = QVBoxLayout(group)
            layout.setSpacing(4)
            self.body.addWidget(group)
            for key, name, default in entries:
                check = QCheckBox(name)
                check.setChecked(options.get(key, default))
                self.fields[key] = check
                layout.addWidget(check)
        self.fields['SAVE_PREDICTION_NPZ'].toggled.connect(self.sync)
        self.sync()
        self.body.addWidget(label('Raw measurements cover the included images and the full diameter range. '
                                  'Image outputs cover all successfully analysed images. CSV and NPZ files can be large.',
                                  'muted', True))
        self.body.addStretch()
        self.confirm('Choose output folder…')

    def sync(self):
        enabled = self.fields['SAVE_PREDICTION_NPZ'].isChecked()
        embed = self.fields['SAVE_EMBEDDING_IN_NPZ']
        if not enabled:
            embed.setChecked(False)
        embed.setEnabled(enabled)

    def accept(self):
        try:
            self.options = export_choices({k: w.isChecked() for k, w in self.fields.items()})
        except ValueError as exc:
            QMessageBox.warning(self, 'Export options', str(exc))
            return
        super().accept()

