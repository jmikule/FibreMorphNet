"""FibreMorphNet desktop interface. Run this file, or use python -m fibremorphnet."""
from __future__ import annotations

import math
import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from threading import Event

if not __package__:
    # Keep a direct Run Python File launch independent of the current directory.
    from importlib.util import module_from_spec, spec_from_file_location
    _here = Path(__file__).resolve().parent
    _spec = spec_from_file_location('_fmn_local', _here/'__init__.py',
                                    submodule_search_locations=[str(_here)])
    _module = module_from_spec(_spec)
    sys.modules[_spec.name] = _module
    _spec.loader.exec_module(_module)
    __package__ = _spec.name

# Qt and the worker's Matplotlib renderer must not share a GUI event loop.
os.environ.setdefault('MPLBACKEND', 'Agg')

# On Windows initialise PyTorch's native runtime before Qt loads its DLLs.
# If the analysis environment is incomplete, allow the normal worker to report it.
if sys.platform == 'win32':
    try:
        import torch
    except (ImportError, OSError):
        pass

from PyQt6.QtCore import QThread, QTimer, Qt, QSignalBlocker, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QSizePolicy, QSplitter, QTabWidget,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from . import __version__
from .fibremorphnet_gui_run import HERE, InferenceRun, Settings, auto_cpu_reason, export_choices, list_input_images
from .qt_histograms import HistogramPanel, draw_plot
from .qt_widgets import (
    Combo, ExportDialog, ImagePane, SettingsDialog, STYLE, app_icon, button, icon, label,
)

HEAD_VIEWS = {
    'Original image': 'original', 'Diameter (px)': 'diameter', 'Orientation (°)': 'orientation',
    'Measurability': 'measurability', 'Centreline': 'centerline',
}
STATE_COLOUR = {
    'Included': '#0c7561', 'Failed': '#b52228', 'Excluded': '#89541c',
    'Skipped': '#647789', 'Not analysed': '#647789',
}


def computing_device_status(device, torch_module=None):
    """Describe the selected runtime, not merely the presence of NVIDIA hardware."""
    try:
        if torch_module is None:
            import torch as torch_module
        torch_version = str(torch_module.__version__)
        cuda_runtime = torch_module.version.cuda
        available = torch_module.cuda.is_available()
        base = f'PyTorch {torch_version} | CUDA runtime: {cuda_runtime or "not installed"}'
        if device == 'cpu':
            return f'CPU (selected) | FP32 | {base}', False, ''
        if not available:
            detail = ('CUDA-enabled PyTorch is not installed.' if cuda_runtime is None else
                      'The installed CUDA runtime cannot access an NVIDIA GPU. Check the driver and GPU.')
            tip = detail + ' See the NVIDIA GPU installation guide (docs/CUDA.md).'
            if device == 'cuda':
                return f'CUDA unavailable (selected) | {base}', True, tip
            return f'CPU (CUDA unavailable) | FP32 | {base}', True, tip
        if device == 'auto':
            reason = auto_cpu_reason(torch_module.cuda)
            if reason:
                return f'CPU (Auto) | FP32 | {base} | {reason}', True, ''
        name = torch_module.cuda.get_device_name(torch_module.cuda.current_device())
        precision = 'BF16 AMP + FP32 heads' if torch_module.cuda.is_bf16_supported() else 'FP32 (AMP disabled)'
        return f'{name} | {precision} | {base}', False, ''
    except Exception as exc:
        return 'Computing device could not be checked', True, f'{type(exc).__name__}: {exc}'


class Job(QThread):
    """Only one job at a time may access the inference engine or Matplotlib."""
    progress = pyqtSignal(int, int, str)

    def __init__(self, owner, name, task, key=None):
        super().__init__(owner)
        self.name = name
        self.setObjectName('FMN ' + name)
        self.task = task
        self.key = key
        self.value = None
        self.error = ''
        self.details = ''

    def run(self):
        try:
            self.value = self.task(self.progress.emit)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            self.details = traceback.format_exc()
        finally:
            self.task = None


class ImageList(QTreeWidget):
    toggleRequested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setHeaderLabels(['Image', 'Status'])
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(False)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setHorizontalScrollMode(QTreeWidget.ScrollMode.ScrollPerPixel)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.itemDoubleClicked.connect(lambda *_: self.toggleRequested.emit())

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.toggleRequested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class Application(QMainWindow):
    def __init__(self):
        super().__init__()
        self.run = None
        self.folder_path = None
        self.image_paths = ()
        self.selected = set()
        self.config = Settings(HERE, HERE/'FibreMorphNet_v1.pt')
        self.options = export_choices()
        self.exported = None
        self.last_export = None
        self.busy = None
        self.job = None
        self.queued_action = None
        self.stop_requested = Event()
        self.closing = False
        self.preview_key = None
        self.generation = 0
        self.scan_timer = QTimer(self)
        self.scan_timer.setSingleShot(True)
        self.scan_timer.setInterval(180)
        self.scan_timer.timeout.connect(self.scan_folder)
        self.plot_timer = QTimer(self)
        self.plot_timer.setSingleShot(True)
        self.plot_timer.setInterval(155)
        self.plot_timer.timeout.connect(self.render)
        self.setWindowTitle(f'FibreMorphNet {__version__}')
        self.setWindowIcon(app_icon())
        self.setStyleSheet(STYLE)
        self.build()
        self.setAcceptDrops(True)
        rect = self.screen().availableGeometry()
        self.setMinimumSize(min(rect.width()-12, 730), min(rect.height()-36, 490))
        self.resize(min(1280, int(rect.width()*.94)), min(842, int(rect.height()*.91)))
        self.move(rect.center()-self.rect().center())
        self.populate()
        self.refresh_actions()
        self.refresh_compute_status()

    def build(self):
        home = QWidget()
        self.setCentralWidget(home)
        outer = QVBoxLayout(home)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        mast = QFrame()
        mast.setObjectName('mast')
        bar = QHBoxLayout(mast)
        bar.setContentsMargins(18, 12, 18, 12)
        bar.setSpacing(10)
        brand = label()
        brand.setPixmap(self.windowIcon().pixmap(40, 40))
        bar.addWidget(brand)
        bar.addWidget(label('FibreMorphNet', 'brand'))
        bar.addWidget(label(__version__.partition('+')[0], 'muted'))
        bar.addStretch()
        self.settings_button = button('Settings', self.show_settings, 'settings')
        self.save = button('Save results', self.request_export, 'save')
        self.save.setShortcut('Ctrl+S')
        self.start = button('Run analysis', self.start_analysis, 'run', 'primary')
        self.start.setShortcut('Ctrl+Return')
        self.stop_button = button('Stop', self.stop, role='stop')
        for widget in (self.settings_button, self.save, self.start, self.stop_button):
            bar.addWidget(widget)
        outer.addWidget(mast)

        body = QVBoxLayout()
        body.setContentsMargins(16, 12, 16, 11)
        body.setSpacing(11)
        outer.addLayout(body, 1)
        filebar = QHBoxLayout()
        filebar.setSpacing(8)
        filebar.addWidget(label('Image folder', 'title'))
        self.folder = QLineEdit()
        self.folder.setPlaceholderText('Select or drop a folder with SEM images')
        self.folder.setClearButtonEnabled(True)
        self.folder.setAcceptDrops(False)
        self.folder.textChanged.connect(self.folder_edited)
        self.folder.returnPressed.connect(self.scan_folder)
        filebar.addWidget(self.folder, 1)
        self.browse = button('Browse', self.choose_folder, 'open')
        self.browse.setShortcut('Ctrl+O')
        self.example = button('Example', lambda: self.open_folder(HERE/'example'))
        self.example.setToolTip('Open the bundled SEM image without starting inference')
        filebar.addWidget(self.browse)
        filebar.addWidget(self.example)
        body.addLayout(filebar)

        compute_row = QHBoxLayout()
        compute_row.setSpacing(8)
        compute_row.addWidget(label('Computing device', 'title'))
        self.compute_status = label('', 'muted', True)
        compute_row.addWidget(self.compute_status, 1)
        body.addLayout(compute_row)

        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(11)
        body.addWidget(self.split, 1)
        panel = QFrame()
        panel.setObjectName('card')
        panel.setMinimumWidth(178)
        side = QVBoxLayout(panel)
        side.setContentsMargins(1, 0, 1, 1)
        side.setSpacing(0)
        title = QHBoxLayout()
        title.setContentsMargins(12, 9, 12, 8)
        title.addWidget(label('Images', 'title'))
        title.addStretch()
        self.count = label('0', 'badge')
        title.addWidget(self.count)
        side.addLayout(title)
        self.tree = ImageList()
        self.tree.currentItemChanged.connect(self.show_image)
        self.tree.toggleRequested.connect(self.toggle)
        side.addWidget(self.tree, 1)
        foot = QVBoxLayout()
        foot.setContentsMargins(10, 10, 10, 10)
        foot.setSpacing(7)
        self.included = label('', 'muted', True)
        foot.addWidget(self.included)
        self.toggle_button = button('Exclude from pool', self.toggle)
        self.toggle_button.setToolTip('Double-click an image or press Space to change the selection.')
        foot.addWidget(self.toggle_button)
        side.addLayout(foot)
        self.split.addWidget(panel)

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setMinimumWidth(448)
        self.split.addWidget(self.tabs)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([252, 952])
        review = QWidget()
        rv = QVBoxLayout(review)
        rv.setContentsMargins(11, 10, 11, 10)
        rv.setSpacing(8)
        line = QHBoxLayout()
        self.head = Combo(list(HEAD_VIEWS))
        self.head.setMinimumWidth(140)
        self.head.setMaximumWidth(228)
        self.head.currentIndexChanged.connect(self.show_image)
        line.addWidget(self.head)
        line.addStretch(1)
        self.view = ImagePane()
        self.zoom = Combo(['Fit to window', '100%', '200%', '400%', '800%'])
        self.zoom.setMinimumWidth(132)
        self.zoom.setMaximumWidth(155)
        self.zoom.activated.connect(self.zoom_preset)
        self.view.zoomChanged.connect(self.zoom_text)
        self.minus = button('', lambda: self.view.zoom_steps(-1), 'minus')
        self.plus = button('', lambda: self.view.zoom_steps(1), 'plus')
        for b, tooltip in [(self.minus, 'Zoom out'), (self.plus, 'Zoom in')]:
            b.setAccessibleName(tooltip)
            b.setToolTip(tooltip)
            b.setFixedWidth(36)
            b.setStyleSheet('padding: 5px;')
        line.addWidget(self.minus)
        line.addWidget(self.zoom)
        line.addWidget(self.plus)
        rv.addLayout(line)
        rv.addWidget(self.view, 1)
        self.detail = label('', 'muted', True)
        self.exclusion = label('', 'muted', True)
        for w in [self.detail, self.exclusion]:
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            rv.addWidget(w)
        self.tabs.addTab(review, icon('preview'), 'Image preview')
        self.hist = HistogramPanel()
        self.tabs.addTab(self.hist, icon('plot'), 'Histograms')
        self.tabs.currentChanged.connect(self.tab_changed)
        self.hist.previewRequested.connect(self.schedule_preview)
        self.hist.settingsChanged.connect(self.edited_distribution)

        status = QHBoxLayout()
        self.status = label('Choose a folder containing SEM images.', 'muted')
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        status.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setFixedSize(190, 8)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        status.addWidget(self.progress)
        body.addLayout(status)

    def refresh_compute_status(self):
        text, warning, detail = computing_device_status(self.config.device)
        self.compute_status.setText(text)
        self.compute_status.setStyleSheet('color: #89541c;' if warning else 'color: #0c7561;')
        self.compute_status.setToolTip(text + ('\n' + detail if detail else ''))
        if warning:
            self.compute_status.setText(text + ' | See CUDA guide' if detail and 'docs/CUDA.md' in detail else text)

    def message(self, text):
        self.status.setText(text)
        self.status.setToolTip(text)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if not self.busy and len(urls) == 1 and urls[0].isLocalFile() and Path(urls[0].toLocalFile()).is_dir():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not self.busy and len(urls) == 1 and urls[0].isLocalFile():
            self.open_folder(urls[0].toLocalFile())
            event.acceptProposedAction()

    def choose_folder(self):
        name = QFileDialog.getExistingDirectory(self, 'Image folder', str(self.folder_path or Path.home()))
        if name:
            self.open_folder(name)

    def open_folder(self, name):
        if not self.busy:
            self.folder.setText(str(name))
            self.scan_folder()

    def folder_edited(self):
        self.plot_timer.stop()
        self.scan_timer.start()
        self.refresh_actions()

    def scan_folder(self):
        self.scan_timer.stop()
        if self.busy:
            return
        text = self.folder.text().strip().strip('"')
        folder, paths = None, ()
        note = 'Choose a folder containing SEM images.'
        if text:
            try:
                folder = Path(text).expanduser().resolve()
                paths = tuple(list_input_images(folder))
                note = ('1 image ready for analysis.' if len(paths) == 1 else f'{len(paths)} images ready for analysis.') if paths else 'No supported images in this folder.'
            except (OSError, ValueError, RuntimeError):
                folder = None
                note = 'Could not read the image folder.'
        changed = (folder, paths) != (self.folder_path, self.image_paths)
        self.folder_path, self.image_paths = folder, paths
        self.folder.setToolTip(str(folder or ''))
        if not self.folder.hasFocus():
            self.folder.setCursorPosition(len(self.folder.text()))
        if changed:
            self.invalidate_pool()
            self.populate()
        if self.showing_results():
            done = sum(r.state != 'unprocessed' for r in self.run.images)
            self.progress.setRange(0, len(self.run.images))
            self.progress.setValue(done)
            note = f'Results available for {done} of {len(self.run.images)} images.'
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
        self.message(note)
        self.refresh_actions()
        self.schedule_preview()

    def showing_results(self):
        return self.run is not None and self.folder_path == self.run.settings.source

    def current_index(self):
        item = self.tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def set_state(self, item, idx):
        if idx is None:
            state = 'Not analysed'
        else:
            rec = self.run.images[idx]
            state = {'failed': 'Failed', 'unprocessed': 'Skipped',
                     'included': 'Included' if idx in self.selected else 'Excluded'}[rec.state]
        item.setText(1, state)
        item.setForeground(1, QColor(STATE_COLOUR[state]))
        item.setToolTip(1, self.run.images[idx].error if state == 'Failed' else state)

    def populate(self):
        current = self.tree.currentItem()
        last = current.data(0, Qt.ItemDataRole.UserRole+1) if current else None
        by_path = {r.path: i for i, r in enumerate(self.run.images)} if self.showing_results() else {}
        target = None
        with QSignalBlocker(self.tree):
            self.tree.clear()
            for p in sorted(set(self.image_paths) | set(by_path), key=str):
                item = QTreeWidgetItem([p.name])
                idx = by_path.get(p)
                item.setData(0, Qt.ItemDataRole.UserRole, idx)
                item.setData(0, Qt.ItemDataRole.UserRole+1, str(p))
                item.setToolTip(0, str(p))
                self.set_state(item, idx)
                self.tree.addTopLevelItem(item)
                if str(p) == last:
                    target = item
            if self.tree.topLevelItemCount():
                self.tree.setCurrentItem(target or self.tree.topLevelItem(0))
        self.update_count()
        self.show_image()

    def update_count(self):
        total = self.tree.topLevelItemCount()
        self.count.setText(str(total))
        if self.showing_results():
            self.included.setText(f'Included in pool: {len(self.selected)} / {total}')
        elif self.image_paths:
            self.included.setText('Select an image to preview it.')
        else:
            self.included.setText('PNG, JPEG, TIFF or BMP')

    def show_image(self, *_):
        item = self.tree.currentItem()
        idx = self.current_index()
        rec = self.run.images[idx] if idx is not None else None
        processed = rec is not None and rec.state == 'included'
        self.exclusion.clear()
        self.exclusion.hide()
        if not processed:
            with QSignalBlocker(self.head):
                self.head.setCurrentIndex(0)
        self.head.setEnabled(processed)
        if processed:
            self.view.load(rec.preview(HEAD_VIEWS[self.head.currentText()]))
            obs = rec.observables
            w, h = rec.manifest['width_px'], rec.manifest['height_px']
            self.detail.setText(f"{rec.path.name}  ·  {w} × {h} px  ·  {obs['gam_input_nms_count']:,} points in histograms")
            prefix = 'excluded_NMS_diameter_gt_250'
            count = obs[prefix]
            length = obs[prefix+'_projected_length_px']
            def pct(v):
                return f'{v:.4g}%' if math.isfinite(v) else 'n/a'
            share = pct(obs[prefix+'_count_percent'])
            share_len = pct(obs[prefix+'_projected_length_percent'])
            self.exclusion.setText(f"Excluded diameter > 250 px: {count:,} / {obs['saved_nms_count']:,} NMS points ({share})"
                                   f"  ·  Projected length: {length:.6g} px ({share_len})")
            self.exclusion.setStyleSheet('color: #b12229; font-weight: 600;' if count else 'color: #4a6379;')
            self.exclusion.show()
        elif item:
            p = Path(item.data(0, Qt.ItemDataRole.UserRole+1))
            self.view.load(p)
            pix = self.view.item.pixmap()
            dimensions = f'  ·  {pix.width()} × {pix.height()} px' if not pix.isNull() else ''
            state = 'Not analysed'
            if rec is not None:
                state = f'Analysis failed: {rec.error}' if rec.state == 'failed' else 'Skipped'
            self.detail.setText(f'{p.name}{dimensions}  ·  {state}')
        else:
            self.view.load(None)
            self.detail.setText('Images should be cropped to remove scale bars and annotations.')
        for b in (self.zoom, self.plus, self.minus):
            b.setEnabled(self.view.path is not None)
        self.refresh_actions()

    def zoom_text(self, text):
        with QSignalBlocker(self.zoom):
            if self.zoom.count() > 5:
                self.zoom.removeItem(5)
            if self.zoom.findText(text) == -1:
                self.zoom.addItem(text)
            self.zoom.setCurrentText(text)

    def zoom_preset(self, index):
        if index == 0:
            self.view.fit()
        elif index > 0:
            self.view.set_scale(float(self.zoom.itemText(index).strip('%'))/100)

    def toggle(self):
        idx = self.current_index()
        if self.busy or self.scan_timer.isActive() or idx is None or self.run.images[idx].state != 'included':
            return
        self.selected.symmetric_difference_update({idx})
        self.set_state(self.tree.currentItem(), idx)
        self.update_count()
        self.invalidate_pool()
        self.schedule_preview()
        self.refresh_actions()
        self.message(f'Included in pool: {len(self.selected)}' if self.selected else 'No images are included in the pool.')

    def refresh_actions(self):
        ready = not self.busy and not self.closing
        stable = ready and not self.scan_timer.isActive()
        for w in (self.folder, self.settings_button, self.browse, self.example):
            w.setEnabled(ready)
        self.save.setEnabled(bool(stable and self.showing_results() and self.selected))
        self.start.setEnabled(bool(stable and self.image_paths))
        self.start.setVisible(self.busy != 'analysis')
        self.stop_button.setVisible(self.busy == 'analysis')
        self.stop_button.setEnabled(not self.stop_requested.is_set())
        self.hist.form.setEnabled(ready)
        idx = self.current_index()
        self.toggle_button.setEnabled(bool(stable and idx is not None and self.run.images[idx].state == 'included'))
        self.toggle_button.setText('Include in pool' if idx is not None and idx not in self.selected
                                   and self.run.images[idx].state == 'included' else 'Exclude from pool')

    def show_settings(self):
        dialog = SettingsDialog(self, self.config)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config = dialog.settings
            self.refresh_compute_status()
            if self.run:
                self.message('Settings saved for the next analysis.')
            if not self.showing_results():
                self.hist.allow_gam(self.config.gam)
        dialog.deleteLater()

    def _launch(self, name, task, key=None):
        # A long plot (many angular bins) can still be finishing when the user
        # requests analysis or export. Let it release Matplotlib first.
        if self.job is not None:
            if name != 'plot':
                self.queued_action = (name, task, key)
            return
        job = Job(self, name, task, key)
        self.job = job
        job.progress.connect(self.progress_update, Qt.ConnectionType.QueuedConnection)
        job.finished.connect(self.finished, Qt.ConnectionType.QueuedConnection)
        job.start()

    def action(self, name, task, key=None):
        self.plot_timer.stop()
        self.busy = name
        self.refresh_actions()
        self._launch(name, task, key)

    def start_analysis(self):
        if self.busy or self.closing:
            return
        self.scan_folder()
        if not self.image_paths:
            return
        cfg = replace(self.config, source=self.folder_path)
        if not cfg.checkpoint.is_file():
            QMessageBox.warning(self, 'Model weights', 'Select FibreMorphNet_v1.pt in Settings.')
            return
        if not cfg.gam and self.hist.settings.gam:
            if QMessageBox.question(self, 'GAM unavailable',
                                    'These thresholds are outside GAM calibration. Run uncorrected analysis?'
                                    ) != QMessageBox.StandardButton.Yes:
                return
        if self.run and self.selected and self.signature() != self.exported:
            if QMessageBox.question(self, 'New analysis',
                                    'Start a new analysis and close the current unsaved results?'
                                    ) != QMessageBox.StandardButton.Yes:
                return
        self.stop_requested.clear()
        paths, stop = self.image_paths, self.stop_requested
        self.progress.setRange(0, 0)
        self.message('Loading inference module…')

        def analyse(notify):
            run = InferenceRun(cfg, image_paths=paths)
            try:
                run.analyse(notify, stop)
                return run
            except Exception:
                run.close()
                raise
        self.action('analysis', analyse)

    def progress_update(self, done, total, text):
        if self.busy == 'analysis':
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(done)
            if not self.stop_requested.is_set():
                self.message(text)

    def stop(self):
        if self.busy == 'analysis':
            self.stop_requested.set()
            self.message('Stopping after the current image…')
            self.refresh_actions()

    def finish_analysis(self, run):
        old = self.run
        self.run = run
        self.selected = {i for i, record in enumerate(run.images) if record.state == 'included'}
        self.exported = None
        self.last_export = None
        self.invalidate_pool()
        self.populate()
        failed = sum(rec.state == 'failed' for rec in run.images)
        done = failed + len(self.selected)
        self.progress.setRange(0, max(1, len(run.images)))
        self.progress.setValue(done)
        title = 'Analysis complete' if done == len(run.images) else 'Analysis stopped'
        device = 'CPU fallback after CUDA out of memory' if run.cuda_oom_fallback else run.engine.DEVICE.upper()
        self.message(f'{title}  ·  {len(self.selected)} processed  ·  {failed} failed  ·  {device}')
        if old is not None and old is not run:
            old.close()

    def signature(self):
        return (tuple(sorted(self.selected)), self.hist.settings)

    def edited_distribution(self):
        self.preview_key = None

    def invalidate_pool(self):
        self.generation += 1
        self.preview_key = None
        self.plot_timer.stop()
        self.hist.allow_gam(self.run.settings.gam if self.showing_results() else self.config.gam)
        self.hist.clear(self.pool_message())

    def pool_message(self):
        if not self.showing_results():
            return 'Run the analysis to see pooled histograms.'
        if not self.selected:
            return 'Include at least one processed image to see pooled histograms.'
        return 'Updating pooled histograms…'

    def tab_changed(self, *_):
        self.schedule_preview()

    def plot_key(self):
        if (self.tabs.currentWidget() != self.hist or not self.showing_results() or not self.selected
                or self.busy or self.scan_timer.isActive() or self.closing):
            return None
        return (self.generation, tuple(sorted(self.selected)), self.hist.request())

    def schedule_preview(self):
        if self.closing or self.tabs.currentWidget() != self.hist:
            return
        if not self.showing_results() or not self.selected:
            self.hist.clear(self.pool_message())
            return
        if self.hist.chart.image is None:
            self.hist.chart.placeholder(self.pool_message())
            self.preview_key = None
        if not self.busy:
            self.plot_timer.start()

    def render(self):
        key = self.plot_key()
        if key is None or self.job or self.preview_key == key:
            return
        run = self.run
        _, selection, request = key
        self._launch('plot', lambda _: draw_plot(run, selection, request), key)

    def request_export(self):
        if self.busy or self.scan_timer.isActive() or not self.showing_results() or not self.selected:
            return
        if not self.hist.commit():
            self.tabs.setCurrentWidget(self.hist)
            return
        dialog = ExportDialog(self, self.options)
        ok = dialog.exec() == QDialog.DialogCode.Accepted
        dialog.deleteLater()
        if ok:
            self.options = dialog.options
            initial = self.last_export.parent if self.last_export else self.folder_path
            if initial == HERE/'example':
                initial = Path.home()
            parent = QFileDialog.getExistingDirectory(self, 'Choose an output folder', str(initial))
            if parent:
                self.save_to(Path(parent))

    def save_to(self, parent):
        if self.busy or not self.showing_results() or not self.selected or not self.hist.commit():
            return
        snapshot = self.signature()
        selected, display = snapshot
        run, options = self.run, self.options.copy()
        self.message('Saving results for the current selection…')
        self.progress.setRange(0, 0)
        self.action('export', lambda _: run.export(selected, parent.resolve(), display, exports=options), snapshot)

    def finished(self):
        job = self.job
        self.job = None
        job.wait()
        job.deleteLater()
        if self.queued_action:
            action, self.queued_action = self.queued_action, None
            self._launch(*action)
            return
        self.busy = None
        if self.closing:
            if job.name == 'analysis' and job.value is not None:
                job.value.close()
            self.close()
            return
        if job.name == 'plot':
            if job.key == self.plot_key():
                self.preview_key = job.key
                if job.error:
                    self.hist.clear('Could not update pooled histograms.\n' + job.error)
                    self.message('Histogram preview failed.')
                else:
                    self.hist.display(job.value)
            else:
                self.schedule_preview()
            return
        if job.error:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.message('Operation failed.')
            err = QMessageBox(QMessageBox.Icon.Critical, 'FibreMorphNet', job.error, parent=self)
            err.setDetailedText(job.details)
            err.exec()
        elif job.name == 'analysis':
            self.finish_analysis(job.value)
        elif job.name == 'export':
            self.exported = job.key
            self.last_export = job.value
            self.message(f'Results saved in {job.value}')
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            QMessageBox.information(self, 'Results saved', str(job.value))
        self.refresh_actions()
        self.schedule_preview()

    def closeEvent(self, event):
        if self.job:
            event.ignore()
            if self.busy == 'export':
                self.message('Please wait for the export to finish.')
                return
            if self.busy == 'analysis' and not self.closing:
                if QMessageBox.question(self, 'Close FibreMorphNet',
                                        'Stop after the current image and close the application?'
                                        ) != QMessageBox.StandardButton.Yes:
                    return
                self.stop()
            self.closing = True
            self.plot_timer.stop()
            self.scan_timer.stop()
            self.refresh_actions()
            if self.job is None:
                QTimer.singleShot(0, self.close)
            return
        self.closing = True
        self.scan_timer.stop()
        self.plot_timer.stop()
        self.hist._live.stop()
        if self.run is not None:
            self.run.close()
            self.run = None
        event.accept()


def create_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        app.setStyle('Fusion')
        palette = app.style().standardPalette()
        palette.setColor(QPalette.ColorRole.Highlight, QColor('#117bac'))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor('white'))
        palette.setColor(QPalette.ColorRole.Base, QColor('white'))
        palette.setColor(QPalette.ColorRole.Window, QColor('#edf2f7'))
        palette.setColor(QPalette.ColorRole.WindowText, QColor('#172f46'))
        palette.setColor(QPalette.ColorRole.Text, QColor('#172f46'))
        palette.setColor(QPalette.ColorRole.Button, QColor('white'))
        app.setPalette(palette)
        font = QFont(app.font())
        if font.pointSizeF() < 9.5:
            font.setPointSizeF(9.5)
        app.setFont(font)
        app.setApplicationName('FibreMorphNet')
        app.setApplicationVersion(__version__)
        app.setWindowIcon(app_icon())
    return app


def main():
    if sys.platform == 'win32':
        try:
            from ctypes import windll
            windll.shell32.SetCurrentProcessExplicitAppUserModelID('FibreMorphNet.Desktop')
        except (AttributeError, OSError):
            pass
    app = create_app()
    window = Application()
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())

