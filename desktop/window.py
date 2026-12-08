"""ChestVision's native desktop workflow."""
import logging
import json
import time
from shutil import move
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QPointF, QRectF, QSaveFile, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QStackedLayout, QStackedWidget, QVBoxLayout, QWidget, QScrollArea,
)

from desktop.export_dialog import ExportOverlay
from desktop.inference import InferenceJob
from desktop.render import (
    BINARY_MASK, PANELS, ExportOptions, ResultImages, image_from_rgb, original_image,
)
from desktop.widgets import ImageView, label

LOGGER = logging.getLogger(__name__)
STEPS = {
    "prepared": "Image validation",
    "hybrid": "Article 2 · HybridGNet",
    "sam": "Article 1 · YOLOv5 + SAM",
    "finishing": "Building comparison",
}
RECENTS = Path.home() / "Library" / "Application Support" / "ChestVision" / "recents.json"


class ComparisonPage(QWidget):
    def __init__(self, choose, export, parent=None):
        super().__init__(parent)
        self.results = None
        self.views = {}
        self.groups = {}
        self.options = ExportOptions()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        toolbar = QFrame(objectName="toolbar")
        actions = QHBoxLayout(toolbar)
        actions.setContentsMargins(16, 8, 16, 8)
        browse = QPushButton("Home", objectName="homeButton")
        browse.clicked.connect(lambda: self.window().pages.setCurrentWidget(self.window().home))
        self.filename = label("", "filename")
        self.filename.setAlignment(Qt.AlignmentFlag.AlignCenter)
        save = QPushButton("Export…", objectName="primary")
        save.clicked.connect(export)
        actions.addWidget(browse)
        actions.addWidget(self.filename, 1)
        actions.addWidget(save)
        layout.addWidget(toolbar)
        body = QHBoxLayout()
        body.setSpacing(0)

        for name, subtitle in zip(PANELS, ("YOLOv5 + SAM ViT-B", "", "HybridGNet"), strict=True):
            panel = QFrame(objectName="viewerPanel")
            column = QVBoxLayout(panel)
            column.setContentsMargins(10, 12, 10, 10)
            column.setSpacing(9)
            header = QWidget()
            header.setFixedHeight(58)
            title = QVBoxLayout(header)
            title.setContentsMargins(0, 0, 0, 0)
            title.setSpacing(0)
            heading = label("Original" if name == "Original X-ray" else name, "panelTitle")
            heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.addWidget(heading)
            if subtitle:
                model = label(subtitle, "secondary")
                model.setAlignment(Qt.AlignmentFlag.AlignCenter)
                title.addWidget(model)
            title.addStretch()
            column.addWidget(header)
            viewer = ImageView()
            viewer.setAccessibleName(name)
            viewer.view_changed.connect(lambda zoom, center, changed=viewer: self.sync_views(changed, zoom, center))
            self.views[name] = viewer
            column.addWidget(viewer, 1)
            controls = QWidget()
            controls.setFixedHeight(36)
            row = QHBoxLayout(controls)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            row.addStretch()
            if name == "Article 1":
                self.layers(name, ("Boxes", "Mask", "Binary Mask"), ("Boxes", "Final mask", BINARY_MASK), 1, row)
            elif name == "Article 2":
                self.layers(name, ("Landmarks", "Mask", "Binary Mask"), ("Landmarks", "Mask", BINARY_MASK), 1, row)
            row.addStretch()
            column.addWidget(controls)
            body.addWidget(panel, 1)

        layout.addLayout(body, 1)
        footer = QFrame(objectName="footer")
        footer_row = QVBoxLayout(footer)
        footer_row.setContentsMargins(16, 8, 16, 8)
        self.warning = label("", "notice")
        self.warning.setWordWrap(True)
        self.warning.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer_row.addWidget(self.warning)
        layout.addWidget(footer)

    def layers(self, name, titles, values, active, row):
        group = QButtonGroup(self)
        self.groups[name] = group
        for index, (title, value) in enumerate(zip(titles, values, strict=True)):
            button = QPushButton(title, objectName="segment")
            button.setProperty("layer", value)
            button.setCheckable(True)
            group.addButton(button, index)
            button.setChecked(index == active)
            row.addWidget(button)
        group.idClicked.connect(self.render_panels)

    def sync_views(self, changed, zoom, center):
        for view in self.views.values():
            if view is not changed:
                view.position(zoom, center)

    def display(self, results):
        self.results = results
        self.filename.setText(results.report["filename"])
        self.filename.setToolTip(results.report["filename"])
        self.groups["Article 1"].button(1).setChecked(True)
        self.groups["Article 2"].button(1).setChecked(True)
        self.render_panels()
        for view in self.views.values():
            view.position(1., QPointF(.5, .5))

        messages = []
        dual = results.available.get("dual_box", {})
        if not dual:
            messages.append("Article 1 did not produce a result.")
        elif dual.get("detection_status") != "complete":
            messages.append("Article 1 could not find both lung boxes.")
        if "hybridgnet" not in results.available:
            messages.append("Article 2 did not produce a result.")
        self.warning.setText(" ".join(messages))
        self.warning.setVisible(bool(messages))
        for name, key in (("Article 1", "dual_box"), ("Article 2", "hybridgnet")):
            for button in self.groups[name].buttons():
                button.setEnabled(key in results.available)

    def render_panels(self, *_):
        if self.results is None:
            return
        article1 = self.groups["Article 1"].checkedButton().property("layer")
        article2 = self.groups["Article 2"].checkedButton().property("layer")
        panels = tuple(name for name, key in zip(PANELS, ("dual_box", None, "hybridgnet"), strict=True)
                       if key is None or key in self.results.available)
        self.options = ExportOptions(panels=panels, article1=article1, article2=article2)
        for name, layer in zip(PANELS, (article1, "", article2), strict=True):
            self.views[name].set_image(self.results.image(name, layer))


def radiograph(width, height):
    preview = label("", "radiograph")
    preview.setFixedSize(width, height)
    preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return preview


def show_radiograph(preview, pixmap, *, corner_radius=0):
    if pixmap.isNull():
        preview.clear()
        return
    scale = preview.devicePixelRatioF()
    image = pixmap.scaled(preview.size() * scale, Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)
    if corner_radius:
        rounded = QPixmap(image.size())
        rounded.fill(Qt.GlobalColor.transparent)
        painter = QPainter(rounded)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        radius = corner_radius * scale
        clip.addRoundedRect(QRectF(rounded.rect()), radius, radius)
        painter.fillPath(clip, Qt.GlobalColor.black)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.drawPixmap(0, 0, image)
        painter.end()
        image = rounded
    image.setDevicePixelRatio(scale)
    preview.setPixmap(image)

def workspace_column(page):
    outer = QVBoxLayout(page)
    outer.setContentsMargins(24, 20, 24, 20)
    surface = QWidget(objectName="workspaceSurface")
    scroll = QScrollArea(objectName="workspaceScroll")
    scroll.viewport().setObjectName("workspaceViewport")
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(surface)
    outer.addWidget(scroll, 1)
    column = QVBoxLayout(surface)
    column.setContentsMargins(12, 4, 12, 4)
    column.setSpacing(14)
    return column


class ProcessingPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("processingOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        overlay = QVBoxLayout(self)
        overlay.setContentsMargins(24, 24, 24, 24)
        card = QFrame(objectName="processingCard")
        card.setFixedWidth(756)
        overlay.addWidget(card, 0, Qt.AlignmentFlag.AlignCenter)
        column = QVBoxLayout(card)
        column.setContentsMargins(26, 22, 26, 24)
        column.setSpacing(18)

        header = QHBoxLayout()
        header.setSpacing(0)
        self.cancel = QPushButton("Cancel")
        self.cancel.setFixedWidth(112)
        header.addSpacing(self.cancel.width())
        heading = label("Processing Image", "section")
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(heading, 1)
        header.addWidget(self.cancel)
        column.addLayout(header)

        content = QGridLayout()
        content.setHorizontalSpacing(28)
        content.setVerticalSpacing(7)
        content.setColumnStretch(1, 1)
        preview_panel = QWidget()
        preview = QVBoxLayout(preview_panel)
        preview.setContentsMargins(0, 0, 0, 0)
        preview.setSpacing(6)
        self.preview_bounds = QSize(282, 300)
        self.image = radiograph(self.preview_bounds.width(), self.preview_bounds.height())
        self.image.setObjectName("processingPreview")
        self.image.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        preview.addWidget(self.image)
        self.filename = label("", "secondary")
        self.filename.setFixedWidth(self.image.width())
        self.filename.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.addWidget(self.filename)
        content.addWidget(preview_panel, 1, 0, Qt.AlignmentFlag.AlignTop)
        progress_panel = QWidget()
        progress_panel.setFixedHeight(self.image.height())
        timeline = QVBoxLayout(progress_panel)
        timeline.setContentsMargins(0, 0, 0, 0)
        timeline.setSpacing(7)
        self.progress_value = label("0%", "secondary")
        self.progress_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        content.addWidget(self.progress_value, 0, 1)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Processing progress")
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        timeline.addWidget(self.progress)
        timeline.addSpacing(5)
        self.steps = {}
        for step, name in STEPS.items():
            row = QFrame(objectName="timelineRow")
            layout = QHBoxLayout(row)
            layout.setContentsMargins(10, 4, 10, 4)
            marker = label("○", "timelineMarker")
            marker.setFixedWidth(26)
            marker.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title = label(name)
            elapsed = label("—")
            elapsed.setMinimumWidth(60)
            elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(marker)
            layout.addWidget(title, 1)
            layout.addWidget(elapsed)
            timeline.addWidget(row, 1)
            self.steps[step] = row, marker, elapsed
        content.addWidget(progress_panel, 1, 1, Qt.AlignmentFlag.AlignTop)
        column.addLayout(content)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.tick)

    def begin(self, name, image, started):
        self.filename.setText(self.filename.fontMetrics().elidedText(
            name, Qt.TextElideMode.ElideMiddle, self.filename.width(),
        ))
        self.filename.setToolTip(name)
        self.image.setToolTip(name)
        fitted = image.size().scaled(self.preview_bounds, Qt.AspectRatioMode.KeepAspectRatio)
        self.image.setFixedHeight(max(1, fitted.height()))
        show_radiograph(self.image, QPixmap.fromImage(image))
        self.cancel.setText("Cancel")
        self.active = {"prepared": started}
        self.finished_steps = set()
        self.progress.setValue(0)
        self.progress_value.setText("0%")
        for key in STEPS:
            self.set_state(key, "waiting")
            self.steps[key][2].setText("—")
        self.set_state("prepared", "running")
        self.cancel.setEnabled(True)
        self.timer.start()

    def update_stage(self, stage, timestamp):
        if stage == "prepared":
            self.finish_step(stage, timestamp)
        elif stage in ("hybrid", "sam", "finishing"):
            self.active[stage] = timestamp
            self.set_state(stage, "running")
        elif stage.endswith(("_done", "_failed")):
            key, outcome = stage.rsplit("_", 1)
            if key in self.steps:
                self.finish_step(key, timestamp, failed=outcome == "failed")

    def finish_step(self, key, timestamp, *, failed=False):
        started = self.active.pop(key, timestamp)
        self.steps[key][2].setText(self.duration(timestamp - started))
        self.set_state(key, "failed" if failed else "done")
        self.finished_steps.add(key)
        percent = round(100 * len(self.finished_steps) / len(STEPS))
        self.progress.setValue(percent)
        self.progress_value.setText(f"{percent}%")

    def set_state(self, key, state):
        row, marker, _ = self.steps[key]
        marker.setText({"waiting": "○", "running": "●", "done": "✓", "failed": "!"}[state])
        row.setProperty("status", state)
        for widget in (row, *row.findChildren(QLabel)):
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()

    @staticmethod
    def duration(seconds):
        return f"{max(0, seconds):.1f} s"

    def tick(self):
        now = time.monotonic()
        for key, started in self.active.items():
            self.steps[key][2].setText(self.duration(now - started))


def folder_icon(color):
    pixmap = QPixmap(96, 96)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(2, 2)
        painter.setPen(QPen(QColor(color), 1.5, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        outline = QPainterPath(QPointF(3, 17))
        outline.lineTo(3, 6)
        outline.quadTo(3, 4, 5, 4)
        outline.lineTo(10, 4)
        outline.lineTo(13, 7)
        outline.lineTo(19, 7)
        outline.quadTo(21, 7, 21, 9)
        outline.lineTo(21, 10)
        outline.lineTo(7, 10)
        outline.lineTo(3, 18)
        outline.lineTo(19, 18)
        outline.lineTo(23, 10)
        painter.drawPath(outline)
    return QIcon(pixmap)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ChestVision")
        self.resize(1240, 840)
        self.setMinimumSize(900, 600)
        surface = QWidget()
        self.layers = QStackedLayout(surface)
        self.layers.setStackingMode(QStackedLayout.StackingMode.StackAll)
        self.layers.setContentsMargins(0, 0, 0, 0)
        self.pages = QStackedWidget()
        self.layers.addWidget(self.pages)
        self.setCentralWidget(surface)
        self.last_folder = ""
        self.results = None
        self.export_overlay = None
        self.job = None
        self.pending_workspace = None
        self.closing = False
        self.steps = ProcessingPage()
        self.layers.addWidget(self.steps)
        self.steps.hide()
        self.steps.cancel.clicked.connect(self.cancel_run)
        self.comparison = ComparisonPage(self.open_image, self.open_export, self)
        self.recents = self.load_recents()
        self.home = self.home_page()
        for page in (self.home, self.comparison):
            self.pages.addWidget(page)
        self.pages.setCurrentWidget(self.home)

    def load_recents(self):
        try:
            entries = json.loads(RECENTS.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            entries = []
        return [entry for entry in entries if Path(entry.get("result", "")).is_dir()
                and (Path(entry["result"]) / "evaluation.json").is_file()][:20]

    def save_recents(self):
        RECENTS.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(self.recents[:20], indent=2) + "\n").encode("utf-8")
        destination = QSaveFile(str(RECENTS))
        if not destination.open(QSaveFile.OpenModeFlag.WriteOnly):
            raise OSError(destination.errorString())
        if destination.write(payload) != len(payload):
            destination.cancelWriting()
            raise OSError(destination.errorString())
        if not destination.commit():
            raise OSError(destination.errorString())

    def home_page(self):
        page = QWidget(objectName="workspacePage")
        column = workspace_column(page)
        brand = QHBoxLayout()
        brand.setSpacing(10)
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(QSize(68, 68), self.devicePixelRatioF()))
        brand.addWidget(icon, 0, Qt.AlignmentFlag.AlignVCenter)
        brand.addWidget(label("ChestVision", "workspaceTitle"), 1, Qt.AlignmentFlag.AlignVCenter)
        self.header_import = QPushButton("Import new image", objectName="importReview")
        self.header_import.setIcon(folder_icon("#075daa"))
        self.header_import.setIconSize(QSize(19, 19))
        self.header_import.setMinimumHeight(44)
        self.header_import.clicked.connect(self.open_image)
        brand.addWidget(self.header_import, 0, Qt.AlignmentFlag.AlignVCenter)
        column.addLayout(brand)
        shortcut = QShortcut(QKeySequence.StandardKey.Open, page)
        shortcut.activated.connect(self.open_image)

        self.empty_import = QFrame(objectName="emptyImport")
        empty_card = QVBoxLayout(self.empty_import)
        empty_card.setContentsMargins(20, 26, 20, 26)
        empty_card.setSpacing(10)
        centered = Qt.AlignmentFlag.AlignHCenter
        folder = QLabel()
        folder.setPixmap(folder_icon("#526879").pixmap(QSize(52, 52), self.devicePixelRatioF()))
        empty_card.addWidget(folder, 0, centered)
        empty_card.addWidget(label("Import new image", "emptyImportTitle"), 0, centered)
        empty_card.addWidget(label("Choose a chest X-ray in PNG or JPEG format.", "secondary"), 0, centered)
        choose = QPushButton("Choose image…", objectName="primary")
        choose.setMinimumHeight(40)
        choose.setMinimumWidth(146)
        choose.clicked.connect(self.open_image)
        empty_card.addSpacing(6)
        empty_card.addWidget(choose, 0, centered)
        column.addWidget(self.empty_import)

        self.featured = QFrame(objectName="featuredReview")
        card = QVBoxLayout(self.featured)
        card.setContentsMargins(16, 14, 16, 14)
        card.setSpacing(12)
        card.addWidget(label("Continue reviewing", "section"))
        self.feature_name = label("", "secondary")
        self.feature_name.setWordWrap(True)
        card.addWidget(self.feature_name)

        panels = QHBoxLayout()
        panels.setSpacing(18)
        self.feature_original = radiograph(146, 132)
        self.feature_original.setObjectName("featuredRadiograph")
        self.feature_original.setAccessibleName("Original X-ray")
        panels.addWidget(self.feature_original, 0, Qt.AlignmentFlag.AlignBottom)
        self.feature_results = {}
        for name in ("Article 1", "Article 2"):
            preview = radiograph(128, 132)
            preview.setObjectName("featuredRadiograph")
            preview.setAccessibleName(f"{name} binary mask")
            self.feature_results[name] = preview
            panels.addWidget(preview, 0, Qt.AlignmentFlag.AlignBottom)
        panels.addStretch()
        self.latest = QPushButton("Open results  →", objectName="primary")
        self.latest.clicked.connect(lambda: self.open_recent(self.recents[0]) if self.recents else None)
        card.addLayout(panels)
        card.addWidget(self.latest, 0, Qt.AlignmentFlag.AlignRight)
        column.addWidget(self.featured)

        recent_section = QWidget()
        recents = QVBoxLayout(recent_section)
        recents.setContentsMargins(0, 0, 0, 0)
        recents.setSpacing(10)
        recents.addWidget(label("Recents", "section"))
        recent_panel = QFrame(objectName="recentPanel")
        self.recent_layout = QVBoxLayout(recent_panel)
        self.recent_layout.setContentsMargins(12, 0, 12, 0)
        self.recent_layout.setSpacing(0)
        recents.addWidget(recent_panel)
        column.addWidget(recent_section)
        column.addStretch()
        self.refresh_recents()
        return page

    def refresh_recents(self):
        while self.recent_layout.count():
            self.recent_layout.takeAt(0).widget().deleteLater()
        has_recents = bool(self.recents)
        self.featured.setVisible(has_recents)
        self.header_import.setVisible(has_recents)
        self.empty_import.setVisible(not has_recents)
        for preview in self.feature_results.values():
            preview.hide()
        if not self.recents:
            empty = label("No completed reviews yet.", "secondary")
            empty.setMinimumHeight(56)
            self.recent_layout.addWidget(empty)
            return
        entry = self.recents[0]
        self.feature_name.setText(f"{entry['filename']} · {entry.get('processed', 'Saved review')}")
        self.feature_original.clear()
        try:
            results = ResultImages(Path(entry["result"]))
            show_radiograph(self.feature_original, QPixmap.fromImage(results.image("Original X-ray")), corner_radius=8)
            for name, engine in (("Article 1", "dual_box"), ("Article 2", "hybridgnet")):
                if engine in results.available:
                    preview = self.feature_results[name]
                    show_radiograph(preview, QPixmap.fromImage(results.image(name, BINARY_MASK)), corner_radius=8)
                    preview.show()
        except (OSError, ValueError, KeyError, TypeError, StopIteration, RuntimeError):
            LOGGER.warning("Could not load the latest review previews", exc_info=True)
        for index, entry in enumerate(self.recents):
            if index:
                line = QFrame(objectName="recentDivider")
                line.setFixedHeight(1)
                self.recent_layout.addWidget(line)
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(4, 7, 4, 7)
            action_height = 34
            thumbnail = radiograph(52, 48)
            source = next((Path(entry["result"]) / "original").glob("input.*"), None)
            if source:
                show_radiograph(thumbnail, QPixmap(str(source)))
            layout.addWidget(thumbnail)
            details = QVBoxLayout()
            details.setSpacing(2)
            name = label(entry["filename"], "recentName")
            name.setWordWrap(True)
            details.addWidget(name)
            details.addWidget(label(entry.get("processed", "Saved review"), "secondary"))
            layout.addLayout(details)
            status = label("✓ Completed", "recentStatus")
            status.setFixedHeight(action_height)
            status.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(status, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addStretch(1)
            remove = QPushButton("Delete", objectName="recentRemove")
            remove.setToolTip("Remove from Recents")
            remove.setAccessibleName(f"Remove {entry['filename']} from Recents")
            remove.clicked.connect(lambda _, selected=entry: self.remove_recent(selected))
            remove.setFixedHeight(action_height)
            layout.addWidget(remove, 0, Qt.AlignmentFlag.AlignVCenter)
            button = QPushButton("Open", objectName="recentOpen")
            button.setAccessibleName(f"Open results for {entry['filename']}")
            button.clicked.connect(lambda _, selected=entry: self.open_recent(selected))
            button.setFixedHeight(action_height)
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
            self.recent_layout.addWidget(row)

    def remove_recent(self, entry):
        previous = self.recents
        self.recents = [item for item in previous if item is not entry]
        try:
            self.save_recents()
        except OSError as error:
            self.recents = previous
            QMessageBox.warning(self, "Could not remove review", str(error))
            return
        self.refresh_recents()

    def open_recent(self, entry):
        try:
            results = ResultImages(Path(entry["result"]))
            self.comparison.display(results)
            self.results = results
            self.pages.setCurrentWidget(self.comparison)
        except (OSError, ValueError, KeyError) as error:
            QMessageBox.warning(self, "Could not open saved result", str(error))
            self.recents.remove(entry)
            self.save_recents()
            self.refresh_recents()

    def open_image(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open a Chest X-ray", self.last_folder,
                                                   "Chest X-ray images (*.png *.jpg *.jpeg)")
        if filename:
            self.start_image(Path(filename))

    def start_image(self, path):
        if self.job is not None:
            return
        started = time.monotonic()
        try:
            if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                raise ValueError("Choose a PNG or JPEG file.")
            preview = image_from_rgb(original_image(path))
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "Could not open image", str(error))
            return
        self.last_folder = str(path.parent)
        self.pending_workspace = TemporaryDirectory(prefix="chestvision-")
        self.steps.begin(path.name, preview, started)
        self.pages.setCurrentWidget(self.home)
        self.pages.setEnabled(False)
        self.steps.show()
        self.layers.setCurrentWidget(self.steps)
        self.steps.cancel.setFocus()
        self.job = InferenceJob(path, Path(self.pending_workspace.name), self)
        self.job.progress_events.stage.connect(self.steps.update_stage)
        self.job.finished_run.connect(self.show_results)
        self.job.failed.connect(self.show_error)
        self.job.cancelled.connect(self.restore_page)
        self.job.finished.connect(self.dispose_job)
        self.job.start()

    def cancel_run(self):
        if self.job is not None:
            self.steps.cancel.setEnabled(False)
            self.steps.cancel.setText("Cancelling…")
            self.job.cancel.set()

    def hide_processing(self):
        self.steps.timer.stop()
        self.layers.setCurrentWidget(self.pages)
        self.steps.hide()
        self.pages.setEnabled(True)

    def restore_page(self):
        self.hide_processing()
        self.pages.setCurrentWidget(self.home)

    def show_results(self, root):
        if self.closing:
            return
        try:
            results = ResultImages(root)
            if not any(key in results.available for key in ("hybridgnet", "dual_box")):
                errors = results.report.get("errors", ())
                local_log = root / "worker-local-errors.json"
                detail = ""
                if local_log.is_file():
                    import json
                    detail = "\n".join(error.get("error", "") for error in json.loads(local_log.read_text(encoding="utf-8")))
                raise ValueError(detail or "\n".join(error["error"] for error in errors) or "No segmentation was produced.")
            saved_root = RECENTS.parent / "reviews" / root.name
            saved_root.parent.mkdir(parents=True, exist_ok=True)
            move(root, saved_root)
            root = saved_root
            results.root = root
            self.comparison.display(results)
        except Exception as error:
            LOGGER.exception("Could not display segmentation")
            self.show_error(str(error))
            return
        self.steps.finish_step("finishing", time.monotonic())
        self.hide_processing()
        self.results = results
        self.recents = [entry for entry in self.recents if entry.get("result") != str(root)]
        self.recents.insert(0, {
            "filename": results.report["filename"], "result": str(root),
            "processed": time.strftime("%b %d · %H:%M"),
        })
        self.save_recents()
        self.refresh_recents()
        self.pages.setCurrentWidget(self.comparison)

    def show_error(self, message):
        self.restore_page()
        if not self.closing:
            QMessageBox.warning(self, "Segmentation failed", message)

    def dispose_job(self):
        self.job.deleteLater()
        self.job = None
        if self.pending_workspace is not None:
            self.pending_workspace.cleanup()
            self.pending_workspace = None
        if self.closing:
            self.close()

    def open_export(self):
        if self.results is None or self.export_overlay is not None:
            return
        overlay = ExportOverlay(self.results, self.comparison.options)
        self.export_overlay = overlay
        overlay.dismissed.connect(self.close_export)
        self.layers.addWidget(overlay)
        self.pages.setEnabled(False)
        self.layers.setCurrentWidget(overlay)
        overlay.cancel.setFocus()

    def close_export(self):
        overlay = self.export_overlay
        if overlay is None:
            return
        self.export_overlay = None
        self.layers.setCurrentWidget(self.pages)
        overlay.hide()
        self.layers.removeWidget(overlay)
        overlay.deleteLater()
        self.pages.setEnabled(True)

    def closeEvent(self, event):
        if self.job is not None:
            self.closing = True
            self.cancel_run()
            event.ignore()
            return
        super().closeEvent(event)
