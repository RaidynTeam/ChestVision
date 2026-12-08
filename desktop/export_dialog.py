"""Live export configuration and native save dialog."""
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QPointF, QSaveFile, QTimer, Qt, Signal
from PySide6.QtGui import QImageWriter, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout,
    QListWidget, QMessageBox, QPushButton, QRadioButton, QSizePolicy,
    QVBoxLayout, QWidget,
)
from qfluentwidgets import ComboBox, ScrollArea

from desktop.render import ARTICLE_1_LAYERS, ARTICLE_2_LAYERS, PANELS, comparison_image
from desktop.widgets import ImageView, label

FORMATS = {"PNG": "png", "Results ZIP": "zip", "Summary TXT": "txt"}
RESOLUTIONS = {"1920 × 1080": (1920, 1080), "1280 × 720": (1280, 720), "3840 × 2160": (3840, 2160)}


class ExportOverlay(QWidget):
    dismissed = Signal()

    def __init__(self, results, initial, parent=None):
        super().__init__(parent)
        self.results = results
        self.setObjectName("exportOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setAccessibleName("Export Comparison")
        self.preview = ImageView(export=True)
        self.preview_canvas = None
        self.timer = QTimer(self, singleShot=True, interval=35)
        self.timer.timeout.connect(self.refresh)

        overlay = QVBoxLayout(self)
        overlay.setContentsMargins(28, 24, 28, 24)
        card = QFrame(objectName="exportCard")
        overlay.addWidget(card, 1)
        panel = QVBoxLayout(card)
        panel.setContentsMargins(1, 1, 1, 1)
        panel.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(18, 12, 18, 12)
        self.cancel = QPushButton("Cancel")
        self.cancel.setFixedWidth(96)
        self.cancel.clicked.connect(lambda: self.dismissed.emit())
        header.addSpacing(self.cancel.width())
        heading = label("Export Comparison", "section")
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(heading, 1)
        header.addWidget(self.cancel)
        panel.addLayout(header)
        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        escape.activated.connect(self.dismissed.emit)

        columns = QHBoxLayout()
        columns.setSpacing(0)
        columns.setContentsMargins(8, 0, 8, 8)
        panel.addLayout(columns, 1)
        preview = QWidget(objectName="previewPane")
        preview.setMinimumWidth(320)
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(22, 18, 22, 22)
        title_row = QHBoxLayout()
        title_row.addWidget(label("Preview", "section"))
        title_row.addStretch()
        levels = {"Fit": 1, "150%": 1.5, "200%": 2}
        zoom = ComboBox()
        zoom.addItems(list(levels))
        zoom.setMinimumWidth(84)
        zoom.setAccessibleName("Preview zoom")
        zoom.currentTextChanged.connect(lambda value: self.preview.position(levels[value], QPointF(.5, .5)))
        title_row.addWidget(zoom)
        preview_layout.addLayout(title_row)
        preview_layout.addWidget(self.preview, 1)
        self.artifact = label("")
        self.artifact.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.artifact.setWordWrap(True)
        preview_layout.addWidget(self.artifact, 1)
        columns.addWidget(preview, 1)
        divider = QFrame(objectName="rule")
        divider.setFixedWidth(1)
        columns.addWidget(divider)

        side = QWidget(objectName="inspector")
        side.setFixedWidth(360)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        inspector_scroll = ScrollArea()
        inspector_scroll.setFrameShape(QFrame.Shape.NoFrame)
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inspector = QWidget(objectName="inspectorContent")
        options = QVBoxLayout(inspector)
        options.setContentsMargins(18, 18, 18, 18)
        options.setSpacing(12)
        self.format = self.dropdown(options, "Format", FORMATS, "PNG", self.update_format)
        self.png_controls = QWidget()
        png = QVBoxLayout(self.png_controls)
        png.setContentsMargins(0, 0, 0, 0)
        png.setSpacing(7)
        self.rule(png)
        png.addWidget(label("Include", "section"))
        self.included = {}
        includes = QHBoxLayout()
        includes.setSpacing(12)
        for name in ("Original X-ray", "Article 1", "Article 2"):
            checkbox = QCheckBox(name)
            checkbox.setChecked(name in initial.panels)
            checkbox.setEnabled(
                name == "Original X-ray" or
                ("dual_box" if name == "Article 1" else "hybridgnet") in results.available
            )
            checkbox.toggled.connect(self.toggle_panel)
            self.included[name] = checkbox
            includes.addWidget(checkbox)
        includes.addStretch()
        png.addLayout(includes)
        self.rule(png)
        png.addWidget(label("Panel order", "section"))
        self.order = QListWidget()
        self.order.setAccessibleName("Panel order")
        self.order.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.order.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.order.setFixedHeight(88)
        self.order.model().rowsMoved.connect(self.schedule)
        for name in initial.panels:
            self.order.addItem(name)
        png.addWidget(self.order)
        move = QHBoxLayout()
        self.move_up = QPushButton("Move up")
        self.move_up.clicked.connect(lambda: self.move_panel(-1))
        self.move_down = QPushButton("Move down")
        self.move_down.clicked.connect(lambda: self.move_panel(1))
        move.addWidget(self.move_up)
        move.addWidget(self.move_down)
        self.order.currentRowChanged.connect(self.update_order_actions)
        png.addLayout(move)
        png.addWidget(label("Layout", "section"))
        layout_picker = QWidget(objectName="layoutPicker")
        layout_picker.setAccessibleName("Layout")
        layout_choices = QHBoxLayout(layout_picker)
        layout_choices.setContentsMargins(0, 0, 0, 0)
        layout_choices.setSpacing(0)
        self.layout_mode = QButtonGroup(layout_picker)
        for value, name in (("Side by side", "layoutFirst"), ("Stacked", "layoutLast")):
            button = QRadioButton(value, objectName=name)
            self.layout_mode.addButton(button)
            button.setChecked(value == initial.layout)
            layout_choices.addWidget(button, 1)
        self.layout_mode.buttonToggled.connect(self.schedule)
        png.addWidget(layout_picker)
        self.rule(png)
        png.addWidget(label("Overlays", "section"))
        self.first = self.dropdown(png, "Article 1", ARTICLE_1_LAYERS, initial.article1, self.schedule, heading="secondary")
        self.second = self.dropdown(png, "Article 2", ARTICLE_2_LAYERS, initial.article2, self.schedule, heading="secondary")
        self.rule(png)
        preset = next((name for name, size in RESOLUTIONS.items() if size == initial.size), "1920 × 1080")
        self.resolution = self.dropdown(png, "Resolution", RESOLUTIONS, preset, self.schedule)
        self.titles = QCheckBox("Show panel titles")
        self.titles.setChecked(initial.titles)
        self.titles.toggled.connect(self.schedule)
        png.addWidget(self.titles)
        options.addWidget(self.png_controls)
        options.addStretch()
        inspector_scroll.setWidget(inspector)
        side_layout.addWidget(inspector_scroll, 1)
        actions = QHBoxLayout()
        actions.setContentsMargins(18, 8, 18, 16)
        actions.addStretch()
        self.save = QPushButton("Save…", objectName="primary")
        self.save.clicked.connect(self.save_file)
        actions.addWidget(self.save)
        side_layout.addLayout(actions)
        columns.addWidget(side)
        self.initial = initial
        self.update_format()

    @staticmethod
    def dropdown(layout, title, values, active, changed, *, heading="section"):
        caption = label(title, heading)
        combo = ComboBox()
        combo.addItems(list(values))
        combo.setCurrentText(active)
        combo.setAccessibleName(title)
        combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        combo.currentTextChanged.connect(changed)
        caption.setBuddy(combo)
        row = QVBoxLayout()
        row.setSpacing(5)
        row.addWidget(caption)
        row.addWidget(combo)
        layout.addLayout(row)
        return combo

    @staticmethod
    def rule(layout):
        rule = QFrame(objectName="rule")
        rule.setFixedHeight(1)
        layout.addSpacing(3)
        layout.addWidget(rule)
        layout.addSpacing(3)

    def schedule(self, *_):
        self.timer.start()

    def update_order_actions(self, *_):
        row = self.order.currentRow()
        self.move_up.setEnabled(row > 0)
        self.move_down.setEnabled(0 <= row < self.order.count() - 1)

    def move_panel(self, offset):
        index = self.order.currentRow()
        destination = index + offset
        if index >= 0 and 0 <= destination < self.order.count():
            self.order.insertItem(destination, self.order.takeItem(index))
            self.order.setCurrentRow(destination)
            self.schedule()

    def toggle_panel(self, *_):
        existing = [self.order.item(i).text() for i in range(self.order.count())]
        for index in reversed(range(self.order.count())):
            if not self.included[existing[index]].isChecked():
                self.order.takeItem(index)
        for name in PANELS:
            if name not in existing and self.included[name].isChecked():
                self.order.addItem(name)
        self.schedule()

    def update_format(self, *_):
        is_png = self.format.currentText() == "PNG"
        self.png_controls.setVisible(is_png)
        self.preview.setVisible(is_png)
        self.artifact.setVisible(not is_png)
        self.refresh()

    def settings(self):
        return replace(
            self.initial, panels=tuple(self.order.item(index).text() for index in range(self.order.count())),
            layout=self.layout_mode.checkedButton().text(), article1=self.first.currentText(),
            article2=self.second.currentText(),
            heart=False,
            titles=self.titles.isChecked(),
            size=RESOLUTIONS[self.resolution.currentText()],
        )

    def refresh(self):
        self.update_order_actions()
        fmt = self.format.currentText()
        if fmt == "PNG":
            settings = self.settings()
            self.first.setEnabled("Article 1" in settings.panels)
            self.second.setEnabled("Article 2" in settings.panels)
            self.save.setEnabled(bool(settings.panels))
            self.preview_canvas = comparison_image(self.results, settings)
            self.preview.set_image(self.preview_canvas)
        else:
            self.save.setEnabled(True)
            artifact = self.source_file(FORMATS[fmt])
            if fmt == "Summary TXT":
                self.artifact.setText(artifact.read_text(encoding="utf-8")[:1800])
            else:
                self.artifact.setText("Includes the input image, model masks, box and landmark coordinates, and the experiment summary.")

    def source_file(self, extension):
        suffix = "summary.txt" if extension == "txt" else "experiment.zip"
        return self.results.root / f"{self.results.root.name}-{suffix}"

    def save_file(self):
        extension = FORMATS[self.format.currentText()]
        stem = Path(self.results.report["filename"]).stem
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Export", f"{stem}-chestvision.{extension}", f"{extension.upper()} (*.{extension})",
        )
        if not filename:
            return
        target = Path(filename)
        if target.suffix.lower() != f".{extension}":
            target = target.with_name(target.name + f".{extension}")
        destination = QSaveFile(str(target))
        try:
            if not destination.open(QSaveFile.OpenModeFlag.WriteOnly):
                raise OSError(destination.errorString())
            if extension == "png":
                canvas = comparison_image(self.results, self.settings())
                writer = QImageWriter(destination, b"png")
                if not writer.write(canvas):
                    raise OSError(writer.errorString())
            else:
                with self.source_file(extension).open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        if destination.write(chunk) != len(chunk):
                            raise OSError(destination.errorString())
            if not destination.commit():
                raise OSError(destination.errorString())
        except OSError as error:
            destination.cancelWriting()
            QMessageBox.warning(self, "Could not save export", str(error))
            return
        self.dismissed.emit()
