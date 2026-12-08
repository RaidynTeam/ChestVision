"""Small reusable widgets for the desktop comparison."""
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QGraphicsScene, QGraphicsView, QLabel


def label(text, style=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    if style:
        widget.setObjectName(style)
    return widget


class ImageView(QGraphicsView):
    view_changed = Signal(float, QPointF)

    def __init__(self, *, export=False, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.photo = self.scene().addPixmap(QPixmap())
        self.zoom = 1.0
        self.center = QPointF(.5, .5)
        self.updating = False
        self.setObjectName("exportCanvas" if export else "imageCanvas")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.horizontalScrollBar().valueChanged.connect(self.scrolled)
        self.verticalScrollBar().valueChanged.connect(self.scrolled)

    def set_image(self, image: QImage):
        self.updating = True
        self.photo.setPixmap(QPixmap.fromImage(image))
        self.setSceneRect(self.photo.boundingRect())
        self.updating = False
        self.position(self.zoom, self.center)

    def position(self, zoom, center, *, emit=False):
        bounds = self.sceneRect()
        if bounds.isEmpty():
            return
        self.updating = True
        self.zoom, self.center = zoom, QPointF(center)
        self.resetTransform()
        available = self.viewport().rect().adjusted(2, 2, -2, -2)
        scale = max(.01, min(available.width() / bounds.width(), available.height() / bounds.height())) * zoom
        self.scale(scale, scale)
        self.centerOn(center.x() * bounds.width(), center.y() * bounds.height())
        self.updating = False
        if emit:
            self.view_changed.emit(self.zoom, self.center)

    def scrolled(self):
        bounds = self.sceneRect()
        if self.updating or bounds.isEmpty():
            return
        center = self.mapToScene(self.viewport().rect().center())
        self.center = QPointF(center.x() / bounds.width(), center.y() / bounds.height())
        self.view_changed.emit(self.zoom, self.center)

    def reset_view(self):
        self.position(1.0, QPointF(.5, .5), emit=True)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if not delta or self.sceneRect().isEmpty():
            super().wheelEvent(event)
            return
        bounds = self.sceneRect()
        cursor = self.mapToScene(event.position().toPoint())
        pointer = QPointF(cursor.x() / bounds.width(), cursor.y() / bounds.height())
        zoom = min(6., max(1., self.zoom * 1.20 ** (delta / 120)))
        center = pointer + (self.center - pointer) * (self.zoom / zoom)
        self.position(zoom, center if zoom > 1 else QPointF(.5, .5), emit=True)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.reset_view()
        event.accept()

    def resizeEvent(self, event):
        self.updating = True
        super().resizeEvent(event)
        self.updating = False
        self.position(self.zoom, self.center)
