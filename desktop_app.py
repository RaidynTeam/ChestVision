"""Run the native ChestVision interface or its packaged model worker."""
from pathlib import Path
import runpy
import sys


def main():
    if getattr(sys, "frozen", False):
        # The macOS bundle separates OpenCV's Python sources and native extension.
        # Its loader must search the extension directory before the app directory.
        sys.OpenCV_REPLACE_SYS_PATH_0 = True
    if len(sys.argv) > 1 and sys.argv[1] == "--inference-worker":
        sys.argv.pop(1)
        if sys.stdout is None or sys.stderr is None:
            log = Path(sys.argv[1]).with_suffix(".log")
            with log.open("a", encoding="utf-8") as stream:
                sys.stdout = sys.stderr = stream
                runpy.run_module("scripts.demo_worker", run_name="__main__")
        else:
            runpy.run_module("scripts.demo_worker", run_name="__main__")
        return 0

    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen
    from PySide6.QtWidgets import QApplication, QCheckBox, QProxyStyle, QPushButton, QStyle
    from qfluentwidgets import setThemeColor
    from desktop.window import MainWindow

    class DesktopStyle(QProxyStyle):
        def drawPrimitive(self, element, option, painter, widget=None):
            # Styled buttons already draw the focus border defined in style.qss.
            if element == QStyle.PrimitiveElement.PE_FrameFocusRect and isinstance(widget, QPushButton):
                return
            if element == QStyle.PrimitiveElement.PE_IndicatorCheckBox and isinstance(widget, QCheckBox):
                checked = bool(option.state & QStyle.StateFlag.State_On)
                enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
                rect = QRectF(option.rect).adjusted(.75, .75, -.75, -.75)
                side = min(rect.width(), rect.height())
                x, y = rect.center().x() - side / 2, rect.center().y() - side / 2
                box = QRectF(x, y, side, side)
                fill = ("#086bdc" if enabled else "#8695a6") if checked else ("#ffffff" if enabled else "#eff0f2")
                painter.save()
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.setBrush(QColor(fill))
                painter.setPen(QPen(QColor(fill if checked else "#8995a2"), 1))
                painter.drawRoundedRect(box, 3, 3)
                if checked:
                    path = QPainterPath(QPointF(x + side * .22, y + side * .50))
                    path.lineTo(x + side * .43, y + side * .70)
                    path.lineTo(x + side * .79, y + side * .31)
                    painter.setPen(QPen(QColor("#ffffff"), 1.65, Qt.PenStyle.SolidLine,
                                        Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                    painter.drawPath(path)
                painter.restore()
                return
            super().drawPrimitive(element, option, painter, widget)

    app = QApplication(sys.argv)
    app.setStyle(DesktopStyle())
    app.setApplicationName("ChestVision")
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "desktop/chestvision-icon.png")))
    app.setOrganizationName("ChestVision-425")
    setThemeColor("#086bdc", save=False)
    app.setStyleSheet((Path(__file__).parent / "desktop/style.qss").read_text(encoding="utf-8"))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
