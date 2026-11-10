"""加载遮罩 —— 耗时操作期间的用户反馈。

设计依据：问题记录 问题03 / 问题04

两个关键认知：
  1. 加载遮罩 ≠ 解决卡顿 —— 遮罩自己也渲染在 UI 线程，
     必须先把耗时任务搬走，遮罩才有意义。
  2. QWidget 子类用样式表设 background 不会生效 ——
     WA_StyledBackground 默认为 False（静默失效，不报错）。
     必须自己重写 paintEvent 才画得出来。
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer, QRect
from PyQt6.QtGui import QColor, QPainter, QFont
from PyQt6.QtWidgets import QWidget

from core import config as C


class LoadingOverlay(QWidget):
    """半透明遮罩 + 动态省略号。

    · 动态省略号：静态文字和卡死的界面长得一样，省略号在动才是「活着」的证据
    · 吞掉鼠标键盘事件：防止等待期间误触下层按钮
    · 首帧到达才撤除：不用固定延时，打开慢时不会提前撤掉
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._message = "正在处理"
        self._r, self._g, self._b = C.UI.OVERLAY_COLOR_RGB
        self._alpha = C.UI.OVERLAY_ALPHA
        self._dots = 0
        self._timer = QTimer(self)
        self._timer.setInterval(C.UI.OVERLAY_ELLIPSIS_MS)
        self._timer.timeout.connect(self._tick)

        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

    # --------------------------------------------------------
    def show_message(self, text: str) -> None:
        self._message = text
        if self.parent() is not None:
            self.setGeometry(self.parent().rect())
        self.raise_()
        self.show()
        self.setFocus()
        self._dots = 0
        self._timer.start()
        self.update()

    def stop(self) -> None:
        self._timer.stop()
        self.hide()

    def set_overlay_color(self, rgb: tuple[int, int, int] | None = None,
                          alpha: int | None = None) -> None:
        """运行时调整遮罩颜色（问题04 沉淀的入口）。"""
        if rgb is not None:
            self._r, self._g, self._b = rgb
        if alpha is not None:
            self._alpha = int(max(0, min(255, alpha)))
        self.update()

    # --------------------------------------------------------
    def _tick(self) -> None:
        self._dots = (self._dots + 1) % 4
        self.update()

    def resizeEvent(self, event):  # noqa: D102
        if self.parent() is not None:
            self.setGeometry(self.parent().rect())
        super().resizeEvent(event)

    # --------------------------------------------------------
    def paintEvent(self, event):  # noqa: D102
        """★ 关键：自己画背景，不走样式表。

        QWidget 子类的样式表 background 默认不绘制（WA_StyledBackground=False），
        paintEvent 是控件绘制自己的唯一权威入口。
        """
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(self._r, self._g, self._b, self._alpha))

        text = self._message + "." * self._dots
        painter.setPen(QColor(255, 255, 255))
        font = QFont()
        font.setPointSize(20)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)

        # 提示行
        font2 = QFont()
        font2.setPointSize(11)
        painter.setFont(font2)
        painter.setPen(QColor(200, 200, 210))
        sub = QRect(self.rect().x(), self.rect().center().y() + 40,
                    self.rect().width(), 30)
        painter.drawText(sub, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                         "设备正在初始化，请稍候（不要重复点击）")
        painter.end()

    # --------------------------------------------------------
    # 吞掉事件
    # --------------------------------------------------------
    def mousePressEvent(self, event):  # noqa: D102
        event.accept()

    def mouseReleaseEvent(self, event):  # noqa: D102
        event.accept()

    def mouseMoveEvent(self, event):  # noqa: D102
        event.accept()

    def keyPressEvent(self, event):  # noqa: D102
        event.accept()

    def wheelEvent(self, event):  # noqa: D102
        event.accept()
