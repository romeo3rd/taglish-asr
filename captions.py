"""Windows desktop UI for local Taglish speech recognition."""

import math
import sys
from threading import Event
from time import monotonic

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap, QTextCursor
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QStackedWidget, QTextEdit, QVBoxLayout, QWidget,
)

from audio_sources import SAMPLES, microphone, microphones, replay, sample_audio, sd
from live_asr import Captioner, load_recognizer


MINT = "#77edd0"
WHITE = "#f1f6fc"
MUTED = "#b0bdcc"
DARK = "#102620"
ERROR = "#ffa69b"
PATHS = {
    "mic": '<rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v4m-4 0h8"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/>',
    "play": '<path d="M6 4q0-1 1-.5L20 11.4q1 .6 0 1.2L7 20.5q-1 .5-1-.5Z" fill="currentColor"/>',
    "copy": '<rect x="8" y="8" width="13" height="13" rx="3"/><path d="M15 5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8q0 2 2 2"/>',
    "clear": '<path d="M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15m-8 4v7m4-7v7"/>',
    "pin": '<path d="M14 3l7 7-2 1-5 4-1 5-9-9 5-1 4-5zM8.5 15.5 3 21"/>',
    "private": '<path d="M12 2c3 2 5 3 8 3v6q0 7-8 11-8-4-8-11V5c3 0 5-1 8-3zM8.5 12l2.5 2.5 5-5"/>',
    "chevron": '<path d="m6 9 6 6 6-6"/>',
    "wave": '<path d="M3 10v4m4.5-8v12M12 3v18m4.5-14v10M21 10v4" stroke-width="2.6"/>',
}


def icon(name, color=MUTED):
    xml = (f'<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" fill="none" '
           f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
           f'{PATHS[name]}</svg>').replace("currentColor", color)
    canvas = QPixmap(64, 64)
    canvas.fill(Qt.transparent)
    painter = QPainter(canvas)
    QSvgRenderer(xml.encode()).render(painter)
    painter.end()
    return QIcon(canvas)


def label(text, style=""):
    obj = QLabel(text)
    obj.setTextFormat(Qt.PlainText)
    obj.setStyleSheet(style)
    return obj


def button(text, tooltip, action, name=None, color=MUTED):
    obj = QPushButton(text)
    obj.setAccessibleName(tooltip)
    obj.setToolTip(tooltip)
    obj.setCursor(Qt.PointingHandCursor)
    if name:
        obj.setIcon(icon(name, color))
        obj.setIconSize(QSize(18, 18))
    obj.clicked.connect(action)
    return obj


class Wave(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(314, 62)
        self.level = 0.0
        self.phase = 0.0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        grad = QLinearGradient(0, 0, self.width(), 0)
        for offset, color in [(0, "#263852"), (.27, "#719fe7"), (.5, MINT),
                              (.73, "#59c9be"), (1, "#203749")]:
            grad.setColorAt(offset, QColor(color))
        painter.setPen(QPen(grad, 3.6, Qt.SolidLine, Qt.RoundCap))
        for i in range(53):
            x = 1 + 6 * i
            dist = (i - 26) / 26
            shape = math.exp(-3.6 * dist**2)
            mod = abs(math.sin(i * .4 + self.phase) * math.cos(i * 1.92 + .6))
            amp = .55 + shape * (3.5 + (19 + 6 * self.level) * mod)
            painter.drawLine(QPointF(x, 31 - amp), QPointF(x, 31 + amp))


class Level(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(55, 20)
        self.value = 0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        for i in range(9):
            h = 5 + i * 1.6
            painter.setBrush(QColor(MINT if i < self.value * 9 else "#354457"))
            painter.drawRoundedRect(QRectF(i * 6, 10 - h/2, 3.6, h), 1.8, 1.8)


class Inputs(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        icon("chevron").paint(painter, self.width() - 32, (self.height() - 16) // 2, 16, 16)


class Loader(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.loaded.emit(load_recognizer())
        except Exception as exc:
            self.failed.emit(f"Could not load SEA-ASR-PH. Check the local model files. {exc}")


class Session(QThread):
    update = Signal(object)
    level = Signal(float)
    started_audio = Signal()
    failed = Signal(str)

    def __init__(self, transcribe, device, demo=False, *, audible=True):
        super().__init__()
        self.transcribe = transcribe
        self.device = device
        self.demo = demo
        self.audible = audible
        self.stop = Event()

    def run(self):
        try:
            engine = Captioner(self.transcribe)
            if self.stop.is_set():
                return
            source = (replay(sample_audio(), self.stop, audible=self.audible)
                      if self.demo else microphone(self.device, self.stop))
            first = True
            try:
                for data, previews in source:
                    if first:
                        self.started_audio.emit()
                        first = False
                    rms = np.sqrt(np.mean(data ** 2))
                    self.level.emit(float(np.clip((20 * np.log10(rms + 1e-8) + 60) / 54, 0, 1)))
                    for caption in engine.push(data, previews=previews):
                        self.update.emit(caption)
            finally:
                source.close()
            for caption in engine.finish():
                self.update.emit(caption)
        except sd.PortAudioError as exc:
            action = ("Check your speakers." if self.demo else
                      "Check the selected input and Windows microphone permissions.")
            self.failed.emit(f"{action} {exc}")
        except Exception as exc:
            self.failed.emit(f"Captioning stopped. {exc}")


STYLE = """
QWidget { background: #161d28; color: #eff4fb; font-family: "Segoe UI"; font-size: 14px; }
QLabel { background: transparent; }
QPushButton, QComboBox {
    background: transparent; border: 1px solid transparent; padding: 6px 10px;
    color: #c1cddd; font-weight: 550; border-radius: 8px;
}
QPushButton:hover { background: #263243; color: white; }
QPushButton:pressed { background: #324155; }
QPushButton:disabled, QComboBox:disabled { color: #68778b; }
QPushButton:checked { background: #1d3938; color: #77edd0; }
QPushButton:focus, QComboBox:focus { border-color: #8bb4ee; }
QPushButton#play { color: #8beed7; background: #162d31; border: 1px solid #24504c;
                   border-radius: 17px; padding: 6px 14px; font-size: 13px; }
QPushButton#play:hover { background: #1e4341; }
QPushButton#action { background: #77edd0; color: #102620; font-weight: 650; font-size: 15px;
                      padding: 8px 16px; border-radius: 11px; }
QPushButton#action:hover { background: #99f5dc; }
QPushButton#action:disabled { background: #2b4247; color: #8caea9; }
QPushButton#action[active="true"] { background: #ffb4a8; }
QPushButton#action[active="true"]:hover { background: #ffcabf; }
QPushButton#action:focus { border: 2px solid white; }
QComboBox { border: 1px solid #384557; background: #202a38; border-radius: 10px;
            font-weight: 450; padding: 6px 36px 6px 12px; }
QComboBox::drop-down { width: 0px; border: none; }
QComboBox QAbstractItemView { background: #202a38; selection-background-color: #345068;
                               border: 1px solid #42536b; outline: none; }
QFrame#stage { background: #0c121c; border: 1px solid #2d3847; border-radius: 17px; }
QStackedWidget, QWidget#placeholder, QTextEdit { background: transparent; }
QTextEdit { border: none; padding: 0; selection-background-color: #2b6a61; }
QScrollBar:vertical { width: 6px; background: transparent; }
QScrollBar::handle:vertical { min-height: 16px; background: #415269; border-radius: 3px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QToolTip { background: #222c3c; color: white; padding: 5px; border: 1px solid #475264; }
"""


class Window(QWidget):
    def __init__(self, *, audible=True, loader=None):
        super().__init__()
        self.setWindowTitle("Taglish Captions")
        self.setWindowIcon(icon("wave", MINT))
        self.setStyleSheet(STYLE)
        self.resize(790, 452)
        self.setMinimumSize(604, 360)
        self.font_size = 28
        self.recognizer = self.session = self.started_at = None
        self.was_demo = self.closing = False
        self.audible = audible
        self.lines = []
        self.draft = self.problem = ""
        self.build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(80)
        self.loader = loader or Loader()
        self.loader.loaded.connect(self.loaded)
        self.loader.failed.connect(self.load_error)
        self.loader.finished.connect(self.maybe_close)
        self.loader.start()

    def build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 20)
        layout.setSpacing(14)
        header = QHBoxLayout()
        logo = label("", "background: #77edd0; border-radius: 10px;")
        logo.setFixedSize(36, 36)
        logo.setAlignment(Qt.AlignCenter)
        logo.setPixmap(icon("wave", DARK).pixmap(24, 24))
        header.addWidget(logo)
        header.addSpacing(4)
        header.addWidget(label("Taglish Captions", "font-size: 20px; font-weight: 650;"))
        header.addStretch()
        shield = label("")
        shield.setPixmap(icon("private", MUTED).pixmap(17, 17))
        header.addWidget(shield)
        header.addWidget(label("On device", f"color: {MUTED}; font-size: 13px;"))
        header.addSpacing(10)
        self.pin = button("Pin", "Keep captions above other windows", self.toggle_pin, "pin")
        self.pin.setCheckable(True)
        header.addWidget(self.pin)
        layout.addLayout(header)

        stage = QFrame()
        stage.setObjectName("stage")
        box = QVBoxLayout(stage)
        box.setContentsMargins(19, 15, 19, 10)
        box.setSpacing(6)
        top = QHBoxLayout()
        self.dot = label("●")
        self.status = label("")
        self.status_text("Loading model…")
        self.level = Level()
        self.elapsed = label("00:00", f"font-family: Consolas; color: {MUTED}; font-size: 15px;")
        top.addWidget(self.dot)
        top.addWidget(self.status)
        top.addStretch()
        top.addWidget(self.level)
        top.addSpacing(8)
        top.addWidget(self.elapsed)
        box.addLayout(top)
        self.stack = QStackedWidget()
        empty = QWidget()
        empty.setObjectName("placeholder")
        placeholder = QVBoxLayout(empty)
        placeholder.setContentsMargins(0, 0, 0, 0)
        placeholder.setSpacing(9)
        placeholder.addStretch()
        self.wave = Wave()
        placeholder.addWidget(self.wave, alignment=Qt.AlignHCenter)
        self.hint = label("Preparing offline captions…", "color: #c4d0df; font-size: 18px; font-weight: 500;")
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setWordWrap(True)
        placeholder.addWidget(self.hint)
        self.play = button("Play sample", "Play two Taglish clips without using the microphone",
                           lambda: self.start(True), "play", MINT)
        self.play.setObjectName("play")
        self.play.setFixedHeight(36)
        self.play.setVisible(False)
        placeholder.addWidget(self.play, alignment=Qt.AlignHCenter)
        placeholder.addStretch()
        self.stack.addWidget(empty)
        self.text = QTextEdit()
        self.text.setAccessibleName("Live captions")
        self.text.setReadOnly(True)
        self.text.setUndoRedoEnabled(False)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.stack.addWidget(self.text)
        box.addWidget(self.stack, 1)

        tools = QHBoxLayout()
        tools.setSpacing(2)
        self.smaller = button("A−", "Decrease text size", lambda: self.scale(-2))
        self.larger = button("A+", "Increase text size", lambda: self.scale(2))
        self.larger.setStyleSheet("font-size: 17px;")
        self.copy = button("Copy", "Copy captions to the clipboard", self.copy_text, "copy")
        self.clear = button("Clear", "Clear finished captions", self.clear_text, "clear")
        tools.addWidget(self.smaller)
        tools.addWidget(self.larger)
        tools.addStretch()
        tools.addWidget(self.copy)
        tools.addWidget(self.clear)
        box.addLayout(tools)
        layout.addWidget(stage, 1)
        self.alert = label("", f"color: {ERROR};")
        self.alert.setWordWrap(True)
        self.alert.hide()
        layout.addWidget(self.alert)

        controls = QHBoxLayout()
        controls.setSpacing(12)
        self.inputs = Inputs()
        self.inputs.setCursor(Qt.PointingHandCursor)
        self.inputs.setToolTip("Microphone input")
        self.inputs.setAccessibleName("Microphone input")
        self.inputs.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.inputs.setFixedHeight(46)
        self.inputs.setIconSize(QSize(18, 18))
        try:
            for index, name in microphones():
                self.inputs.addItem(icon("mic"), " " + name, index)
        except (sd.PortAudioError, OSError):
            pass
        if self.inputs.count() == 0:
            self.inputs.addItem("No microphone detected")
            self.inputs.setToolTip("Connect a microphone and reopen Taglish Captions.")
            self.inputs.setEnabled(False)
        controls.addWidget(self.inputs, 1)
        self.action = button("Start listening", "Start listening", self.toggle, "mic", DARK)
        self.action.setObjectName("action")
        self.action.setEnabled(False)
        self.action.setFixedSize(192, 46)
        self.action.setShortcut("Ctrl+Space")
        controls.addWidget(self.action)
        layout.addLayout(controls)
        self.scale(0)

    def toggle_pin(self, checked):
        self.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        self.pin.setText("Pinned" if checked else "Pin")
        self.pin.setIcon(icon("pin", MINT if checked else MUTED))
        self.show()

    def status_text(self, message, color=MUTED):
        self.status.setText(message)
        self.status.setStyleSheet(f"color: {color}; font-weight: 600; font-size: 13px;")
        self.dot.setStyleSheet(f"color: {color}; font-size: 11px;")

    def loaded(self, transcribe):
        self.recognizer = transcribe
        self.idle()

    def load_error(self, message):
        self.status_text("Model unavailable", ERROR)
        self.hint.setText("Unable to start offline captions")
        self.show_error(message)

    def show_error(self, message):
        self.problem = message
        self.alert.setText(message[:240])
        self.alert.setToolTip(message)
        self.alert.setVisible(bool(message))

    def scale(self, delta):
        self.font_size = max(18, min(self.font_size + delta, 48))
        self.smaller.setEnabled(self.font_size > 18)
        self.larger.setEnabled(self.font_size < 48)
        self.text.setStyleSheet(f"font-size: {self.font_size}px; font-weight: 550;")
        self.render()

    def render(self):
        has_text = bool(self.lines or self.draft)
        self.copy.setEnabled(has_text)
        self.clear.setEnabled(has_text and not self.session)
        self.stack.setCurrentIndex(int(has_text))
        if not has_text:
            self.text.clear()
        self.text.moveCursor(QTextCursor.End)
        self.text.ensureCursorVisible()

    def copy_text(self):
        QApplication.clipboard().setText(self.text.toPlainText())
        self.copy.setText("Copied")
        QTimer.singleShot(1400, self, lambda: self.copy.setText("Copy"))

    def clear_text(self):
        self.lines.clear()
        self.draft = ""
        self.was_demo = False
        self.elapsed.setText("00:00")
        self.idle()

    def set_action(self, text, running, enabled):
        self.action.setText(text)
        self.action.setToolTip(text + "  (Ctrl+Space)")
        self.action.setAccessibleName(text)
        self.action.setIcon(icon("stop" if running else "mic", DARK))
        self.action.setProperty("active", running)
        self.action.setEnabled(enabled)
        self.action.style().unpolish(self.action)
        self.action.style().polish(self.action)

    def idle(self):
        has_input = self.inputs.currentData() is not None
        self.inputs.setEnabled(has_input)
        self.set_action("Start listening", False, has_input)
        if self.problem:
            self.status_text("Stopped", ERROR)
        elif self.lines:
            self.status_text("Sample ended" if self.was_demo else "Stopped")
        else:
            self.status_text("Ready", MINT)
        self.hint.setText("Your captions will appear here" if has_input else "Connect a microphone and reopen the app")
        self.play.setVisible(all(path.is_file() for path in SAMPLES))
        self.render()

    def toggle(self):
        if self.session:
            self.session.stop.set()
            self.action.setEnabled(False)
            self.status_text("Finishing…")
        else:
            self.start(False)

    def start(self, demo):
        if self.session or not self.recognizer or self.closing:
            return
        if self.was_demo or demo:
            self.lines.clear()
        self.draft = ""
        self.was_demo = demo
        self.show_error("")
        self.play.hide()
        self.inputs.setEnabled(False)
        self.elapsed.setText("00:00")
        self.set_action("Stop sample" if demo else "Stop listening", True, True)
        self.status_text("Starting…")
        self.hint.setText("Starting sample…" if demo else "Opening microphone…")
        self.session = Session(self.recognizer, self.inputs.currentData(), demo, audible=self.audible)
        self.session.started_audio.connect(self.started)
        self.session.update.connect(self.caption)
        self.session.level.connect(self.show_level)
        self.session.failed.connect(self.show_error)
        self.session.finished.connect(self.stopped)
        self.render()
        self.session.start()

    def started(self):
        if self.session.stop.is_set():
            return
        self.started_at = monotonic()
        self.status_text("Sample • FilSwitch" if self.was_demo else "Listening", MINT)
        self.hint.setText("Listening to the sample…" if self.was_demo else "Listening for speech…")

    def show_level(self, value):
        self.level.value = max(self.level.value, value)

    def tick(self):
        if self.started_at is not None:
            minutes, seconds = divmod(int(monotonic() - self.started_at), 60)
            self.elapsed.setText(f"{minutes:02d}:{seconds:02d}")
        if self.session or not self.recognizer:
            self.wave.phase += .07 + .3 * self.level.value
            self.wave.level = self.level.value
            self.wave.update()
        self.level.value *= .87
        self.level.update()

    def caption(self, event):
        # Replace just the last draft paragraph, keeping finished captions intact.
        self.text.moveCursor(QTextCursor.End)
        if self.draft:
            self.text.moveCursor(QTextCursor.StartOfBlock, QTextCursor.KeepAnchor)
            self.text.textCursor().removeSelectedText()
            if self.lines:
                self.text.textCursor().deletePreviousChar()
        if event.text:
            self.text.setTextColor(QColor(WHITE if event.final else MINT))
            self.text.insertPlainText(("\n" if self.lines else "") + event.text)
        if event.final:
            if event.text:
                self.lines.append(event.text)
            self.draft = ""
        else:
            self.draft = event.text
        self.render()

    def stopped(self):
        self.session.deleteLater()
        self.session = self.started_at = None
        self.level.value = 0
        if self.draft:
            self.text.moveCursor(QTextCursor.End)
            self.text.moveCursor(QTextCursor.StartOfBlock, QTextCursor.KeepAnchor)
            self.text.setTextColor(QColor(WHITE))
            self.lines.append(self.draft)
            self.draft = ""
        self.idle()
        self.maybe_close()

    def maybe_close(self):
        if self.closing and not self.session and not self.loader.isRunning():
            self.close()
            # A window hidden while a worker drains may not emit lastWindowClosed.
            QApplication.instance().quit()

    def closeEvent(self, event):
        if self.session or self.loader.isRunning():
            self.closing = True
            if self.session:
                self.session.stop.set()
            event.ignore()
            self.hide()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Taglish Captions")
    app.setStyle("Fusion")
    window = Window()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
