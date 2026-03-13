"""
YOLO 학습 & 검증 & 테스트 UI  —  Gradio + Ultralytics (COCO2017)

의존성:
    pip install gradio ultralytics opencv-python pyyaml PyQt6
"""

import queue
import sys
import time

import gradio as gr
from PyQt6.QtWidgets import QApplication

from dialog import _dialog_q
from ui.app import build_ui
from ui.styles import _CSS, _JS_AUTOSCROLL

if __name__ == "__main__":
    # QApplication must be created in the main thread before any QWidget.
    qt_app = QApplication(sys.argv)

    gradio_app = build_ui()
    # block=False returns immediately so the main thread can run the Qt loop.
    gradio_app.launch(
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        prevent_thread_lock=True,
        js=_JS_AUTOSCROLL,
        css=_CSS,
    )

    # Main thread loop: pump Qt events and dispatch dialog requests that
    # arrive from Gradio worker threads via _dialog_q.
    while True:
        qt_app.processEvents()
        try:
            fn, result_q = _dialog_q.get_nowait()
            result_q.put(fn())
        except queue.Empty:
            pass
        time.sleep(0.05)
