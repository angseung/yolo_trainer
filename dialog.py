import os
import queue
from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from constants import _IMG_TYPES

# QApplication and all QWidget subclasses must live in the main thread.
# Gradio fires event handlers in worker threads, so we use a request/response
# queue: the worker thread enqueues a callable, the main thread executes it
# and puts the return value back into a per-call result queue.
_dialog_q: queue.Queue = queue.Queue()


def _run_in_main_thread(fn: Callable):
    """Block the calling (worker) thread until fn() completes in main thread."""
    result_q: queue.Queue = queue.Queue()
    _dialog_q.put((fn, result_q))
    return result_q.get()


def _build_qt_filter(filetypes: list[tuple[str, str]]) -> str:
    """Convert tkinter-style filetypes list to a Qt filter string.

    Example:
        [("PyTorch 모델", "*.pt"), ("All files", "*.*")]
        → "PyTorch 모델 (*.pt);;All files (*.*)"
    """
    return ";;".join(f"{name} ({pattern})" for name, pattern in filetypes)


def browse_file(filetypes: list, title: str = "파일 선택") -> str:
    def _dialog() -> str:
        qt_filter = _build_qt_filter(filetypes)
        path, _ = QFileDialog.getOpenFileName(
            None,
            title,
            os.path.expanduser("~"),
            qt_filter,
        )
        return path or ""

    return _run_in_main_thread(_dialog)


def browse_folder(title: str = "폴더 선택") -> str:
    def _dialog() -> str:
        path = QFileDialog.getExistingDirectory(
            None,
            title,
            os.path.expanduser("~"),
        )
        return path or ""

    return _run_in_main_thread(_dialog)


def browse_file_or_folder(current: str = "") -> str:
    """이미지/이미지 폴더 입력용 — 파일 또는 폴더 중 선택"""

    def _dialog() -> str:
        # Show a minimal dialog to let the user choose input type
        dialog = QDialog()
        dialog.setWindowTitle("입력 유형 선택")
        dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        dialog.setFixedSize(280, 100)

        layout = QVBoxLayout()
        layout.addWidget(QLabel("입력 유형을 선택하세요"))

        btn_layout = QHBoxLayout()
        file_btn = QPushButton("파일 선택")
        folder_btn = QPushButton("폴더 선택")
        btn_layout.addWidget(file_btn)
        btn_layout.addWidget(folder_btn)
        layout.addLayout(btn_layout)
        dialog.setLayout(layout)

        choice: dict = {"v": None}

        def _pick_file():
            choice["v"] = "file"
            dialog.accept()

        def _pick_folder():
            choice["v"] = "folder"
            dialog.accept()

        file_btn.clicked.connect(_pick_file)
        folder_btn.clicked.connect(_pick_folder)
        dialog.exec()

        if choice["v"] == "file":
            qt_filter = _build_qt_filter(_IMG_TYPES)
            path, _ = QFileDialog.getOpenFileName(
                None,
                "파일 선택",
                os.path.expanduser("~"),
                qt_filter,
            )
        elif choice["v"] == "folder":
            path = QFileDialog.getExistingDirectory(
                None,
                "폴더 선택",
                os.path.expanduser("~"),
            )
        else:
            path = ""

        return path or current

    return _run_in_main_thread(_dialog)
