"""
YOLO 학습 & 검증 & 테스트 UI  —  Gradio + Ultralytics (COCO2017)

의존성:
    pip install gradio ultralytics opencv-python pyyaml PyQt6
"""

import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Generator, Optional

import cv2
import gradio as gr
import yaml
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)


# ─────────────────────────────────────────────────────────────────
# 상수 & 전역 상태
# ─────────────────────────────────────────────────────────────────
YOLO_MODELS = [
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
    "yolov9c.pt",
    "yolov9e.pt",
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
]
IMGSZ_OPTIONS = ["320", "416", "512", "640", "768", "1024", "1280"]
AUTO_AUG_OPTIONS = ["randaugment", "autoaugment", "augmix", "none"]

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

_PT_TYPES = [("PyTorch 모델", "*.pt"), ("All files", "*.*")]
_YAML_TYPES = [("YAML 파일", "*.yaml *.yml"), ("All files", "*.*")]
_IMG_TYPES = [("이미지", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]

_log_q: queue.Queue = queue.Queue()
_proc: Optional[subprocess.Popen] = None

_TRAIN_SCRIPT = """\
import sys
import yaml
from ultralytics import YOLO

with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

model = YOLO(cfg.pop("model"))
try:
    model.train(**cfg)
except AssertionError as e:
    # Raised by Ultralytics when resume=True but the checkpoint has already
    # finished training (start_epoch >= epochs).
    print(f"\\n❌ Resume 오류: {e}", flush=True)
    sys.exit(1)
print("__TRAINING_DONE__")
"""

_CSS = """
/* Fix log textbox to a constant height and make it internally scrollable */
#log_output textarea {
    height: 540px !important;
    max-height: 540px !important;
    min-height: 540px !important;
    overflow-y: auto !important;
    resize: none !important;
    padding-bottom: 8px !important;
    box-sizing: border-box !important;
}
#log_output {
    max-height: 600px !important;
    overflow: visible !important;
}

/* Dim training settings when resume is active.
   Sliders stay in the DOM at all times so their track widths are
   computed correctly; we only reduce opacity and block interaction. */
#train_settings_wrap.dimmed,
#aug_accordion_wrap.dimmed {
    opacity: 0.35;
    pointer-events: none;
    user-select: none;
}

/* Always keep a fixed gap between the Use Pretrained checkbox and the
   model selector below it, regardless of which selector is visible */
.use-pretrained-cb {
    margin-bottom: 12px !important;
}
.path-row {
    gap: 0 !important;
}
.path-row > * + * {
    margin-left: 0 !important;
}
.path-row button {
    border-top-left-radius: 0 !important;
    border-bottom-left-radius: 0 !important;
    border-left: none !important;
    min-width: 42px !important;
    padding-left: 10px !important;
    padding-right: 10px !important;
}
.path-row .gr-textbox, .path-row > div:first-child {
    border-top-right-radius: 0 !important;
    border-bottom-right-radius: 0 !important;
}
"""

_JS_AUTOSCROLL = """
() => {
    // Poll every 300ms and force-scroll the log textarea to the bottom.
    let lastScrollHeight = 0;
    setInterval(() => {
        const textarea = document.querySelector('#log_output textarea');
        if (!textarea) return;
        if (textarea.scrollHeight !== lastScrollHeight) {
            lastScrollHeight = textarea.scrollHeight;
            textarea.scrollTop = textarea.scrollHeight;
        }
    }, 300);
}
"""

# Called directly by Gradio's JS event — receives the checkbox value as argument.
# Toggles the 'dimmed' CSS class on training settings so sliders stay in the
# DOM at all times (removing them causes zero-width track rendering bugs).
_JS_TOGGLE_RESUME = """
(is_resume) => {
    ['train_settings_wrap', 'aug_accordion_wrap'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.classList.toggle('dimmed', is_resume);
    });
    return is_resume;
}
"""


# ─────────────────────────────────────────────────────────────────
# PyQt6 메인 스레드 디스패처
# ─────────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────
# PyQt6 파일/폴더 탐색기 헬퍼
# ─────────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────
# 설정 빌드 & YAML 미리보기
# ─────────────────────────────────────────────────────────────────
def build_config(
    model,
    data_yaml,
    epochs,
    batch,
    imgsz,
    lr0,
    lrf,
    momentum,
    weight_decay,
    project,
    name,
    save_period,
    device,
    workers,
    patience,
    val_during_train,
    resume,
    amp,
    rect,
    hsv_h,
    hsv_s,
    hsv_v,
    degrees,
    translate,
    scale,
    shear,
    perspective,
    flipud,
    fliplr,
    mosaic,
    mixup,
    copy_paste,
    auto_augment,
    erasing,
    crop_fraction,
) -> dict:
    cfg = {
        "model": model,
        "data": data_yaml,
        "epochs": int(epochs),
        "batch": int(batch),
        "imgsz": int(imgsz),
        "lr0": round(float(lr0), 5),
        "lrf": round(float(lrf), 5),
        "momentum": round(float(momentum), 4),
        "weight_decay": round(float(weight_decay), 6),
        "project": project or "runs/detect",
        "name": name or "exp",
        "save_period": int(save_period),
        "device": device or "0",
        "workers": int(workers),
        "patience": int(patience),
        "val": bool(val_during_train),
        "resume": bool(resume),
        "amp": bool(amp),
        "rect": bool(rect),
        "hsv_h": round(float(hsv_h), 4),
        "hsv_s": round(float(hsv_s), 4),
        "hsv_v": round(float(hsv_v), 4),
        "degrees": round(float(degrees), 2),
        "translate": round(float(translate), 3),
        "scale": round(float(scale), 3),
        "shear": round(float(shear), 2),
        "perspective": round(float(perspective), 6),
        "flipud": round(float(flipud), 3),
        "fliplr": round(float(fliplr), 3),
        "mosaic": round(float(mosaic), 3),
        "mixup": round(float(mixup), 3),
        "copy_paste": round(float(copy_paste), 3),
        "erasing": round(float(erasing), 3),
        "crop_fraction": round(float(crop_fraction), 3),
    }
    if auto_augment and auto_augment != "none":
        cfg["auto_augment"] = auto_augment
    else:
        cfg["auto_augment"] = False
    return cfg


def preview_yaml(*args) -> str:
    return yaml.dump(
        build_config(*args),
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
    )


# ─────────────────────────────────────────────────────────────────
# 학습 실행
# ─────────────────────────────────────────────────────────────────
def _reader_thread(proc: subprocess.Popen) -> None:
    """
    Read stdout char-by-char to correctly handle tqdm's carriage-return
    overwrite behaviour.
      \\r  → ('replace', current_buf)  : overwrite the last line
      \\n  → ('append',  current_buf)  : append a new line
    """
    buf = ""
    while True:
        ch = proc.stdout.read(1)
        if not ch:  # EOF
            break
        if ch == "\n":
            _log_q.put(("append", buf))
            buf = ""
        elif ch == "\r":
            _log_q.put(("replace", buf))
            buf = ""
        else:
            buf += ch
    if buf:  # flush remaining buffer without trailing newline
        _log_q.put(("append", buf))
    returncode = proc.wait()
    # Pass the exit code so start_training can distinguish success from failure
    _log_q.put(("done", returncode))


def start_training(*args) -> Generator:
    global _proc

    cfg = build_config(*args)

    # Write config and runner script to temp files.
    # delete=False is required because the subprocess must be able to open
    # them after this process has already closed its own file handles.
    cfg_fd = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix="yolo_train_cfg_",
        delete=False,
        encoding="utf-8",
    )
    cfg_fd.write(
        yaml.dump(cfg, default_flow_style=False, allow_unicode=True, sort_keys=False)
    )
    cfg_fd.close()
    cfg_path = Path(cfg_fd.name)

    script_fd = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        prefix="yolo_train_runner_",
        delete=False,
        encoding="utf-8",
    )
    script_fd.write(_TRAIN_SCRIPT)
    script_fd.close()
    script_path = Path(script_fd.name)

    # Ensure val2017.txt exists before launching training subprocess
    data_yaml_path = cfg.get("data", "")
    if data_yaml_path and Path(data_yaml_path).exists():
        with open(data_yaml_path, encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        try:
            _ensure_val_txt(data_cfg)
        except FileNotFoundError as e:
            yield str(e), gr.update(interactive=True), gr.update(interactive=False)
            return

    while not _log_q.empty():
        try:
            _log_q.get_nowait()
        except queue.Empty:
            break

    _proc = subprocess.Popen(
        [sys.executable, str(script_path), str(cfg_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        encoding="utf-8",
        errors="replace",
    )
    threading.Thread(target=_reader_thread, args=(_proc,), daemon=True).start()

    log_acc = f"✅ 학습 시작  |  설정 파일: {cfg_path}\n{'─' * 60}\n"

    def _replace_last_line(text: str, new_line: str) -> str:
        """Replace the last line of text with new_line."""
        idx = text.rstrip("\n").rfind("\n")
        prefix = text[: idx + 1] if idx >= 0 else ""
        return prefix + new_line + "\n"

    while True:
        try:
            cmd, payload = _log_q.get(timeout=0.3)
        except queue.Empty:
            yield log_acc, gr.update(interactive=False), gr.update(interactive=True)
            continue

        if cmd == "done":
            returncode = payload
            if returncode == 0:
                log_acc += "\n🎉 학습 완료!\n"
            else:
                log_acc += f"\n❌ 학습 프로세스가 비정상 종료되었습니다. (exit code: {returncode})\n"
            yield log_acc, gr.update(interactive=True), gr.update(interactive=False)
            # Clean up temp files after the subprocess has finished
            for tmp in (cfg_path, script_path):
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            break
        elif cmd == "replace":
            # Overwrite last line (tqdm-style \r update)
            log_acc = _replace_last_line(log_acc, payload)
        else:  # append
            log_acc += payload + "\n"

        yield log_acc, gr.update(interactive=False), gr.update(interactive=True)


def stop_training() -> str:
    global _proc
    if _proc and _proc.poll() is None:
        _proc.terminate()
        return "⛔ 학습 중단 요청됨\n"
    return "실행 중인 학습 프로세스가 없습니다.\n"


# ─────────────────────────────────────────────────────────────────
# val2017.txt 자동 생성 헬퍼
# ─────────────────────────────────────────────────────────────────
def _ensure_val_txt(data_cfg: dict) -> None:
    """
    Ultralytics가 요구하는 val2017.txt 가 없으면 images/val2017/ 디렉토리를
    스캔하여 자동 생성한다.
    """
    dataset_root = Path(data_cfg.get("path", "."))
    val_field = data_cfg.get("val", "val2017.txt")
    val_txt = dataset_root / val_field

    # Skip if the txt file already exists
    if val_txt.exists():
        return

    # Collect image paths from images/val2017 directory
    val_img_dir = dataset_root / "images" / "val2017"
    if not val_img_dir.is_dir():
        raise FileNotFoundError(
            f"val 이미지 디렉토리를 찾을 수 없습니다: {val_img_dir}\n"
            "coco.yaml 의 path 필드와 images/val2017 폴더 구조를 확인하세요."
        )

    img_paths = sorted(
        p for p in val_img_dir.iterdir() if p.suffix.lower() in _IMG_EXTS
    )
    if not img_paths:
        raise FileNotFoundError(f"val 이미지 디렉토리가 비어 있습니다: {val_img_dir}")

    val_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(val_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(str(p) for p in img_paths) + "\n")

    print(f"[INFO] val txt 생성 완료: {val_txt}  ({len(img_paths)}장)")


# ─────────────────────────────────────────────────────────────────
# 검증 실행
# ─────────────────────────────────────────────────────────────────
def run_validation(model_path, data_yaml_path, conf_thresh, iou_thresh):
    from ultralytics import YOLO

    if not model_path or not Path(model_path).exists():
        yield "❌ 모델 경로가 올바르지 않습니다.", gr.update(interactive=True)
        return
    if not data_yaml_path or not Path(data_yaml_path).exists():
        yield "❌ 데이터 YAML 경로가 올바르지 않습니다.", gr.update(interactive=True)
        return

    # Disable button immediately while validation is running
    yield "⏳ 검증 중...", gr.update(interactive=False)

    print(f"[VAL] 모델 로딩: {model_path}")
    model = YOLO(model_path)

    # Auto-generate val2017.txt if missing
    with open(data_yaml_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    try:
        _ensure_val_txt(data_cfg)
    except FileNotFoundError as e:
        yield f"❌ {e}", gr.update(interactive=True)
        return

    print(
        f"[VAL] 검증 시작  |  data={data_yaml_path}  conf={conf_thresh}  iou={iou_thresh}"
    )
    val_result = model.val(data=data_yaml_path, conf=conf_thresh, verbose=True)
    m = val_result.box
    print(
        f"[VAL] 완료  |  mAP@50={m.map50:.4f}  mAP@50-95={m.map:.4f}"
        f"  P={m.mp:.4f}  R={m.mr:.4f}"
    )

    # ── Overall metrics table ─────────────────────────────────────
    summary = (
        "### 📊 Overall Metrics\n\n"
        "| Metric | Value |\n|---|---|\n"
        f"| **mAP@50** | `{m.map50:.4f}` |\n"
        f"| **mAP@50-95** | `{m.map:.4f}` |\n"
        f"| **Precision** | `{m.mp:.4f}` |\n"
        f"| **Recall** | `{m.mr:.4f}` |\n"
        f"| conf threshold | `{conf_thresh}` |\n"
        f"| IoU threshold | `{iou_thresh}` |\n"
    )

    # ── Per-class metrics table ───────────────────────────────────
    # m.ap_class_index : numpy array of class indices that appeared in val set
    # m.p, m.r        : precision / recall per class (same order)
    # m.ap50, m.ap    : AP@50 / AP@50-95 per class (same order)
    # val_result.names: dict {idx: name} from the loaded dataset yaml
    per_class = ""
    try:
        class_indices = m.ap_class_index  # shape (num_classes,)
        names = val_result.names  # {0: 'person', 1: 'bicycle', ...}

        rows = []
        for rank, ci in enumerate(class_indices):
            cls_name = names.get(int(ci), str(ci))
            p_val = float(m.p[rank])
            r_val = float(m.r[rank])
            ap50_val = float(m.ap50[rank])
            ap_val = float(m.ap[rank])
            rows.append((cls_name, p_val, r_val, ap50_val, ap_val))

        if rows:
            # Sort alphabetically by class name for readability
            rows.sort(key=lambda x: x[0])
            header = (
                "\n### 📋 Per-Class Metrics\n\n"
                "| Class | Precision | Recall | AP@50 | AP@50-95 |\n"
                "|---|---|---|---|---|\n"
            )
            body = "".join(
                f"| {cls} | `{p:.4f}` | `{r:.4f}` | `{ap50:.4f}` | `{ap:.4f}` |\n"
                for cls, p, r, ap50, ap in rows
            )
            per_class = header + body
    except AttributeError as e:
        # Graceful fallback if the Ultralytics version exposes different attributes
        per_class = f"\n> ⚠️ Per-class 데이터를 가져올 수 없습니다: {e}\n"

    yield summary + per_class, gr.update(interactive=True)


# ─────────────────────────────────────────────────────────────────
# 테스트 추론 헬퍼
# ─────────────────────────────────────────────────────────────────
def _next_output_dir(base_dir: Path) -> Path:
    """
    Return the next available subdirectory under base_dir, following
    YOLO's naming convention:
        <base_dir>/predict
        <base_dir>/predict2
        <base_dir>/predict3  ...

    The stem used for enumeration is the last component of base_dir
    (e.g. 'predict' for 'runs/detect/predict').
    If base_dir itself does not yet exist, 'predict' (no suffix) is used.
    """
    stem = base_dir.name  # e.g. 'detect' or 'predict'

    # Collect existing numeric suffixes among sibling directories
    parent = base_dir.parent
    existing: set[int] = set()
    if parent.exists():
        for entry in parent.iterdir():
            if not entry.is_dir():
                continue
            n = entry.name
            if n == stem:
                existing.add(1)
            elif n.startswith(stem):
                suffix = n[len(stem) :]
                if suffix.isdigit():
                    existing.add(int(suffix))

    # Find the lowest unused index (YOLO skips 1 → no suffix, then 2, 3, ...)
    idx = 1
    while idx in existing:
        idx += 1

    sub_name = stem if idx == 1 else f"{stem}{idx}"
    return parent / sub_name


# ─────────────────────────────────────────────────────────────────
# 테스트 추론
# ─────────────────────────────────────────────────────────────────
def run_test_inference(
    model_path,
    conf_thresh,
    iou_thresh,
    input_path,
    save_dir,
):
    from ultralytics import YOLO

    _FAIL = ("", [], 0, None, gr.update(visible=False), "", gr.update(interactive=True))

    if not model_path or not Path(model_path).exists():
        yield ("❌ 모델 경로가 올바르지 않습니다.",) + _FAIL[1:]
        return
    p = Path(input_path.strip()) if input_path else Path("")
    if not p.exists():
        yield ("❌ 입력 경로가 올바르지 않습니다.",) + _FAIL[1:]
        return

    # Resolve base save directory; fall back to default if blank
    base_dir = (
        Path(save_dir.strip()) if save_dir and save_dir.strip() else Path("runs/test")
    )

    # Determine next available subdirectory name, mimicking YOLO's naming:
    #   predict, predict2, predict3, ...  (no suffix for the first one)
    resolved_save_dir = _next_output_dir(base_dir)
    try:
        resolved_save_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        yield (f"❌ 저장 경로를 생성할 수 없습니다: {e}",) + _FAIL[1:]
        return

    print(f"[TEST] 모델 로딩: {model_path}")
    model = YOLO(model_path)
    model.overrides["iou"] = iou_thresh

    # ── Classify input type ───────────────────────────────────────
    img_files = []

    if p.is_dir():
        img_files = sorted(f for f in p.iterdir() if f.suffix.lower() in _IMG_EXTS)
        if not img_files:
            yield (
                f"❌ 폴더 안에서 지원되는 이미지 파일을 찾을 수 없습니다.\n"
                f"경로: {p}\n"
                f"지원 형식: {', '.join(sorted(_IMG_EXTS))}",
            ) + _FAIL[1:]
            return
    elif p.suffix.lower() in _IMG_EXTS:
        img_files = [p]
    else:
        yield (
            f"❌ 지원하지 않는 파일 형식입니다: {p.suffix}\n"
            f"지원 이미지 형식: {', '.join(sorted(_IMG_EXTS))}",
        ) + _FAIL[1:]
        return

    # ── Run inference — yield progress via status text ────────────
    total = len(img_files)
    print(f"[TEST] 추론 시작  |  이미지 {total}장  |  저장 경로: {resolved_save_dir}")
    processed = []

    for i, fp in enumerate(img_files):
        # Update status only — do not touch img_section visibility during
        # inference so that the final visible=True is always treated as a
        # state change by Gradio, even on the first run.
        yield (
            f"⏳ 이미지 처리 중: {i + 1} / {total}",
            [],
            0,
            None,
            gr.update(),
            "",
            gr.update(interactive=False),
        )
        print(f"[TEST] ({i + 1}/{total}) {fp.name}", end="\r", flush=True)
        results = model(str(fp), conf=conf_thresh, verbose=False)
        for result in results:
            out_path = resolved_save_dir / fp.name
            result.save(filename=str(out_path))  # YOLO saves annotated image
            img_bgr = cv2.imread(str(out_path))  # reload the saved result
            if img_bgr is not None:
                processed.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    print(
        f"\n[TEST] 완료  |  {len(processed)}장 처리됨  |  저장 경로: {resolved_save_dir}"
    )

    if not processed:
        yield ("❌ 처리 가능한 이미지가 없습니다.",) + _FAIL[1:]
        return

    # Yield final result with the first image displayed immediately
    yield (
        f"✅ 이미지 {len(processed)}장 처리 완료  |  저장 경로: {resolved_save_dir}",
        processed,
        0,
        processed[0],
        gr.update(visible=True),
        f"1 / {len(processed)}",
        gr.update(interactive=True),
    )


def navigate_image(images, idx, direction):
    if not images:
        return None, 0, ""
    new_idx = max(0, min(len(images) - 1, idx + direction))
    return images[new_idx], new_idx, f"{new_idx + 1} / {len(images)}"


# ─────────────────────────────────────────────────────────────────
# 공통 경로 입력 컴포넌트 빌더
# ─────────────────────────────────────────────────────────────────
def _path_row(
    label: str,
    placeholder: str = "",
    value: str = "",
    btn_label: str = "📂",
    btn_fn=None,
):
    """텍스트박스 + 탐색기 버튼 한 Row 반환 → (textbox, button)"""
    with gr.Row(elem_classes="path-row"):
        tb = gr.Textbox(
            value=value,
            label=label,
            placeholder=placeholder,
            scale=8,
            min_width=200,
        )
        btn = gr.Button(btn_label, scale=1, min_width=42)
    if btn_fn:
        btn.click(fn=btn_fn, inputs=tb, outputs=tb)
    return tb, btn


# ─────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="YOLO Trainer", js=_JS_AUTOSCROLL, css=_CSS) as demo:
        gr.Markdown("# 🔍 YOLO 학습 & 검증 & 테스트 UI")

        with gr.Tabs():

            # ── Tab 1: 학습 설정 ──────────────────────────────────
            with gr.Tab("🔧 학습 설정"):
                # Resume checkbox sits above all other settings so its
                # change event can control visibility of everything below
                resume = gr.Checkbox(value=False, label="Resume")

                # Shown only when resume=True
                with gr.Group(visible=False) as resume_group:
                    gr.Markdown("### Resume 설정")
                    with gr.Row(elem_classes="path-row"):
                        resume_model_path = gr.Textbox(
                            label="체크포인트 경로 (.pt)",
                            placeholder="runs/detect/coco_exp/weights/last.pt",
                            scale=8,
                            min_width=200,
                        )
                        resume_model_btn = gr.Button("📂", scale=1, min_width=42)
                    resume_model_btn.click(
                        fn=lambda _: browse_file(_PT_TYPES, "체크포인트 파일 선택"),
                        inputs=resume_model_path,
                        outputs=resume_model_path,
                    )

                # Hidden when resume=True; use Row+Accordion separately so that
                # slider re-mount works correctly after visibility toggle
                with gr.Row(elem_id="train_settings_wrap") as train_settings_row:
                    with gr.Column(scale=1):
                        gr.Markdown("### 모델 / 데이터 / 환경")
                        use_pretrained = gr.Checkbox(
                            value=True,
                            label="Use Pretrained",
                            info="체크 해제 시 model.yaml로 scratch 학습",
                        )
                        model_sel = gr.Dropdown(
                            YOLO_MODELS,
                            value="yolov8n.pt",
                            label="YOLO 모델",
                            visible=True,
                        )
                        with gr.Row(
                            visible=False, elem_classes="path-row"
                        ) as model_yaml_row:
                            model_yaml_path = gr.Textbox(
                                label="모델 YAML 경로",
                                placeholder="models/yolov8n.yaml",
                                scale=8,
                                min_width=200,
                            )
                            model_yaml_btn = gr.Button("📂", scale=1, min_width=42)
                        model_yaml_btn.click(
                            fn=lambda _: browse_file(_YAML_TYPES, "모델 YAML 선택"),
                            inputs=model_yaml_path,
                            outputs=model_yaml_path,
                        )

                        def _toggle_pretrained(use_pt):
                            """Switch between pretrained dropdown and model yaml input."""
                            return (
                                gr.update(visible=use_pt),  # model_sel
                                gr.update(visible=not use_pt),  # model_yaml_row
                            )

                        use_pretrained.change(
                            fn=_toggle_pretrained,
                            inputs=use_pretrained,
                            outputs=[model_sel, model_yaml_row],
                        )
                        data_yaml, _ = _path_row(
                            label="데이터 YAML 경로",
                            value="coco128.yaml",
                            btn_fn=lambda _: browse_file(
                                _YAML_TYPES, "데이터 YAML 선택"
                            ),
                        )
                        project, _ = _path_row(
                            label="프로젝트 경로",
                            value="runs/detect",
                            btn_fn=lambda _: browse_folder("프로젝트 폴더 선택"),
                        )
                        name = gr.Textbox(value="coco_exp", label="실험 이름")
                        device = gr.Textbox(
                            value="0", label="Device", info="예: 0 / 0,1 / cpu"
                        )
                        workers = gr.Slider(0, 16, value=8, step=1, label="Workers")
                        with gr.Row():
                            amp = gr.Checkbox(value=True, label="AMP")
                            val_during_train = gr.Checkbox(
                                value=True, label="Val during train"
                            )
                            rect = gr.Checkbox(
                                value=False,
                                label="Rect",
                                info="배치 내 이미지를 비슷한 종횡비끼리 묶어 최소 패딩으로 학습",
                            )

                    with gr.Column(scale=1):
                        gr.Markdown("### 하이퍼파라미터")
                        epochs = gr.Slider(1, 500, value=100, step=1, label="Epochs")
                        batch = gr.Slider(1, 1024, value=16, step=1, label="Batch Size")
                        imgsz = gr.Dropdown(
                            IMGSZ_OPTIONS, value="640", label="Image Size"
                        )
                        lr0 = gr.Number(
                            value=0.01, label="lr0 (초기 학습률)", precision=5
                        )
                        lrf = gr.Number(
                            value=0.01, label="lrf (최종 lr 비율)", precision=5
                        )
                        momentum = gr.Number(value=0.937, label="Momentum", precision=4)
                        weight_decay = gr.Number(
                            value=0.0005, label="Weight Decay", precision=6
                        )
                        patience = gr.Slider(
                            0,
                            200,
                            value=50,
                            step=1,
                            label="Early Stop Patience (0 = 비활성)",
                        )
                        save_period = gr.Slider(
                            -1,
                            50,
                            value=-1,
                            step=1,
                            label="Checkpoint 저장 주기 (-1 = 마지막만)",
                        )

                with gr.Accordion(
                    "🎨 Augmentation 설정", open=False, elem_id="aug_accordion_wrap"
                ) as aug_accordion:
                    gr.Markdown(
                        "Ultralytics 기본값 기준. "
                        "[공식 문서](https://docs.ultralytics.com/usage/cfg/#augmentation-settings)"
                    )
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**색상 (HSV)**")
                            hsv_h = gr.Slider(
                                0.0, 1.0, value=0.015, step=0.001, label="hsv_h"
                            )
                            hsv_s = gr.Slider(
                                0.0, 1.0, value=0.7, step=0.01, label="hsv_s"
                            )
                            hsv_v = gr.Slider(
                                0.0, 1.0, value=0.4, step=0.01, label="hsv_v"
                            )
                        with gr.Column():
                            gr.Markdown("**기하 (Geometric)**")
                            degrees = gr.Slider(
                                0.0, 180.0, value=0.0, step=0.5, label="degrees"
                            )
                            translate = gr.Slider(
                                0.0, 0.9, value=0.1, step=0.01, label="translate"
                            )
                            scale = gr.Slider(
                                0.0, 0.9, value=0.5, step=0.01, label="scale"
                            )
                            shear = gr.Slider(
                                0.0, 90.0, value=0.0, step=0.5, label="shear"
                            )
                            perspective = gr.Slider(
                                0.0, 0.001, value=0.0, step=0.0001, label="perspective"
                            )
                        with gr.Column():
                            gr.Markdown("**플립 & 혼합**")
                            flipud = gr.Slider(
                                0.0, 1.0, value=0.0, step=0.01, label="flipud"
                            )
                            fliplr = gr.Slider(
                                0.0, 1.0, value=0.5, step=0.01, label="fliplr"
                            )
                            mosaic = gr.Slider(
                                0.0, 1.0, value=1.0, step=0.01, label="mosaic"
                            )
                            mixup = gr.Slider(
                                0.0, 1.0, value=0.0, step=0.01, label="mixup"
                            )
                            copy_paste = gr.Slider(
                                0.0, 1.0, value=0.0, step=0.01, label="copy_paste"
                            )
                        with gr.Column():
                            gr.Markdown("**기타**")
                            auto_augment = gr.Dropdown(
                                AUTO_AUG_OPTIONS,
                                value="randaugment",
                                label="auto_augment",
                            )
                            erasing = gr.Slider(
                                0.0, 0.9, value=0.4, step=0.01, label="erasing"
                            )
                            crop_fraction = gr.Slider(
                                0.1, 1.0, value=1.0, step=0.05, label="crop_fraction"
                            )

                def _toggle_resume(is_resume):
                    """Show checkpoint input when resuming.
                    Training settings stay in the DOM (sliders must not be
                    removed or their track widths break); dimming is handled
                    by JS toggling the 'dimmed' CSS class via elem_id."""
                    return gr.update(visible=is_resume)  # resume_group only

                resume.change(
                    fn=_toggle_resume,
                    inputs=resume,
                    outputs=[resume_group],
                    js=_JS_TOGGLE_RESUME,
                )

                all_inputs_raw = [
                    resume,
                    use_pretrained,
                    model_sel,
                    model_yaml_path,
                    resume_model_path,
                    data_yaml,
                    epochs,
                    batch,
                    imgsz,
                    lr0,
                    lrf,
                    momentum,
                    weight_decay,
                    project,
                    name,
                    save_period,
                    device,
                    workers,
                    patience,
                    val_during_train,
                    resume,
                    amp,
                    rect,
                    hsv_h,
                    hsv_s,
                    hsv_v,
                    degrees,
                    translate,
                    scale,
                    shear,
                    perspective,
                    flipud,
                    fliplr,
                    mosaic,
                    mixup,
                    copy_paste,
                    auto_augment,
                    erasing,
                    crop_fraction,
                ]

                with gr.Row():
                    preview_btn = gr.Button("👁 YAML 미리보기", variant="secondary")
                    train_btn = gr.Button("🚀 학습 시작", variant="primary")
                    stop_btn = gr.Button(
                        "⛔ 학습 중단", variant="stop", interactive=False
                    )

                yaml_preview = gr.Code(
                    language="yaml", label="설정 YAML 미리보기", lines=20
                )

                def _resolve_model(is_resume, use_pt, sel, yaml_path, ckpt, *rest):
                    """Resolve the effective model value from UI state.
                    - resume=True  → checkpoint path (ignores all other model fields)
                    - use_pt=True  → pretrained model name from dropdown
                    - use_pt=False → model yaml path for scratch training
                    """
                    if is_resume:
                        model = ckpt
                    elif use_pt:
                        model = sel
                    else:
                        model = yaml_path
                    return (model,) + rest

                def _preview_yaml_resolved(
                    is_resume, use_pt, sel, yaml_path, ckpt, *rest
                ):
                    """Resolve effective model value then delegate to preview_yaml."""
                    model = ckpt if is_resume else (sel if use_pt else yaml_path)
                    return preview_yaml(model, *rest)

                def _start_training_resolved(
                    is_resume, use_pt, sel, yaml_path, ckpt, *rest
                ):
                    """Resolve effective model value then delegate to start_training."""
                    model = ckpt if is_resume else (sel if use_pt else yaml_path)
                    yield from start_training(model, *rest)

                preview_btn.click(
                    fn=_preview_yaml_resolved,
                    inputs=all_inputs_raw,
                    outputs=yaml_preview,
                )

            # ── Tab 2: 학습 터미널 ────────────────────────────────
            with gr.Tab("🖥️ 학습 터미널"):
                gr.Markdown("학습 시작 / 중단은 **🔧 학습 설정** 탭에서 실행하세요.")
                log_output = gr.Textbox(
                    label="학습 로그",
                    lines=5,
                    interactive=False,
                    elem_id="log_output",
                )

            train_btn.click(
                fn=_start_training_resolved,
                inputs=all_inputs_raw,
                outputs=[log_output, train_btn, stop_btn],
            )
            stop_btn.click(fn=stop_training, outputs=log_output)

            # ── Tab 3: 검증 결과 ──────────────────────────────────
            with gr.Tab("📊 정량적 성능 검증"):
                with gr.Row():
                    with gr.Column(scale=2):
                        val_model_path, _ = _path_row(
                            label="모델 경로 (.pt)",
                            placeholder="runs/detect/coco_exp/weights/best.pt",
                            btn_fn=lambda _: browse_file(_PT_TYPES, "모델 파일 선택"),
                        )
                        val_data_yaml, _ = _path_row(
                            label="데이터 YAML 경로",
                            placeholder="./data/coco.yaml",
                            btn_fn=lambda _: browse_file(
                                _YAML_TYPES, "데이터 YAML 선택"
                            ),
                        )
                    with gr.Column(scale=1):
                        conf_thresh_val = gr.Slider(
                            0.05,
                            0.95,
                            value=0.25,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        iou_thresh_val = gr.Slider(
                            0.1, 0.9, value=0.5, step=0.05, label="IoU Threshold"
                        )
                        val_btn = gr.Button("🔎 검증 실행", variant="primary")

                metrics_output = gr.Markdown()

                val_btn.click(
                    fn=run_validation,
                    inputs=[
                        val_model_path,
                        val_data_yaml,
                        conf_thresh_val,
                        iou_thresh_val,
                    ],
                    outputs=[metrics_output, val_btn],
                )

            # ── Tab 4: 테스트 ─────────────────────────────────────
            with gr.Tab("🧪 테스트"):
                with gr.Row():
                    with gr.Column(scale=2):
                        test_model_path, _ = _path_row(
                            label="모델 경로 (.pt)",
                            placeholder="runs/detect/coco_exp/weights/best.pt",
                            btn_fn=lambda _: browse_file(_PT_TYPES, "모델 파일 선택"),
                        )
                        test_input_path, _ = _path_row(
                            label="입력 경로",
                            placeholder="이미지 파일 / 이미지 폴더",
                            btn_label="📂 파일/폴더",
                            btn_fn=browse_file_or_folder,
                        )
                        # User-configurable save directory (default: runs/test)
                        test_save_dir, _ = _path_row(
                            label="결과 저장 경로",
                            value="runs/test",
                            placeholder="결과 이미지를 저장할 폴더 경로",
                            btn_fn=lambda _: browse_folder("저장 폴더 선택"),
                        )
                    with gr.Column(scale=1):
                        test_conf = gr.Slider(
                            0.05,
                            0.95,
                            value=0.25,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        test_iou = gr.Slider(
                            0.1, 0.9, value=0.45, step=0.05, label="IoU Threshold"
                        )
                        test_run_btn = gr.Button("▶ 추론 실행", variant="primary")

                test_status = gr.Markdown()

                with gr.Column(visible=False) as img_section:
                    gr.Markdown("### 🖼️ 이미지 추론 결과")
                    result_img = gr.Image(label="추론 결과", type="numpy", height=500)
                    with gr.Row():
                        prev_btn = gr.Button("◀ 이전", scale=1)
                        counter_lbl = gr.Textbox(
                            value="",
                            label="",
                            scale=2,
                            interactive=False,
                            show_label=False,
                            container=False,
                        )
                        next_btn = gr.Button("다음 ▶", scale=1)

                test_images_state = gr.State([])
                test_idx_state = gr.State(0)

                test_run_btn.click(
                    fn=run_test_inference,
                    inputs=[
                        test_model_path,
                        test_conf,
                        test_iou,
                        test_input_path,
                        test_save_dir,
                    ],
                    outputs=[
                        test_status,
                        test_images_state,
                        test_idx_state,
                        result_img,
                        img_section,
                        counter_lbl,
                        test_run_btn,  # disable during inference
                    ],
                )
                prev_btn.click(
                    fn=lambda imgs, idx: navigate_image(imgs, idx, -1),
                    inputs=[test_images_state, test_idx_state],
                    outputs=[result_img, test_idx_state, counter_lbl],
                )
                next_btn.click(
                    fn=lambda imgs, idx: navigate_image(imgs, idx, 1),
                    inputs=[test_images_state, test_idx_state],
                    outputs=[result_img, test_idx_state, counter_lbl],
                )

    return demo


# ─────────────────────────────────────────────────────────────────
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
