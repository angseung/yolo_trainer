"""
YOLO 학습 & 검증 & 테스트 UI  —  Gradio + Ultralytics (COCO2017)

의존성:
    pip install gradio ultralytics opencv-python-headless pyyaml
"""

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog
from typing import Generator, Optional

import cv2
import gradio as gr
import numpy as np
import yaml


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
model.train(**cfg)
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
/* Let the container size itself around the textarea + label naturally,
   but prevent it from ever growing beyond a fixed limit */
#log_output {
    max-height: 600px !important;
    overflow: visible !important;
}
"""

_JS_AUTOSCROLL = """
() => {
    // Poll every 300ms and force-scroll the log textarea to the bottom.
    // MutationObserver is unreliable here because Gradio sets textarea.value
    // directly (not via DOM child mutations), so we use setInterval instead.
    let lastScrollHeight = 0;
    setInterval(() => {
        const textarea = document.querySelector('#log_output textarea');
        if (!textarea) return;
        // Only scroll when new content has actually arrived
        if (textarea.scrollHeight !== lastScrollHeight) {
            lastScrollHeight = textarea.scrollHeight;
            textarea.scrollTop = textarea.scrollHeight;
        }
    }, 300);
}
"""


# ─────────────────────────────────────────────────────────────────
# tkinter 파일/폴더 탐색기 헬퍼
# ─────────────────────────────────────────────────────────────────
def _tk_root() -> tk.Tk:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    # Apply Korean-compatible font; fall back gracefully if unavailable
    _apply_korean_font(root)
    return root


def _apply_korean_font(root: tk.Tk) -> None:
    """
    Patch all Tk named fonts to use a Korean-compatible family.
    Modifying nametofont objects propagates to all existing and future widgets,
    which is more reliable than option_add() for filedialog internals.
    """
    candidates = [
        "NanumGothic",  # Ubuntu: fonts-nanum
        "NanumBarunGothic",
        "Noto Sans CJK KR",  # Ubuntu: fonts-noto-cjk
        "Noto Sans KR",
        "Malgun Gothic",  # Windows
        "Apple SD Gothic Neo",  # macOS
        "Dotum",
        "Gulim",
        "DejaVu Sans",  # final fallback (no Korean but no tofu boxes)
    ]
    available = set(tkfont.families(root))
    chosen = next((f for f in candidates if f in available), None)
    if not chosen:
        return

    # Patch every Tk named font that filedialog / dialogs use
    named_fonts = (
        "TkDefaultFont",
        "TkTextFont",
        "TkFixedFont",
        "TkMenuFont",
        "TkHeadingFont",
        "TkCaptionFont",
        "TkSmallCaptionFont",
        "TkIconFont",
        "TkTooltipFont",
    )
    for font_name in named_fonts:
        try:
            tkfont.nametofont(font_name).configure(family=chosen, size=10)
        except tk.TclError:
            pass  # Font name not available on this platform


def browse_file(filetypes: list, title: str = "파일 선택") -> str:
    root = _tk_root()
    path = filedialog.askopenfilename(
        parent=root,
        title=title,
        initialdir=os.path.expanduser("~"),
        filetypes=filetypes,
    )
    root.destroy()
    return path or ""


def browse_folder(title: str = "폴더 선택") -> str:
    root = _tk_root()
    path = filedialog.askdirectory(
        parent=root,
        title=title,
        initialdir=os.path.expanduser("~"),
    )
    root.destroy()
    return path or ""


def browse_file_or_folder(current: str = "") -> str:
    """이미지/이미지 폴더 입력용 — 파일 또는 폴더 중 선택"""
    root = _tk_root()
    choice: dict = {"v": None}

    win = tk.Toplevel(root)
    win.title("입력 유형 선택")
    win.attributes("-topmost", True)
    win.resizable(False, False)
    win.grab_set()
    tk.Label(win, text="입력 유형을 선택하세요", padx=20, pady=10).pack()
    frm = tk.Frame(win)
    frm.pack(pady=(0, 12))

    def _f():
        choice["v"] = "file"
        win.destroy()

    def _d():
        choice["v"] = "folder"
        win.destroy()

    tk.Button(frm, text="📄 파일 선택", width=14, command=_f).pack(side="left", padx=8)
    tk.Button(frm, text="📁 폴더 선택", width=14, command=_d).pack(side="left", padx=8)
    root.wait_window(win)

    if choice["v"] == "file":
        path = filedialog.askopenfilename(
            parent=root,
            title="파일 선택",
            initialdir=os.path.expanduser("~"),
            filetypes=_IMG_TYPES,
        )
    elif choice["v"] == "folder":
        path = filedialog.askdirectory(
            parent=root,
            title="폴더 선택",
            initialdir=os.path.expanduser("~"),
        )
    else:
        path = ""

    root.destroy()
    return path or current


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
    proc.wait()
    _log_q.put(("done", ""))


def start_training(*args) -> Generator:
    global _proc

    cfg = build_config(*args)
    cfg_path = Path("_train_config.yaml")
    script_path = Path("_train_runner.py")
    cfg_path.write_text(
        yaml.dump(cfg, default_flow_style=False, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    script_path.write_text(_TRAIN_SCRIPT, encoding="utf-8")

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
            log_acc += "\n🎉 학습 완료!\n"
            yield log_acc, gr.update(interactive=True), gr.update(interactive=False)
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

    # txt 파일이 이미 있으면 스킵
    if val_txt.exists():
        return

    # images/val2017 디렉토리에서 이미지 경로 수집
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
def run_validation(model_path, data_yaml_path, iou_thresh, conf_thresh):
    from ultralytics import YOLO

    if not model_path or not Path(model_path).exists():
        return "❌ 모델 경로가 올바르지 않습니다."
    if not data_yaml_path or not Path(data_yaml_path).exists():
        return "❌ 데이터 YAML 경로가 올바르지 않습니다."

    print(f"[VAL] 모델 로딩: {model_path}")
    model = YOLO(model_path)

    # Auto-generate val2017.txt if missing
    with open(data_yaml_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    try:
        _ensure_val_txt(data_cfg)
    except FileNotFoundError as e:
        return f"❌ {e}"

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

    return summary + per_class


# ─────────────────────────────────────────────────────────────────
# 테스트 추론
# ─────────────────────────────────────────────────────────────────
def run_test_inference(
    model_path,
    conf_thresh,
    iou_thresh,
    input_path,
    progress=gr.Progress(),
):
    from ultralytics import YOLO

    _FAIL = ("", [], 0, None, gr.update(visible=False), "")

    if not model_path or not Path(model_path).exists():
        return ("❌ 모델 경로가 올바르지 않습니다.",) + _FAIL[1:]
    p = Path(input_path.strip()) if input_path else Path("")
    if not p.exists():
        return ("❌ 입력 경로가 올바르지 않습니다.",) + _FAIL[1:]

    print(f"[TEST] 모델 로딩: {model_path}")
    model = YOLO(model_path)
    model.overrides["iou"] = iou_thresh

    # ── 입력 타입 분류 ────────────────────────
    img_files = []

    if p.is_dir():
        img_files = sorted(f for f in p.iterdir() if f.suffix.lower() in _IMG_EXTS)
        if not img_files:
            return (
                f"❌ 폴더 안에서 지원되는 이미지 파일을 찾을 수 없습니다.\n"
                f"경로: {p}\n"
                f"지원 형식: {', '.join(sorted(_IMG_EXTS))}",
            ) + _FAIL[1:]
    elif p.suffix.lower() in _IMG_EXTS:
        img_files = [p]
    else:
        return (
            f"❌ 지원하지 않는 파일 형식입니다: {p.suffix}\n"
            f"지원 이미지 형식: {', '.join(sorted(_IMG_EXTS))}",
        ) + _FAIL[1:]

    # ── 이미지 처리 ───────────────────────────
    total = len(img_files)
    save_dir = Path(tempfile.mkdtemp(prefix="yolo_test_"))
    print(f"[TEST] 추론 시작  |  이미지 {total}장  |  저장 경로: {save_dir}")
    processed = []

    for i, fp in enumerate(img_files):
        progress((i + 1) / total, desc=f"이미지 처리 중: {i + 1} / {total}")
        print(f"[TEST] ({i + 1}/{total}) {fp.name}", end="\r", flush=True)
        results = model(str(fp), conf=conf_thresh, verbose=False)
        for result in results:
            out_path = save_dir / fp.name
            result.save(filename=str(out_path))  # YOLO saves annotated image
            img_bgr = cv2.imread(str(out_path))  # reload the saved result
            if img_bgr is not None:
                processed.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    print(f"\n[TEST] 완료  |  {len(processed)}장 처리됨  |  저장 경로: {save_dir}")

    if not processed:
        return ("❌ 처리 가능한 이미지가 없습니다.",) + _FAIL[1:]
    return (
        f"✅ 이미지 {len(processed)}장 처리 완료  |  저장 경로: {save_dir}",
        processed,
        0,
        processed[0],
        gr.update(visible=True),
        f"1 / {len(processed)}",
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
    with gr.Row():
        tb = gr.Textbox(
            value=value,
            label=label,
            placeholder=placeholder,
            scale=8,
            min_width=200,
        )
        btn = gr.Button(btn_label, scale=1, min_width=52)
    if btn_fn:
        btn.click(fn=btn_fn, inputs=tb, outputs=tb)
    return tb, btn


# ─────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="YOLO Trainer", js=_JS_AUTOSCROLL, css=_CSS) as demo:
        gr.Markdown("# 🔍 YOLO 학습 & 검증 & 테스트 UI\nUltralytics YOLO × COCO2017")

        with gr.Tabs():

            # ── Tab 1: 학습 설정 ──────────────────────────────────
            with gr.Tab("🔧 학습 설정"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 모델 / 데이터 / 환경")
                        model_sel = gr.Dropdown(
                            YOLO_MODELS, value="yolov8n.pt", label="YOLO 모델"
                        )
                        data_yaml, _ = _path_row(
                            label="데이터 YAML 경로",
                            value="./data/coco.yaml",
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
                            resume = gr.Checkbox(value=False, label="Resume")
                            amp = gr.Checkbox(value=True, label="AMP")
                            val_during_train = gr.Checkbox(
                                value=True, label="Val during train"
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

                with gr.Accordion("🎨 Augmentation 설정", open=False):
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

                all_inputs = [
                    model_sel,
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
                preview_btn.click(
                    fn=preview_yaml, inputs=all_inputs, outputs=yaml_preview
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
                fn=start_training,
                inputs=all_inputs,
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
                            placeholder="/data/coco/coco.yaml",
                            btn_fn=lambda _: browse_file(
                                _YAML_TYPES, "데이터 YAML 선택"
                            ),
                        )
                    with gr.Column(scale=1):
                        iou_thresh_val = gr.Slider(
                            0.1, 0.9, value=0.5, step=0.05, label="IoU Threshold"
                        )
                        conf_thresh_val = gr.Slider(
                            0.05,
                            0.95,
                            value=0.25,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        val_btn = gr.Button("🔎 검증 실행", variant="primary")

                metrics_output = gr.Markdown()

                val_btn.click(
                    fn=run_validation,
                    inputs=[
                        val_model_path,
                        val_data_yaml,
                        iou_thresh_val,
                        conf_thresh_val,
                    ],
                    outputs=metrics_output,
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
                    inputs=[test_model_path, test_conf, test_iou, test_input_path],
                    outputs=[
                        test_status,
                        test_images_state,
                        test_idx_state,
                        result_img,
                        img_section,
                        counter_lbl,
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
    app = build_ui()
    app.launch(server_port=7860, share=False, theme=gr.themes.Soft())
