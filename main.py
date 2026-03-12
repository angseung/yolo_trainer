"""
YOLO 학습 & 검증 UI  —  Gradio + Ultralytics (COCO2017)

의존성:
    pip install gradio ultralytics opencv-python-headless pyyaml
"""

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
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

# 박스 색상 (BGR)
_COLOR_GT = (0, 210, 0)  # 초록: Ground Truth
_COLOR_TP = (0, 210, 255)  # 하늘: True Positive (매칭된 예측)
_COLOR_FP = (0, 0, 220)  # 빨강: False Positive

_log_q: queue.Queue = queue.Queue()
_proc: Optional[subprocess.Popen] = None

# subprocess에서 실행할 학습 스크립트 (임시 파일로 저장)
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


# ─────────────────────────────────────────────────────────────────
# 설정 빌드 & YAML 미리보기
# ─────────────────────────────────────────────────────────────────
def build_config(
    model: str,
    data_yaml: str,
    epochs: int,
    batch: int,
    imgsz: str,
    lr0: float,
    lrf: float,
    momentum: float,
    weight_decay: float,
    project: str,
    name: str,
    save_period: int,
    device: str,
    workers: int,
    patience: int,
    val_during_train: bool,
    resume: bool,
    amp: bool,
) -> dict:
    return {
        "model": model,
        "data": data_yaml,
        "epochs": int(epochs),
        "batch": int(batch),
        "imgsz": int(imgsz),
        "lr0": float(lr0),
        "lrf": float(lrf),
        "momentum": float(momentum),
        "weight_decay": float(weight_decay),
        "project": project or "runs/detect",
        "name": name or "exp",
        "save_period": int(save_period),
        "device": device or "0",
        "workers": int(workers),
        "patience": int(patience),
        "val": bool(val_during_train),
        "resume": bool(resume),
        "amp": bool(amp),
    }


def preview_yaml(*args) -> str:
    cfg = build_config(*args)
    return yaml.dump(cfg, default_flow_style=False, allow_unicode=True, sort_keys=False)


# ─────────────────────────────────────────────────────────────────
# 학습 실행 (subprocess + 실시간 로그 스트리밍)
# ─────────────────────────────────────────────────────────────────
def _reader_thread(proc: subprocess.Popen) -> None:
    """stdout 라인을 읽어 전역 큐에 넣는 백그라운드 스레드"""
    for line in proc.stdout:
        _log_q.put(line.rstrip("\n"))
    proc.wait()
    _log_q.put("__DONE__")


def start_training(*args) -> Generator:
    """
    학습을 subprocess로 실행하고 로그를 실시간으로 yield.
    Outputs: (log_textbox, train_btn, stop_btn)
    """
    global _proc

    cfg = build_config(*args)
    cfg_path = Path("_train_config.yaml")
    script_path = Path("_train_runner.py")

    cfg_path.write_text(
        yaml.dump(cfg, default_flow_style=False, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    script_path.write_text(_TRAIN_SCRIPT, encoding="utf-8")

    # 큐 초기화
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

    while True:
        try:
            line = _log_q.get(timeout=0.3)
        except queue.Empty:
            yield log_acc, gr.update(interactive=False), gr.update(interactive=True)
            continue

        if line == "__DONE__":
            log_acc += "\n🎉 학습 완료!\n"
            yield log_acc, gr.update(interactive=True), gr.update(interactive=False)
            break

        log_acc += line + "\n"
        yield log_acc, gr.update(interactive=False), gr.update(interactive=True)


def stop_training() -> str:
    global _proc
    if _proc and _proc.poll() is None:
        _proc.terminate()
        return "⛔ 학습 중단 요청됨\n"
    return "실행 중인 학습 프로세스가 없습니다.\n"


# ─────────────────────────────────────────────────────────────────
# 검증 유틸리티
# ─────────────────────────────────────────────────────────────────
def _compute_iou(box_a: list, box_b: list) -> float:
    """두 [x1, y1, x2, y2] 박스의 IoU 계산"""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _xywh_to_xyxy(x: float, y: float, w: float, h: float) -> list:
    return [x, y, x + w, y + h]


def _per_image_score(
    gt_boxes: list,
    pred_boxes: list,
    iou_thresh: float,
) -> tuple[float, set, set]:
    """
    TP / (TP + FP + FN) 계산 (Jaccard index on detections)
    Returns:
        score (float), matched_gt_indices (set), matched_pred_indices (set)
    """
    matched_gt: set = set()
    matched_pred: set = set()

    for pi, (px1, py1, px2, py2, *_) in enumerate(pred_boxes):
        best_iou, best_gi = 0.0, -1
        for gi, (gx1, gy1, gx2, gy2, *_) in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = _compute_iou([px1, py1, px2, py2], [gx1, gy1, gx2, gy2])
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_iou >= iou_thresh and best_gi >= 0:
            matched_gt.add(best_gi)
            matched_pred.add(pi)

    tp = len(matched_gt)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    denom = tp + fp + fn
    if denom == 0:
        return (1.0, matched_gt, matched_pred)
    return tp / denom, matched_gt, matched_pred


def _draw_boxes(
    img_bgr: np.ndarray,
    gt_boxes: list,
    pred_boxes: list,
    matched_pred: set,
    class_names: list,
) -> np.ndarray:
    """
    GT(초록), TP 예측(하늘), FP 예측(빨강)을 이미지에 렌더링
    gt_boxes  : [[x1,y1,x2,y2, label_str], ...]
    pred_boxes: [[x1,y1,x2,y2, conf, cls_id], ...]
    """
    img = img_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for x1, y1, x2, y2, lbl in gt_boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), _COLOR_GT, 2)
        cv2.putText(
            img,
            f"GT:{lbl}",
            (int(x1), max(int(y1) - 4, 10)),
            font,
            0.45,
            _COLOR_GT,
            1,
            cv2.LINE_AA,
        )

    for i, (x1, y1, x2, y2, conf, cls_id) in enumerate(pred_boxes):
        color = _COLOR_TP if i in matched_pred else _COLOR_FP
        lbl = (
            class_names[int(cls_id)]
            if int(cls_id) < len(class_names)
            else str(int(cls_id))
        )
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(
            img,
            f"{lbl} {conf:.2f}",
            (int(x1), int(y2) + 14),
            font,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    return img


# ─────────────────────────────────────────────────────────────────
# 검증 실행
# ─────────────────────────────────────────────────────────────────
def run_validation(
    model_path: str,
    data_yaml_path: str,
    n_samples: int,
    iou_thresh: float,
    conf_thresh: float,
) -> tuple[str, list, list]:
    """
    1) model.val() 로 전체 평가 지표 계산
    2) val2017 이미지에서 정상/오류 샘플 각 n개 추출 & 시각화

    Returns:
        metrics_md  : Markdown 형식 평가 지표 문자열
        correct_imgs: Gallery용 [(np.ndarray, caption), ...]
        incorrect_imgs: Gallery용 [(np.ndarray, caption), ...]
    """
    import random
    from ultralytics import YOLO

    # ── 입력 검증 ─────────────────────────────
    if not model_path or not Path(model_path).exists():
        return "❌ 모델 경로가 올바르지 않습니다.", [], []
    if not data_yaml_path or not Path(data_yaml_path).exists():
        return "❌ 데이터 YAML 경로가 올바르지 않습니다.", [], []

    model = YOLO(model_path)

    # ── 전체 지표 ─────────────────────────────
    val_result = model.val(data=data_yaml_path, conf=conf_thresh, verbose=False)
    m = val_result.box
    metrics_md = (
        "### 📊 Evaluation Metrics\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| **mAP@50** | `{m.map50:.4f}` |\n"
        f"| **mAP@50-95** | `{m.map:.4f}` |\n"
        f"| **Precision** | `{m.mp:.4f}` |\n"
        f"| **Recall** | `{m.mr:.4f}` |\n"
        f"| conf threshold | `{conf_thresh}` |\n"
        f"| IoU threshold | `{iou_thresh}` |\n"
    )

    # ── 데이터 경로 파싱 ──────────────────────
    with open(data_yaml_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    dataset_root = Path(data_cfg.get("path", "."))
    val_img_rel = data_cfg.get("val", "images/val2017")
    val_img_dir = dataset_root / val_img_rel
    ann_file = dataset_root / "annotations" / "instances_val2017.json"

    class_names = data_cfg.get("names", [])
    if isinstance(class_names, dict):
        class_names = [class_names[i] for i in sorted(class_names)]

    if not ann_file.exists():
        note = (
            "\n\n⚠️ `instances_val2017.json` 을 찾을 수 없어 샘플 시각화를 건너뜁니다."
        )
        return metrics_md + note, [], []

    # ── COCO annotation 로드 ──────────────────
    with open(ann_file, encoding="utf-8") as f:
        coco_data = json.load(f)

    # COCO category_id → YOLO 0-index 매핑 (category_id 오름차순 정렬 기준)
    sorted_cat_ids = sorted(c["id"] for c in coco_data["categories"])
    coco_cat_to_yolo = {cid: idx for idx, cid in enumerate(sorted_cat_ids)}

    img_id_to_info = {img["id"]: img for img in coco_data["images"]}
    img_id_to_anns: dict = {}
    for ann in coco_data["annotations"]:
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    # ── 이미지별 샘플링 ───────────────────────
    all_img_ids = list(img_id_to_info.keys())
    random.shuffle(all_img_ids)

    correct_imgs: list = []
    incorrect_imgs: list = []
    checked = 0
    max_check = n_samples * 30  # 탐색 상한

    for img_id in all_img_ids:
        if len(correct_imgs) >= n_samples and len(incorrect_imgs) >= n_samples:
            break
        if checked >= max_check:
            break

        checked += 1
        img_info = img_id_to_info[img_id]
        img_path = val_img_dir / img_info["file_name"]
        if not img_path.exists():
            continue

        anns = img_id_to_anns.get(img_id, [])
        if not anns:
            continue

        # GT 박스 구성 [x1, y1, x2, y2, label_str]
        gt_boxes = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            cls_idx = coco_cat_to_yolo.get(ann["category_id"], -1)
            lbl = class_names[cls_idx] if 0 <= cls_idx < len(class_names) else "?"
            gt_boxes.append(_xywh_to_xyxy(x, y, w, h) + [lbl])

        # 예측 박스 구성 [x1, y1, x2, y2, conf, cls_id]
        preds = model.predict(str(img_path), conf=conf_thresh, verbose=False)
        boxes = preds[0].boxes
        pred_boxes = []
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy()
            pred_boxes = [[*xyxy[i], confs[i], cls_ids[i]] for i in range(len(xyxy))]

        score, _, matched_pred = _per_image_score(gt_boxes, pred_boxes, iou_thresh)

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        vis = _draw_boxes(img_bgr, gt_boxes, pred_boxes, matched_pred, class_names)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        caption = (
            f"{img_info['file_name']} | "
            f"score={score:.2f} | GT={len(gt_boxes)} | Pred={len(pred_boxes)}"
        )

        if score >= 0.7 and len(correct_imgs) < n_samples:
            correct_imgs.append((vis_rgb, caption))
        elif score < 0.4 and len(incorrect_imgs) < n_samples:
            incorrect_imgs.append((vis_rgb, caption))

    return metrics_md, correct_imgs, incorrect_imgs


# ─────────────────────────────────────────────────────────────────
# Gradio UI 구성
# ─────────────────────────────────────────────────────────────────
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="YOLO Trainer", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🔍 YOLO 학습 & 검증 UI\n"
            "Ultralytics YOLO × COCO2017 | 학습 설정 → 실시간 로그 → 검증 시각화"
        )

        with gr.Tabs():
            # ── Tab 1: 학습 설정 ─────────────────────────────────
            with gr.Tab("🔧 학습 설정"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 모델 / 데이터 / 환경")
                        model_sel = gr.Dropdown(
                            YOLO_MODELS, value="yolov8n.pt", label="YOLO 모델"
                        )
                        data_yaml = gr.Textbox(
                            value="/data/coco/coco.yaml",
                            label="데이터 YAML 경로",
                        )
                        project = gr.Textbox(value="runs/detect", label="프로젝트 경로")
                        name = gr.Textbox(value="coco_exp", label="실험 이름")
                        device = gr.Textbox(
                            value="0",
                            label="Device",
                            info="예: 0 / 0,1 / cpu",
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
                        batch = gr.Slider(1, 128, value=16, step=1, label="Batch Size")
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

                # 모든 입력을 리스트로 묶어 재사용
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
                ]

                with gr.Row():
                    preview_btn = gr.Button("👁 YAML 미리보기", variant="secondary")
                    train_btn = gr.Button("🚀 학습 시작", variant="primary")
                    stop_btn = gr.Button(
                        "⛔ 학습 중단", variant="stop", interactive=False
                    )

                yaml_preview = gr.Code(
                    language="yaml", label="설정 YAML 미리보기", lines=14
                )
                log_output = gr.Textbox(
                    label="학습 로그",
                    lines=22,
                    max_lines=200,
                    autoscroll=True,
                    interactive=False,
                    show_copy_button=True,
                )

                preview_btn.click(
                    fn=preview_yaml,
                    inputs=all_inputs,
                    outputs=yaml_preview,
                )
                train_btn.click(
                    fn=start_training,
                    inputs=all_inputs,
                    outputs=[log_output, train_btn, stop_btn],
                )
                stop_btn.click(
                    fn=stop_training,
                    outputs=log_output,
                )

            # ── Tab 2: 검증 결과 ─────────────────────────────────
            with gr.Tab("📊 검증 결과"):
                with gr.Row():
                    with gr.Column(scale=2):
                        val_model_path = gr.Textbox(
                            label="모델 경로 (.pt)",
                            placeholder="runs/detect/coco_exp/weights/best.pt",
                        )
                        val_data_yaml = gr.Textbox(
                            label="데이터 YAML 경로",
                            placeholder="/data/coco/coco.yaml",
                        )
                    with gr.Column(scale=1):
                        n_samples = gr.Slider(
                            1,
                            20,
                            value=5,
                            step=1,
                            label="샘플 수 (정상 / 오류 각각)",
                        )
                        iou_thresh_val = gr.Slider(
                            0.1,
                            0.9,
                            value=0.5,
                            step=0.05,
                            label="IoU Threshold (매칭 기준)",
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

                with gr.Row():
                    with gr.Column():
                        gr.Markdown(
                            "### ✅ 정상 검출 샘플\n"
                            "<span style='color:#00c800'>■</span> GT &nbsp;"
                            "<span style='color:#00c8ff'>■</span> TP 예측 &nbsp;"
                            "<span style='color:#dd0000'>■</span> FP 예측"
                        )
                        correct_gallery = gr.Gallery(
                            label="정상 검출 (score ≥ 0.7)",
                            columns=3,
                            height=420,
                            object_fit="contain",
                        )
                    with gr.Column():
                        gr.Markdown(
                            "### ❌ 검출 오류 샘플\n"
                            "<span style='color:#00c800'>■</span> GT &nbsp;"
                            "<span style='color:#00c8ff'>■</span> TP 예측 &nbsp;"
                            "<span style='color:#dd0000'>■</span> FP 예측"
                        )
                        incorrect_gallery = gr.Gallery(
                            label="검출 오류 (score < 0.4)",
                            columns=3,
                            height=420,
                            object_fit="contain",
                        )

                val_btn.click(
                    fn=run_validation,
                    inputs=[
                        val_model_path,
                        val_data_yaml,
                        n_samples,
                        iou_thresh_val,
                        conf_thresh_val,
                    ],
                    outputs=[metrics_output, correct_gallery, incorrect_gallery],
                )

    return demo


# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = build_ui()
    app.launch(server_port=7860, share=False)
