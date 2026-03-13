from pathlib import Path

import gradio as gr
import yaml

from constants import _IMG_EXTS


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
