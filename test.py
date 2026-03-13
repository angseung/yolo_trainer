from pathlib import Path

import cv2
import gradio as gr

from constants import _IMG_EXTS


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
