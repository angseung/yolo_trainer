import gradio as gr

from constants import (
    YOLO_MODELS,
    IMGSZ_OPTIONS,
    AUTO_AUG_OPTIONS,
    _PT_TYPES,
    _YAML_TYPES,
)
from dialog import browse_file, browse_folder, browse_file_or_folder
from oversample import analyze_oversample, run_oversample
from train import start_training, stop_training, preview_yaml
from validate import run_validation
from test import run_test_inference, navigate_image
from ui.styles import _JS_TOGGLE_RESUME
from ui.components import _path_row


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="YOLO Trainer") as demo:
        gr.Markdown("# 🔍 YOLO 학습 & 검증 & 테스트 UI")

        with gr.Tabs():

            # ── Tab 0: 데이터셋 재구성 ─────────────────────────────────
            with gr.Tab("📊 데이터셋 재구성"):
                import tempfile
                from pathlib import Path as _Path

                gr.Markdown(
                    "데이터셋의 클래스 불균형을 분석하고, "
                    "복원 추출 기반 역빈도 가중치로 새 학습 데이터셋을 구성합니다."
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        os_yaml, _ = _path_row(
                            label="데이터 YAML 경로",
                            placeholder="data/coco.yaml",
                            btn_fn=lambda _: browse_file(
                                _YAML_TYPES, "데이터 YAML 선택"
                            ),
                        )
                        os_seed = gr.Number(value=42, label="Random Seed", precision=0)
                        os_weight_mode = gr.Radio(
                            choices=["자동 (IQR)", "수동"],
                            value="자동 (IQR)",
                            label="Max Weight 모드",
                        )
                        os_max_weight = gr.Number(
                            value=10,
                            label="Max Weight",
                            precision=1,
                            info="클래스당 최대 오버 샘플 배율 상한",
                            visible=False,
                        )
                        os_weight_mode.change(
                            fn=lambda mode: gr.update(visible=mode == "수동"),
                            inputs=os_weight_mode,
                            outputs=os_max_weight,
                        )
                        with gr.Row():
                            os_analyze_btn = gr.Button(
                                "🔍 샘플 수 분석", variant="secondary"
                            )
                            os_apply_btn = gr.Button(
                                "✅ 적용", variant="primary", interactive=False
                            )
                        os_log = gr.Textbox(
                            label="분석 로그", interactive=False, lines=16
                        )

                with gr.Row():
                    os_table = gr.Dataframe(
                        headers=["클래스", "원본 수", "재구성 후", "변화량"],
                        datatype=["str", "number", "number", "number"],
                        interactive=False,
                        label="클래스별 객체 수 변화",
                        scale=1,
                    )
                    os_plot = gr.Image(
                        label="클래스 분포",
                        type="filepath",
                        scale=2,
                    )

                _os_plot_path = str(
                    _Path(tempfile.gettempdir()) / "oversample_dist.png"
                )

                def _resolve_max_weight(mode, value):
                    return None if mode == "자동 (IQR)" else float(value)

                def _os_analyze(yaml_path, seed, weight_mode, max_weight):
                    if not yaml_path:
                        return (
                            [],
                            None,
                            "❌ 데이터 YAML 경로를 입력하세요.",
                            gr.update(interactive=False),
                        )
                    rows, report = analyze_oversample(
                        yaml_path,
                        seed=int(seed),
                        plot_path=_os_plot_path,
                        max_weight=_resolve_max_weight(weight_mode, max_weight),
                    )
                    return (
                        rows,
                        _os_plot_path,
                        report,
                        gr.update(interactive=True),
                    )

                def _os_apply(yaml_path, seed, weight_mode, max_weight):
                    if not yaml_path:
                        return "❌ 데이터 YAML 경로를 입력하세요."
                    out_dir = str(_Path(yaml_path).parent / "oversampled")
                    new_yaml, report = run_oversample(
                        yaml_path,
                        out_dir,
                        seed=int(seed),
                        plot_path=_os_plot_path,
                        max_weight=_resolve_max_weight(weight_mode, max_weight),
                    )
                    return report

                os_analyze_btn.click(
                    fn=_os_analyze,
                    inputs=[os_yaml, os_seed, os_weight_mode, os_max_weight],
                    outputs=[os_table, os_plot, os_log, os_apply_btn],
                )
                os_apply_btn.click(
                    fn=_os_apply,
                    inputs=[os_yaml, os_seed, os_weight_mode, os_max_weight],
                    outputs=[os_log],
                )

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

                def _resolve_model(is_resume, use_pt, sel, yaml_path, ckpt):
                    """Resolve the effective model path from UI state."""
                    if is_resume:
                        return ckpt
                    return sel if use_pt else yaml_path

                def _preview_yaml_resolved(
                    is_resume, use_pt, sel, yaml_path, ckpt, *rest
                ):
                    return preview_yaml(
                        _resolve_model(is_resume, use_pt, sel, yaml_path, ckpt), *rest
                    )

                def _start_training_resolved(
                    is_resume, use_pt, sel, yaml_path, ckpt, *rest
                ):
                    yield from start_training(
                        _resolve_model(is_resume, use_pt, sel, yaml_path, ckpt), *rest
                    )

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
                            value="./data/coco.yaml",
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
