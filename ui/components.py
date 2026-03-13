import gradio as gr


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
