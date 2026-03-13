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
