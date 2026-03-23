import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Generator, Optional

import gradio as gr
import yaml

from validate import _ensure_val_txt

_log_q: queue.Queue = queue.Queue()
_proc: Optional[subprocess.Popen] = None

_TRAIN_SCRIPT = """\
import sys
import yaml
from ultralytics import YOLO

if __name__ == "__main__":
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
