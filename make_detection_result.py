"""
make_detection_result.py

Extract per-frame YOLO detection results from a video and save them as
image-label pairs (jpg + txt) in the specified output directory.

Label format (normalized YOLO with confidence):
    <class_id> <x_center> <y_center> <width> <height> <confidence>

Usage:
    python make_detection_result.py \
        --model weights/best.pt \
        --video  input.mp4 \
        --output output/frames \
        [--conf 0.25] \
        [--iou  0.45]
"""

import argparse
from pathlib import Path

import cv2


def _save_labels(result, txt_path: Path) -> None:
    """Write YOLO-format detection labels (with confidence) to *txt_path*."""
    boxes = result.boxes
    lines = []
    if boxes is not None and len(boxes):
        # xywhn: normalized (cx, cy, w, h); shape (N, 4)
        xywhn = boxes.xywhn.cpu()
        cls = boxes.cls.cpu()
        conf = boxes.conf.cpu()
        for i in range(len(boxes)):
            cls_id = int(cls[i])
            cx, cy, w, h = xywhn[i].tolist()
            c = float(conf[i])
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {c:.6f}")
    txt_path.write_text("\n".join(lines))


def make_detection_result(
    model_path: str,
    video_path: str,
    output_dir: str,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    show: bool = False,
) -> None:
    """
    Run per-frame inference on *video_path* using *model_path* and save
    annotated frame images together with YOLO label files to *output_dir*.

    The output directory is created if it does not exist.  Existing files
    with the same name are overwritten.

    Args:
        model_path:  Path to a YOLO .pt weights file.
        video_path:  Path to the input video file.
        output_dir:  Directory where frame/label pairs will be saved.
        conf_thresh: Confidence threshold for detections (default 0.25).
        iou_thresh:  IoU threshold for NMS (default 0.45).
        show:        If True, display annotated frames in a GUI window.
                     Press 'q' to quit early.
    """
    from ultralytics import YOLO

    model_p = Path(model_path)
    if not model_p.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    video_p = Path(video_path)
    if not video_p.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model: {model_p}")
    model = YOLO(str(model_p))
    model.overrides["iou"] = iou_thresh

    cap = cv2.VideoCapture(str(video_p))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0

    print(
        f"[INFO] Video  : {video_p.name}  "
        f"({total_frames} frames, "
        f"conf={conf_thresh}, iou={iou_thresh})"
    )
    print(f"[INFO] Output : {out_dir}")

    win_name = "Detection Preview"
    if show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            stem = f"frame_{frame_idx:06d}"
            jpg_path = out_dir / f"{stem}.jpg"
            txt_path = out_dir / f"{stem}.txt"

            # Run inference on the raw BGR frame
            results = model(frame_bgr, conf=conf_thresh, verbose=False)

            for result in results:
                # Save annotated image
                annotated = result.plot()  # BGR numpy array
                cv2.imwrite(str(jpg_path), frame_bgr)

                # Save label file
                _save_labels(result, txt_path)

                if show:
                    cv2.imshow(win_name, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\n[INFO] Interrupted by user (q)")
                        cap.release()
                        cv2.destroyAllWindows()
                        return

            frame_idx += 1
            if frame_idx % 100 == 0 or frame_idx == total_frames:
                print(f"[INFO] {frame_idx} / {total_frames} frames processed", end="\r")
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()

    print(f"\n[INFO] Done — {frame_idx} frames saved to {out_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract per-frame YOLO detections from a video."
    )
    parser.add_argument("--model", required=True, help="Path to YOLO .pt weights file")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument(
        "--output", required=True, help="Output directory for frame/label pairs"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--iou", type=float, default=0.45, help="IoU threshold for NMS (default: 0.45)"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated frames in a GUI window (press q to quit)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    make_detection_result(
        model_path=args.model,
        video_path=args.video,
        output_dir=args.output,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        show=args.show,
    )
