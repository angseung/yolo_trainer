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
