# make_detection_result — 사용 설명서

YOLO `.pt` 모델과 동영상을 입력으로 받아, 프레임별 검출 결과를 이미지-라벨 쌍으로 저장하는 스크립트입니다.

---

## 동작 흐름

```
모델 로드 (.pt)
    ↓
동영상 열기 (VideoCapture)
    ↓
프레임 단위 순회
    ↓
YOLO 추론 (conf / iou 적용)
    ↓
어노테이션 이미지 저장  →  frame_XXXXXX.jpg
    ↓
검출 라벨 저장          →  frame_XXXXXX.txt
    ↓ (--show 옵션)
GUI 창에 현재 프레임 표시
    ↓
전체 프레임 완료 또는 'q' 입력 시 종료
```

---

## 출력 파일

프레임마다 동일한 stem을 가진 파일 2개가 출력 디렉터리에 저장됩니다.

| 파일 | 내용 |
|------|------|
| `frame_000000.jpg` | YOLO가 Bbox를 그린 어노테이션 이미지 |
| `frame_000000.txt` | 해당 프레임의 검출 라벨 |

### 라벨 포맷 (정규화 YOLO + confidence)

```
<class_id> <x_center> <y_center> <width> <height> <confidence>
```

- 모든 좌표값은 이미지 크기 기준으로 정규화된 값 (0.0 ~ 1.0)
- 검출 결과가 없는 프레임은 빈 txt 파일로 저장됨
- 소수점 6자리 고정

**예시:**
```
0 0.512340 0.483210 0.123456 0.234567 0.912300
2 0.231000 0.761200 0.089000 0.145000 0.763400
```

---

## 실행 옵션

| 옵션 | 필수 | 기본값 | 설명 |
|------|:----:|--------|------|
| `--model` | ✅ | — | YOLO `.pt` 가중치 파일 경로 |
| `--video` | ✅ | — | 입력 동영상 파일 경로 |
| `--output` | ✅ | — | 프레임/라벨 저장 디렉터리 (없으면 자동 생성) |
| `--conf` | | `0.25` | 검출 confidence threshold |
| `--iou` | | `0.45` | NMS IoU threshold |
| `--show` | | `False` | GUI 창에 현재 처리 프레임 표시 |

---

## 사용 예시

### 기본 실행

```bash
python make_detection_result.py \
    --model  weights/best.pt \
    --video  input.mp4 \
    --output output/frames
```

### Threshold 조정

```bash
python make_detection_result.py \
    --model  weights/best.pt \
    --video  input.mp4 \
    --output output/frames \
    --conf   0.5 \
    --iou    0.3
```

### GUI 미리보기 활성화

```bash
python make_detection_result.py \
    --model  weights/best.pt \
    --video  input.mp4 \
    --output output/frames \
    --show
```

> `--show` 모드에서는 처리 중 별도 창(`Detection Preview`)이 열립니다.
> 처리를 중단하려면 창에 포커스를 두고 **`q`** 키를 누릅니다.

---

## Python API

스크립트를 직접 임포트하여 사용할 수도 있습니다.

```python
from make_detection_result import make_detection_result

make_detection_result(
    model_path="weights/best.pt",
    video_path="input.mp4",
    output_dir="output/frames",
    conf_thresh=0.25,
    iou_thresh=0.45,
    show=False,
)
```

---

## 관련 코드

| 함수 | 역할 |
|------|------|
| `make_detection_result` | 메인 처리 함수 — 모델 로드, 프레임 순회, 저장 |
| `_save_labels` | 단일 프레임의 검출 결과를 YOLO 포맷 txt로 저장 |
| `_parse_args` | CLI 인수 파싱 |
