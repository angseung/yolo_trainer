# YOLO 학습 & 검증 & 테스트 UI

Gradio + Ultralytics 기반의 YOLO 모델 학습, 검증, 추론 UI 도구입니다.
파일 탐색기는 PyQt6 네이티브 다이얼로그를 사용합니다.

## 설치 및 실행

의존성은 [uv](https://docs.astral.sh/uv/)로 관리합니다.

### uv 설치 (최초 1회)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 의존성 설치

```bash
uv sync
```

> torch/torchvision은 CUDA 12.8 빌드(`cu128`)를 자동으로 설치합니다.
> `pyproject.toml`의 `[tool.uv.sources]`에서 인덱스를 변경할 수 있습니다.

### 실행

```bash
uv run python main.py
```

브라우저에서 `http://localhost:7860` 으로 접속합니다.

---

## 의존성 관리

| 파일 | 역할 |
|------|------|
| `pyproject.toml` | 직접 의존성 선언 (7개 패키지) |
| `uv.lock` | 전체 의존성 잠금 파일 (git에 커밋) |

### 직접 의존성

| 패키지 | 용도 |
|--------|------|
| `gradio` | Web UI 프레임워크 |
| `ultralytics` | YOLO 모델 학습/추론 |
| `opencv-python` | 이미지 읽기/저장 |
| `pyyaml` | 설정 파일 파싱 |
| `PyQt6` | 네이티브 파일 탐색기 다이얼로그 |
| `torch` | 딥러닝 프레임워크 (CUDA 12.8) |
| `torchvision` | 이미지 변환 유틸리티 |

### 패키지 추가/업데이트

```bash
uv add <package>          # 패키지 추가
uv remove <package>       # 패키지 제거
uv sync                   # lockfile 기준으로 환경 동기화
```

---

## 소스코드 구조

```
yolo_gradio/
├── main.py              # 진입점 — QApplication 초기화 + Gradio launch + Qt 이벤트 루프
├── constants.py         # 전역 상수 (모델 목록, 파일 타입 필터, 이미지 확장자 등)
├── dialog.py            # PyQt6 파일/폴더 탐색기 (browse_file, browse_folder 등)
├── train.py             # 학습 로직 (build_config, start_training, stop_training 등)
├── validate.py          # 검증 로직 (run_validation, _ensure_val_txt)
├── test.py              # 추론 로직 (run_test_inference, navigate_image)
├── oversample.py        # 클래스 불균형 해소용 오버샘플링 로직
├── tests/
│   └── test_oversample_dryrun.py  # 오버샘플링 dry-run 테스트
└── ui/
    ├── __init__.py
    ├── styles.py        # CSS 스타일 및 JS 스크립트 문자열
    ├── components.py    # 재사용 UI 컴포넌트 (_path_row)
    └── app.py           # Gradio UI 레이아웃 전체 (build_ui)
```

### 모듈별 설명

| 파일 | 역할 |
|------|------|
| `main.py` | 진입점. Qt 앱 생성 → UI 빌드 → Gradio 서버 실행 → Qt 이벤트 루프 |
| `constants.py` | `YOLO_MODELS`, `IMGSZ_OPTIONS`, 파일 타입 필터 등 공유 상수 |
| `dialog.py` | Gradio 워커 스레드에서 Qt 메인 스레드로 다이얼로그 요청을 dispatch하는 큐 메커니즘 포함 |
| `train.py` | YAML 설정 빌드, 서브프로세스로 학습 실행, 로그 스트리밍 |
| `validate.py` | Ultralytics `model.val()` 실행 및 mAP/Precision/Recall 결과 포맷팅 |
| `test.py` | 이미지/폴더 추론 실행, 결과 이미지 저장 및 갤러리 네비게이션 |
| `oversample.py` | 클래스 불균형 분석 및 오버샘플링 데이터셋 생성 |
| `ui/styles.py` | 로그창 고정 높이 CSS, 자동 스크롤 JS, Resume 딤 처리 JS |
| `ui/components.py` | 텍스트박스 + 탐색기 버튼을 한 Row로 묶는 `_path_row()` 헬퍼 |
| `ui/app.py` | 5개 탭(오버샘플링 / 학습 설정 / 학습 터미널 / 검증 / 테스트) UI 구성 |

### 의존성 흐름

```
main.py
  └── ui/app.py
        ├── oversample.py
        │     └── constants.py
        ├── train.py
        │     └── validate.py (_ensure_val_txt)
        │           └── constants.py
        ├── validate.py
        │     └── constants.py
        ├── test.py
        │     └── constants.py
        ├── dialog.py
        │     └── constants.py
        └── ui/styles.py, ui/components.py
```

---

## UI 탭 구성

| 탭 | 기능 |
|----|------|
| 📊 오버샘플링 | 클래스 불균형 분석 및 균형 잡힌 데이터셋 재구성 |
| 🔧 학습 설정 | 모델/데이터/하이퍼파라미터/Augmentation 설정 및 학습 시작 |
| 🖥️ 학습 터미널 | 학습 로그 실시간 출력 |
| 📊 정량적 성능 검증 | mAP@50, mAP@50-95, Precision, Recall 및 클래스별 지표 |
| 🧪 테스트 | 이미지/폴더 추론 및 결과 갤러리 |

---

## 데이터 재구성

클래스 불균형 문제를 완화하기 위해 복원 추출(resampling with replacement) 기반의 데이터셋 재구성 기능을 제공합니다.

### 알고리즘

1. **모집단 구성** — 학습 데이터셋의 모든 레이블 파일을 스캔하여 클래스별 객체 수 집계
2. **표본 추출** — 모집단에서 복원 추출로 표본을 뽑아 클래스 분포 추정
   - 표본 크기: `n = min(N, max(50×K, 1000))` (K = 클래스 수, N = 전체 객체 수)
   - 클래스당 기대 표본 수 50개 기준 — CLT 적용 가능한 보수적 최소값
3. **역빈도 가중치 계산** — 표본 분포를 균등하게 만드는 가중치 산출
   - `w[k] = max_sample_count / sample_count[k]`
   - 상한(**Max Weight**): 극희소 클래스의 weight 폭발 방지
     - **자동 (IQR)**: 원시 가중치 분포의 Tukey fence `Q3 + 1.5 × IQR` 를 상한으로 자동 결정
     - **수동**: UI에서 직접 입력한 값을 상한으로 사용
4. **이미지 가중치 결정** — 이미지 내 클래스 중 최대 가중치를 해당 이미지의 가중치로 사용
5. **복원 추출로 데이터셋 재구성** — 원본과 동일한 크기(N_original)로 이미지를 가중치 비례 추출

### 결과물

- 출력 경로: `{data.yaml 위치}/oversampled/`
- 중복 선택된 이미지는 `<stem>_rs{k}.<ext>` 형식으로 복사
- 새 `data.yaml` 파일 자동 생성 (train 경로가 재구성된 데이터셋을 가리킴)

### UI 사용법

1. **📊 오버샘플링** 탭 선택
2. `데이터 YAML 경로` 입력
3. `Random Seed` 조정 (기본값: 42)
4. `Max Weight 모드` 선택
   - **자동 (IQR)** (기본): 데이터 분포에서 Tukey fence로 상한 자동 결정
   - **수동**: `Max Weight` 입력 필드에 직접 값 입력
5. `🔍 샘플 수 분석` 클릭 → 클래스별 원본/재구성 후 객체 수 비교표 및 분포 그래프 확인
6. `✅ 적용` 클릭 → 데이터셋 실제 생성

### dry-run 테스트

```bash
# 기본 실행 (data/coco.yaml, seed=42, 그래프 저장)
uv run python tests/test_oversample_dryrun.py

# 옵션 지정
uv run python tests/test_oversample_dryrun.py data/coco.yaml --seed 123 --plot out/dist.png

# 그래프 없이
uv run python tests/test_oversample_dryrun.py --no-plot
```
