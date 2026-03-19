# Dataset Resampling — Algorithm Reference

YOLO 데이터셋의 클래스 불균형을 완화하기 위한 복원 추출 기반 재구성 알고리즘입니다.

---

## 전체 흐름

```
레이블 스캔
    ↓
객체 단위 모집단 구성   (class_counts)
    ↓
모집단에서 복원 추출    (sample_counts)
    ↓
미추출 클래스 보완
    ↓
IQR / 수동 상한 결정   (max_weight)
    ↓
역빈도 가중치 계산      (class_weights)
    ↓
이미지 단위 가중치 결정 (img_weight = max 집계)
    ↓
이미지 복원 추출        (random.choices)
    ↓
중복 이미지 복사 저장   (<stem>_rs{k}.<ext>)
```

---

## Step 1 — 레이블 스캔 및 모집단 구성

모든 학습 이미지의 레이블 파일을 순회하여 클래스별 객체 수를 집계합니다.

```python
class_counts: dict[int, int] = {}
img_classes:  dict[Path, list[int]] = {}

for img in img_paths:
    lbl = _label_for_image(img)
    classes = _read_classes(lbl) if lbl else []
    img_classes[img] = classes
    for c in classes:
        class_counts[c] = class_counts.get(c, 0) + 1
```

- `class_counts` : 클래스별 **전체 객체 수** (정확한 모집단 분포)
- `img_classes`  : 이미지별 포함 클래스 목록 (이후 이미지 가중치 계산에 사용)

이미지와 레이블 파일의 대응은 `images/` → `labels/` 경로 치환으로 탐색합니다.

---

## Step 2 — 객체 단위 복원 추출

모집단에서 크기 `n`의 표본을 복원 추출하여 클래스 분포를 추정합니다.

```python
N = sum(class_counts.values())   # 전체 객체 수
K = len(class_counts)            # 클래스 수

n = min(N, max(50 * K, 1_000))

population = [cls for cls, cnt in class_counts.items() for _ in range(cnt)]
sample     = rng.choices(population, k=n)
sample_counts = Counter(sample)
```

### 표본 크기 결정 근거

| 항 | 값 | 의미 |
|---|---|---|
| `50 × K` | 클래스당 50개 기대 | CLT 적용을 위한 최소 표본 크기 (보수적 기준, rule-of-thumb 30보다 높음) |
| `1_000` | 하한 | 소규모 데이터셋에서 n이 너무 작아지는 것을 방지 |
| `min(N, ...)` | 상한 | 모집단보다 큰 표본 방지 |

> N < 1000 인 소규모 데이터셋에서는 `n = N`이 되어 전수 추출과 동일합니다.

---

## Step 3 — 미추출 클래스 보완

`n << N`이고 특정 클래스가 극도로 희소하면 표본에서 아예 등장하지 않을 수 있습니다.
이 경우 가중치 계산 시 0으로 나누는 문제가 발생하므로 비율 기반으로 추정합니다.

```python
for cls, cnt in class_counts.items():
    if cls not in sample_counts:
        sample_counts[cls] = max(1, round(cnt / N * n))
```

- 모집단 비율(`cnt / N`)을 표본 크기(`n`)에 곱해 기댓값을 추정
- `max(1, ...)` 로 추정값이 0이 되는 것을 방지

**예시:** N=100,000 / n=1,000 / 희소 클래스 3개
→ 기댓값 = round(3/100,000 × 1,000) = 0 → **max(1, 0) = 1**

---

## Step 4 — Max Weight 상한 결정

극희소 클래스의 가중치 폭발을 막기 위해 상한을 설정합니다.
자동(IQR) 또는 수동으로 선택할 수 있습니다.

### 자동 (IQR, Tukey Fence) — 기본값

```python
raw_weights = [target / cnt for cnt in sample_counts.values()]

q1  = np.percentile(raw_weights, 25)
q3  = np.percentile(raw_weights, 75)
iqr = q3 - q1

max_weight = max(q3 + 1.5 * iqr, 1.0)
```

원시 가중치 분포에서 박스플롯 이상치 기준(Tukey Fence)을 상한으로 채택합니다.
데이터셋의 불균형 정도에 따라 상한이 자동으로 결정되므로 별도 튜닝이 불필요합니다.

```
raw_weights  ─────┬──────────────────────────────────────────── ●  ← 이상치
                  │   ┌───────────┐
          ────────┤   │     │     │   ├──────── ← whisker (Q3 + 1.5×IQR)
                  │   └───────────┘
                 Q1               Q3
```

#### 엣지 케이스

| 상황 | Q1 | Q3 | IQR | max_weight | 동작 |
|---|---|---|---|---|---|
| 모든 클래스 균등 | 1.0 | 1.0 | 0 | 1.0 | 오버샘플링 없음 (올바름) |
| 클래스 2개 | a | b | b-a | b + 1.5(b-a) | 두 클래스 모두 클리핑 안 됨 |
| 1개 클래스만 폭발 | — | — | — | 나머지 분포 기준으로 해당 클래스만 클리핑 |

### 수동

UI의 **Max Weight** 입력란에 직접 값을 지정합니다. (기본값: 10.0)

---

## Step 5 — 역빈도 가중치 계산

```python
target  = max(sample_counts.values())   # 가장 많이 뽑힌 클래스 수
weights = {
    cls: min(target / cnt, max_weight)
    for cls, cnt in sample_counts.items()
}
```

- `target / cnt` : 해당 클래스를 target만큼 뽑으려면 필요한 배율
- `min(..., max_weight)` : 상한 적용

가중치가 큰 클래스일수록 해당 클래스를 포함한 이미지가 더 자주 선택됩니다.

---

## Step 6 — 이미지 단위 가중치 결정

학습 단위가 이미지이므로 객체 가중치를 이미지 단위로 집계해야 합니다.

```python
def _img_weight(img: Path) -> float:
    cls_list = img_classes[img]
    return max((class_weights.get(c, 1.0) for c in cls_list), default=1.0)
```

### 왜 `max` 인가?

이미지에 클래스 A(w=1.0)와 클래스 B(w=30.0)가 공존할 때:

| 집계 | 이미지 가중치 | 문제 |
|---|---|---|
| `max(1.0, 30.0)` | **30.0** | — |
| `mean(1.0, 30.0)` | 15.5 | 클래스 B가 충분히 뽑히지 않음 |
| `sum(1.0, 30.0)` | 31.0 | 클래스 수가 많을수록 무조건 가중치 증가 |

`max`는 **이미지 내 가장 희소한 클래스의 요구를 충족하는 최소 가중치**입니다.

---

## Step 7 — 이미지 복원 추출

```python
weights_list = [_img_weight(img) for img in img_paths]
selected     = rng.choices(img_paths, weights=weights_list, k=len(img_paths))
```

`random.choices`는 내부적으로 가중치를 정규화하여 선택 확률로 변환합니다.

```
P(이미지 i 선택) = weight[i] / sum(weights_list)
```

N_target = 원본 이미지 수로 고정하여 데이터셋 크기를 유지합니다.

### 예시 (175장 class0 전용 + 5장 class0+1 혼재)

```
class_weights = {class0: 1.0, class1: 29.83}

총 가중치 = 175 × 1.0 + 5 × 29.83 = 324.15

P(class0 전용 이미지 1장) = 1.0   / 324.15 ≈ 0.0031
P(class0+1  혼재 이미지 1장) = 29.83 / 324.15 ≈ 0.092

180회 추출 시 기댓값:
  class0 전용 이미지 : 175 × 0.0031 × 180 ≈  97장
  class0+1 혼재 이미지:   5 × 0.092  × 180 ≈  83장
```

- 샘플링 전 후 클래스 별 샘플 수 비교
![](../tests/dummy_180_dist.png)

- COCO 데이터셋에서 수행한 예시
![](../tests/sampled_result_coco.png)

---

## Step 8 — 중복 이미지 저장

복원 추출이므로 같은 이미지가 여러 번 선택될 수 있습니다.
두 번째 이후 선택분은 파일명에 인덱스를 붙여 별도 복사합니다.

```python
seen: dict[Path, int] = {}
for img in selected:
    count = seen.get(img, 0)
    out_name = img.name if count == 0 else f"{img.stem}_rs{count}{img.suffix}"
    seen[img] = count + 1
```

```
img_175.jpg        ← 원본 (1번째 선택)
img_175_rs1.jpg    ← 복사본 (2번째 선택)
img_175_rs2.jpg    ← 복사본 (3번째 선택)
...
```

레이블 파일도 동일한 stem 이름으로 함께 복사됩니다.

---

## 한계

이미지 단위 리샘플링의 구조적 특성상, 클래스가 항상 다른 클래스와 공존하는 경우 완전한 균등 분포는 달성할 수 없습니다.

| 상황 | 결과 |
|---|---|
| class1이 class0과 항상 공존 | class1을 늘리면 class0도 함께 증가 → 완전 균등 불가 |
| class1 단독 이미지 존재 | class1만 독립적으로 오버샘플 가능 |

---

## 관련 코드

| 함수 | 역할 |
|---|---|
| `_compute_weights` | Step 2–5: 표본 추출 및 클래스 가중치 계산 |
| `_iqr_max_weight` | Step 4: IQR 기반 자동 상한 계산 |
| `analyze_oversample` | Dry-run: 재구성 후 클래스별 객체 수 반환 (파일 미생성) |
| `plan_oversample` | Dry-run: 생성될 파일명 목록 반환 (파일 미생성) |
| `run_oversample` | 실제 데이터셋 생성 및 `data.yaml` 저장 |
