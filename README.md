# Project 2-1: Naïve Bayes Outlier Detection System

EL2001 Mathematical Foundation of Computer Science

에너지 데이터(일별 기온·습도·전력 사용량)를 이용해 그날이 **정상(0)인지 이상(1)인지** 판정하는 Naïve Bayes 분류기를 라이브러리 없이 직접 구현했습니다.

## 역할 분담

| 팀원 | 담당 |
|---|---|
| Hyeonghun Ju | Probabilities(확률 모델), Parameter Tuning(학습 데이터 클래스 비율), Implementation(`bayes.py`) |
| Jiyou Kim | Feature Engineering, Extra Task(feature 자동 선택), Git 관리 |

## 파일 구성

| 파일 | 설명 |
|---|---|
| `bayes.py` | Naïve Bayes 구현 (`training`, `predict`) 및 클래스 비율 조정(`dataset_proportion`) — **시연용 원본** |
| `bayes_v2.py` | `bayes.py` + 고정 seed(`SEED = 42`) + 사용할 feature를 고르는 `--features` 옵션 |
| `plot_proportion.py` | 클래스 비율에 따른 성능 그래프 → `proportion_performance.png` |
| `feature_engineering.py` | 직접 설계한 feature 조합 6개 비교 → `feature_sets.png` |
| `feature_selection.py` | feature 조합 자동 선택(전수 탐색, 순방향 선택) → `feature_selection.png` |
| `training.csv`, `testing.csv` | 2021년 일별 데이터 각 365일 |

## 실행 방법

```bash
# 기본 실행 (전체 feature 7개)
python bayes.py -t training.csv -u testing.csv

# 원하는 feature만 사용
python bayes_v2.py -t training.csv -u testing.csv -f maxT,avgH,power

# Feature engineering / 자동 선택
python feature_engineering.py
python feature_selection.py
```

사용 가능한 feature 이름: `avgT, maxT, minT` (평균·최고·최저 기온), `avgH, maxH, minH` (평균·최고·최저 습도), `power` (전력 사용량)

## 데이터

| | 정상(0) | 이상(1) |
|---|---|---|
| training.csv | 325 | 40 |
| testing.csv | 318 | 47 |

이상 데이터가 약 11%로 적어서, 모든 날을 정상으로 찍어도 정확도가 약 87%입니다. 그래서 정확도와 함께 **정밀도(precision), 재현율(recall), F1**을 봅니다. 학습 데이터의 이상인 날은 모두 6~9월입니다.

## 1. 확률 모델 (Probabilities)

가우시안 Naïve Bayes를 사용합니다. feature들이 클래스가 주어졌을 때 서로 독립이라고 가정합니다.

$$P(C \mid x_1, \dots, x_n) \propto P(C) \prod_{i=1}^{n} P(x_i \mid C)$$

- **사전확률** $P(C)$: 학습 데이터에서 각 클래스가 차지하는 비율 (정상 325/365, 이상 40/365)
- **가능도** $P(x_i \mid C)$: 클래스별·feature별 평균 $\mu$와 표준편차 $\sigma$를 구한 뒤 정규분포 확률밀도로 계산

$$P(x_i \mid C) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left(-\frac{(x_i-\mu)^2}{2\sigma^2}\right)$$

- **판정**: 두 클래스의 점수를 비교해 정상 점수가 크거나 같으면 0, 아니면 1

## 2. 구현 결과 (Implementation)

```
$ python bayes.py -t training.csv -u testing.csv
INFO:root:accuracy: 94.0%
INFO:root:precision: 70.0%
INFO:root:recall: 89.0%
```

## 3. 하이퍼파라미터 튜닝 (Parameter Tuning)

**하이퍼파라미터: 학습 데이터의 정상:이상 비율.** `dataset_proportion()`이 정상 데이터를 무작위로 줄여(undersampling) 비율을 맞춘 뒤 학습합니다. 평가는 항상 원본 `testing.csv`로 합니다.

![class ratio](proportion_performance.png)

| 비율 (정상:이상) | 정확도 | 정밀도 | 재현율 |
|---|---|---|---|
| 1:1 | 92% | 63% | 98% |
| 2:1 | 92% | 63% | 98% |
| 4:1 | 93% | 68% | 94% |
| 6:1 | 93% | 69% | 89% |
| 원본 (약 8:1) | 94% | 70% | 89% |

정상 데이터를 줄일수록 이상의 사전확률이 커져 **재현율은 오르고 정밀도는 떨어집니다.** 이상을 놓치지 않는 것이 중요하면 1:1, 잘못된 경보를 줄이는 것이 중요하면 원본 비율이 유리합니다.

> 위 값은 seed를 고정하기 전에 측정해 실행마다 조금씩 달라질 수 있습니다 (예: 1:1의 정밀도 57~63%). 경향은 매번 같습니다.

## 4. Feature Engineering

### 근거 자료 (`feature_engineering.py` 출력)

클래스별 평균 ± 표준편차 (training.csv)

| feature | 정상 | 이상 |
|---|---|---|
| avgT (평균기온) | 12.07 ± 9.76 | 27.89 ± 2.30 |
| maxT (최고기온) | 16.53 ± 9.78 | 32.28 ± 2.05 |
| minT (최저기온) | 8.02 ± 10.12 | 24.06 ± 2.60 |
| avgH (평균습도) | 64.97 ± 13.93 | 68.58 ± 6.31 |
| maxH (최고습도) | 82.61 ± 13.53 | 84.80 ± 7.00 |
| minH (최저습도) | 46.46 ± 16.19 | 51.23 ± 7.48 |
| power (전력) | 206.43 ± 50.08 | 291.87 ± 73.49 |
| tRange (일교차, 파생) | 8.51 ± 3.05 | 8.22 ± 1.59 |
| THI (불쾌지수, 파생) | 55.11 ± 13.75 | 77.94 ± 3.05 |

- **기온이 가장 강한 신호**: 이상인 날은 모두 여름이라 기온 차이가 큽니다 (냉방 부하).
- **습도는 약한 신호**: 두 클래스의 평균 차이가 작습니다.
- **기온 3개는 중복**: 평균·최고·최저 기온의 상관계수가 0.96~0.99입니다. 중복 feature는 같은 증거를 여러 번 곱하게 되어 Naïve Bayes의 독립 가정을 어깁니다.

### 파생 feature

- `tRange` (일교차) = maxT − minT
- `THI` (불쾌지수) = 0.81·T + 0.01·RH·(0.99·T − 14.3) + 46.3 (T = avgT, RH = avgH). 덥고 습할수록 커지며 냉방 사용과 관련됩니다.

### Feature 조합 비교

| 조합 | 사용 feature | 선택 이유 | CV F1 | Test 정확도 | 정밀도 | 재현율 | F1 |
|---|---|---|---|---|---|---|---|
| A. 전체 | 7개 전부 | 기준선 | 0.730 | 0.94 | 0.70 | 0.89 | 0.79 |
| B. 기온 | avgT, maxT, minT | 이상인 날은 모두 여름 | 0.708 | 0.92 | 0.61 | 0.98 | 0.75 |
| C. 기온+전력 | B + power | 실제 전력 사용량 추가 | 0.729 | 0.92 | 0.63 | 0.98 | 0.77 |
| D. 습도+전력 | avgH, maxH, minH, power | 습도만으로 구분되는지 확인 | 0.539 | 0.89 | 0.64 | 0.30 | 0.41 |
| E. 그룹당 하나 | maxT, avgH, power | 중복 feature 제거 (독립 가정) | 0.749 | 0.95 | 0.92 | 0.70 | 0.80 |
| F. 파생 | THI, tRange, power | 에너지 도메인 지표 | 0.766 | 0.95 | 0.85 | 0.72 | 0.78 |

![feature sets](feature_sets.png)

- 습도 위주(D)는 재현율이 0.30으로 크게 떨어집니다 → 기온이 핵심입니다.
- 중복을 줄이거나(E) 파생 feature를 쓰면(F) CV F1과 정밀도가 오르고 재현율은 내려갑니다.

## 5. Extra Task: Feature 자동 선택

후보 9개(원래 7개 + 파생 2개)에서 **학습 데이터만으로** 가장 좋은 조합을 자동으로 찾습니다.

### 평가 방법: 층화 5-fold 교차검증 × 3회

1. 정상 행과 이상 행을 **클래스별로 따로** 섞은 뒤 5조각에 돌아가며 나눕니다 → 조각마다 정상 65개, 이상 8개 (원본과 같은 약 8:1).
2. 4조각으로 학습하고 1조각으로 평가하기를 5번 반복합니다.
3. seed 42, 43, 44로 섞는 방법을 바꿔 3번 반복 → F1 15개의 평균이 **CV F1**입니다.

- **5조각인 이유**: 학습에 80%를 쓰면서도 평가 조각마다 이상 데이터가 8개 남습니다. 10조각이면 이상이 4개뿐이라 하나만 틀려도 재현율이 25%씩 흔들립니다.
- **seed 고정**: 결과 재현을 위해 `SEED = 42`로 고정했습니다.
- **테스트 데이터는 선택에 사용하지 않음**: `testing.csv`는 조합을 고른 뒤 마지막에 한 번만 사용합니다.

### 방법 1: 전수 탐색 (Exhaustive search)

2⁹ − 1 = 511개 조합을 모두 평가합니다. 점수가 같으면 feature가 적은 쪽을 고릅니다.

| 순위 | CV F1 | 조합 |
|---|---|---|
| 1 | 0.824 | maxT, minH, power, tRange, THI |
| 2 | 0.817 | tRange, THI |
| 3 | 0.814 | avgT, maxT, minH, power, tRange |

### 방법 2: 순방향 선택 (Forward selection)

빈 상태에서 시작해, 매 단계 남은 feature를 하나씩 붙여 보고 CV F1을 가장 많이 올리는 것을 추가합니다. 더 올라가지 않으면 멈춥니다.

| 단계 | 추가 | CV F1 |
|---|---|---|
| 1 | avgT | 0.742 |
| 2 | tRange | 0.802 |
| 3 | (가장 좋은 후보 avgH도 0.796으로 하락 → 종료) | |

일교차는 혼자서는 CV F1이 0이지만 평균기온과 함께 쓰면 가장 좋습니다. 이상인 날의 일교차가 좁게 몰려 있어(8.2 ± 1.6) 더운 날 중에서도 여름이 아닌 날을 한 번 더 걸러 줍니다.

순방향 선택은 전수 탐색보다 점수가 같거나 낮을 수밖에 없지만, 평가 횟수가 최대 45번으로 훨씬 적어 feature가 많을 때 쓸 수 있습니다.

![feature selection](feature_selection.png)

feature를 5개까지 늘리면 점수가 오르다가 그 이상에서는 떨어집니다. feature를 많이 넣는다고 좋아지지 않습니다.

### 최종 결과 (testing.csv, 한 번만 평가)

| 방법 | CV F1 | 정확도 | 정밀도 | 재현율 | F1 |
|---|---|---|---|---|---|
| 전체 feature (기준선) | 0.730 | 0.94 | 0.70 | 0.89 | 0.79 |
| 전수 탐색 최고 조합 | 0.824 | 0.95 | 0.79 | 0.79 | 0.79 |
| 순방향 선택 | 0.802 | 0.95 | 0.86 | 0.68 | 0.76 |

- CV F1은 0.73 → 0.82로 올랐지만 Test F1은 비슷합니다. 데이터가 작고(이상 40개) 511개 조합 중 최고를 고르다 보니 CV 분할에 약간 과적합된 것으로 봅니다.
- 실제 차이는 **정밀도와 재현율의 균형**입니다. feature를 줄이면 잘못된 경보가 줄고(정밀도 ↑), 놓치는 이상이 늘어납니다(재현율 ↓).

## 향후 개선 방향

- 교차검증 안에서 학습 조각에만 클래스 비율 조정을 적용해, **feature 조합과 학습 비율을 함께** 자동 선택
- 확률 곱 대신 로그 확률 합을 사용해 feature가 많을 때의 언더플로 방지
