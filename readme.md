# 스마트팩토리 설비 고장 예측을 위한 설명가능 AI 모델 개발

이 저장소는 성균관대학교 융합연구학점제 프로젝트
[스마트팩토리 설비 고장 예측을 위한 설명가능 AI 모델 개발](https://urp3team.vercel.app/projects/63)의 실험 코드를 정리한 공간입니다.

## 프로젝트 개요

스마트팩토리 환경에서는 설비 고장이나 성능 저하를 사전에 예측해 생산 중단과 유지보수 비용을 줄이는 것이 중요합니다. 하지만 AI 모델이 단순히 고장 가능성이 높다고 예측하는 것만으로는 현장 적용에 한계가 있으므로, 어떤 센서값과 요인을 근거로 판단했는지 함께 설명할 수 있어야 합니다.

본 프로젝트는 공개 제조 데이터셋을 활용해 설비 고장 여부 또는 설비 상태를 예측하는 AI 모델을 개발하고, Feature Importance와 SHAP 기반 분석을 통해 모델의 판단 근거를 해석하는 것을 목표로 합니다.

## 연구 목표

- 공개 제조 데이터셋 기반 설비 고장 예측 모델 개발
- F1-score, ROC-AUC, PR-AUC 등 지표를 활용한 모델 성능 비교
- Feature Importance 및 SHAP 분석을 통한 설명가능 AI(XAI) 결과 도출
- 스마트팩토리 예측정비와 산업 의사결정 지원 시스템으로 확장 가능한 기초 실험 결과 확보

## 활용 데이터

현재 저장소에서는 `AI4I 2020 Predictive Maintenance Dataset`을 사용합니다.

- 데이터 크기: 10,000 rows
- 타깃: `Machine failure`
- 주요 입력 변수:
  - `Type`
  - `Air temperature [K]`
  - `Process temperature [K]`
  - `Rotational speed [rpm]`
  - `Torque [Nm]`
  - `Tool wear [min]`

타깃 누수를 피하기 위해 고장 원인 라벨인 `TWF`, `HDF`, `PWF`, `OSF`, `RNF`는 feature에서 제외했습니다.

## 실험 방법

1. AI4I 2020 데이터셋 로드
2. `Machine failure` 기준 stratified 8:2 train/test split
3. LightGBM과 Neural Network 모델 학습
4. Train 내부 validation split을 사용한 하이퍼파라미터 튜닝
5. Validation set 기반 threshold tuning
6. Test set에서 F1-score와 AUROC 평가
7. Feature Importance 및 SHAP 시각화 생성

## 현재 성능

튜닝된 최종 모델의 test set 평가 결과입니다.

| Model | Threshold | F1 | AUROC |
| --- | ---: | ---: | ---: |
| LightGBM | 0.7400 | 0.7704 | 0.9722 |
| NeuralNetwork | 0.4899 | 0.6422 | 0.9728 |

## 최적 파라미터

### LightGBM

```text
class_weight=balanced
colsample_bytree=0.8
learning_rate=0.05
min_child_samples=10
n_estimators=300
num_leaves=15
subsample=0.8
threshold=0.7400
```

### Neural Network

```text
hidden_layer_sizes=(128, 64)
alpha=0.01
batch_size=64
learning_rate_init=0.0005
threshold=0.4899
```

## 설명가능 AI 분석 결과

`exp.py`는 튜닝된 모델을 학습한 뒤 Feature Importance 및 SHAP 결과를 `outputs/` 폴더에 저장합니다.

생성 파일:

```text
outputs/exp_metrics.csv
outputs/lightgbm_feature_importance.csv
outputs/lightgbm_feature_importance_gain.png
outputs/lightgbm_shap_importance.csv
outputs/lightgbm_shap_bar.png
outputs/lightgbm_shap_summary.png
outputs/nn_permutation_importance.csv
outputs/nn_permutation_importance.png
```

LightGBM 기준 주요 변수는 `Tool wear`, `Rotational speed`, `Torque`가 크게 나타났습니다. 이는 설비 마모, 회전 속도, 부하가 고장 예측에 중요한 신호로 작용한다는 해석으로 이어질 수 있습니다.

## 실행 방법

필요 패키지 설치:

```bash
pip install pandas scikit-learn lightgbm shap matplotlib
```

모델 학습 및 성능 평가:

```bash
python main.py
```

Feature Importance 및 SHAP 시각화:

```bash
python exp.py
```

## 파일 구조

```text
.
├── main.py                  # 모델 학습, 튜닝, 성능 평가
├── exp.py                   # Feature Importance 및 SHAP 시각화
├── data/
│   └── ai4i2020.csv         # AI4I 2020 데이터셋 캐시
└── outputs/                 # 실험 결과 CSV/PNG
```

## 프로젝트 정보

- 제안자: 정종필 교수
- 소속: 스마트팩토리융합학과
- 이메일: jpjeong@skku.edu
- 키워드: 스마트팩토리, 예측정비, 제조 데이터, 설명가능 AI(XAI), 이상 예측, AaaS
- 원문: https://urp3team.vercel.app/projects/63
