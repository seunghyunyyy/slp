# SLP: 단순언어장애(SLI) 진단 딥러닝 프로젝트

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-Implementation-orange)
![CuPy](https://img.shields.io/badge/CuPy-GPU%20Accelerated-green)
![Status](https://img.shields.io/badge/Status-Research-lightgrey)

이 저장소는 **ENNI**와 **Gillam** 코퍼스의 아동 발화 데이터를 분석하여 **단순언어장애(SLI, Specific Language Impairment)** 아동과 일반 아동(TD)을 구별하는 딥러닝 프레임워크입니다.

이 프로젝트의 핵심은 PyTorch나 TensorFlow 같은 고수준 딥러닝 라이브러리를 사용하지 않고, 오직 **`NumPy`와 `CuPy`만을 사용하여 인공신경망(MLP, LSTM)의 순전파, 역전파, 최적화 과정을 직접 구현(From Scratch)**했다는 점입니다.

## 📌 주요 기능 (Key Features)

* **밑바닥부터 구현 (From Scratch)**: 고수준 프레임워크 없이 Python과 NumPy만으로 딥러닝 모델(MLP, LSTM)과 학습 파이프라인 전체를 구현했습니다.
* **GPU 가속 지원**: NVIDIA GPU가 있는 환경에서는 `CuPy`를 통해 연산 속도를 가속화할 수 있도록 설계되었습니다.
* **데이터 불균형 해결**: SLI와 TD 그룹 간의 데이터 불균형을 해소하기 위해 층화 추출(Stratified Split) 및 **오버샘플링(Oversampling)** 기법을 적용했습니다.
* **언어학적 특징 활용**: 단순 텍스트 벡터화뿐만 아니라 **MLU(평균 발화 길이)**, **TTR(어휘 다양도)** 같은 언어학적 특징을 앙상블 모델에 통합했습니다.
* **교차 코퍼스 검증**: ENNI 데이터로 학습한 모델을 완전히 다른 데이터셋인 Gillam 데이터에 테스트하여 모델의 일반화 성능을 검증하는 스크립트를 포함합니다.

## 📂 폴더 구조 (Project Structure)

```bash
slp/
├── models/                  # 학습된 모델의 가중치(.npz)와 단어장(.pkl) 저장소
├── results/                 # 시각화 결과 및 성능 그래프 저장소
├── split/                   # 전처리된 CSV 데이터셋 (Train/Dev/Test)
├── split_enni.py            # ENNI 코퍼스 전처리 및 데이터 분할 스크립트
├── split_gillam.py          # Gillam 코퍼스 전처리 및 데이터 분할 스크립트
├── read_cha.py              # .cha 파일 파싱 테스트 및 예시 코드
├── utils.py                 # 핵심 유틸리티 (CHA 파싱, 텍스트 정제, 특징 추출)
├── mlp.py                   # MLP 모델 구현 및 학습 (BoW 기반)
├── lstm.py                  # LSTM 모델 구현 및 학습 (시퀀스 기반)
├── ensemble.py              # 앙상블 모델 (5개 MLP + 언어학적 특징 결합)
├── comprehensive.py         # 전체 모델 성능 비교 및 평가 (ROC/PR 곡선)
├── Gillam test.py           # 교차 검증 (Train: ENNI -> Test: Gillam)
└── visualize.py             # 데이터 불균형, 단어 중요도 등 시각화 스크립트
````

## 🚀 시작하기 (Getting Started)

### 1\. 필수 라이브러리 설치

이 프로젝트는 Python 3.8+ 환경에서 테스트되었습니다. 기본적으로 `numpy`를 통해 동작하며, GPU 가속을 위해서는 `cupy` 설치를 강력히 권장합니다.

```bash
# 기본 의존성 설치
pip install numpy pandas matplotlib scikit-learn

# [권장] NVIDIA GPU 사용 시 (CUDA 버전에 맞춰 설치, 예: cupy-cuda11x)
pip install cupy-cuda11x
```

### 2\. 데이터 준비 (Data Preparation)

프로젝트 루트에 `ENNI/`와 `Gillam/` 폴더를 생성하고 원본 `.cha` 파일들을 위치시킵니다. 그 후 아래 전처리 스크립트를 실행합니다.

```bash
# 1. ENNI 데이터셋 전처리 -> split/ENNI_*.csv 생성
python split_enni.py

# 2. Gillam 데이터셋 전처리 -> split/gillam_*.csv 생성
python split_gillam.py
```

### 3\. 모델 학습 (Training)

각 모델은 독립적인 스크립트로 학습됩니다. 코드는 실행 시 **GPU(`CuPy`)를 자동으로 감지**하며, 없을 경우 CPU(`NumPy`) 모드로 전환됩니다.

  * **MLP 모델 학습** (BoW 방식)
    ```bash
    python mlp.py
    ```
  * **LSTM 모델 학습** (시퀀스 방식)
    ```bash
    python lstm.py
    ```
  * **Ensemble 모델 학습** (5개의 MLP + 언어학적 특징)
    ```bash
    python ensemble.py
    ```

### 4\. 평가 및 시각화 (Evaluation)

학습된 모델들의 성능을 평가하고 결과를 시각화합니다.

  * **종합 성능 평가**: 모든 모델의 ROC Curve, PR Curve 및 정확도를 계산합니다.
    ```bash
    python comprehensive.py
    ```
  * **데이터 및 결과 시각화**: 데이터 불균형 파이 차트, MLP 모델의 중요 단어 가중치 등을 시각화합니다.
    ```bash
    python visualize.py
    ```
  * **교차 코퍼스 검증 (Generalization Test)**: ENNI로 학습된 모델을 **Gillam 데이터셋**에 적용하여 일반화 성능을 테스트합니다.
    ```bash
    python "Gillam test.py"
    ```

## 🧠 모델 아키텍처 (Model Architectures)

이 프로젝트는 고수준 API 없이 **NumPy/CuPy로 직접 구현된** 3가지 아키텍처를 제공합니다.

| 모델 | 입력 데이터 (Input) | 특징 및 구조 |
| :--- | :--- | :--- |
| **MLP** | **Bag-of-Words**<br>(Log-scaled) | • **구조**: Input → Hidden(128, ReLU) → Output(Sigmoid)<br>• **특징**: 직접 구현한 역전파(Backprop) 엔진과 Adam Optimizer 사용.<br>• **데이터 증강**: 학습 시 SLI 데이터 오버샘플링 적용. |
| **LSTM** | **Word Sequence**<br>(Length: 30) | • **구조**: Embedding → LSTM Cell → Output<br>• **특징**: 시퀀스 데이터를 처리하며 Xavier 초기화 기법 적용.<br>• **임베딩**: 학습 가능한 임베딩 레이어 자체 구현. |
| **Ensemble** | **BoW + Linguistic Features** | • **구조**: 5개의 독립적인 MLP 모델의 예측값 평균 (Bagging)<br>• **특징**: 단순 텍스트뿐만 아니라 \*\*MLU(평균 발화 길이)\*\*와 **TTR(어휘 다양도)** 수치를 추가 입력으로 사용하여 성능 극대화. |

## 📊 결과물 (Results)

스크립트 실행 시 `results/` 폴더에 다음과 같은 분석 결과가 저장됩니다.

1.  **`data_imbalance.png`**: SLI(단순언어장애)와 TD(일반) 그룹 간의 데이터 비율을 보여주는 파이 차트.
2.  **`word_importance.png`**: MLP 모델이 SLI를 판별할 때 가장 가중치를 높게 둔 상위 단어 시각화.
3.  **`final_performance.png`**: 각 모델(MLP, LSTM, Ensemble)의 최종 정확도 비교 그래프.
4.  **`all_models_evaluation.png`**: 모델별 ROC Curve(수신자 조작 특성) 및 PR Curve(정밀도-재현율) 그래프.

## 🛠 기술 스택 (Tech Stack)

  * **Core Language**: Python 3.8+
  * **Deep Learning (From Scratch)**: `NumPy`, `CuPy` (GPU Acceleration)
  * **Data Processing**: `Pandas` (CSV handling), `Re` (Regex for CHA parsing)
  * **Visualization**: `Matplotlib`
