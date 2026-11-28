# Smart Factory Vision

제조 현장 영상 데이터를 활용한 **AI 비전 기반 스마트 팩토리 플랫폼** 사이드 프로젝트입니다.
하나의 실시간 추론 파이프라인 위에 여러 검출 모듈을 올리는 구조로, 제품 불량 검출과 작업 안전 이상 검출을 함께 다룹니다.

## 목표

- 정상 데이터만으로 학습하는 **비지도 이상탐지**로 제품 불량을 검출하고 위치를 분할(Segmentation)한다.
- **VLM(Vision-Language Model)**으로 검출된 결함을 자연어로 설명한다.
- 프레임 수집 → 추론 → 이벤트 판단 → 알림/로그로 이어지는 **실시간 추론 파이프라인**을 구축한다.
- 설비 제어(EtherCAT I/O) 연동을 고려해, 불량 판정 시 리젝트 신호를 내보내는 인터페이스를 설계한다.

## 아키텍처

```
영상/이미지 입력 (RTSP, 웹캠, 파일)
        ↓
  공통 실시간 추론 파이프라인 (프레임 수집 → 추론 → 이벤트 판단 → 알림/로그)
        ↓                              ↓
 [모듈 A] 제품 불량 검출            [모듈 B] 작업 안전 이상 검출
  PatchCore + VLM 결함 설명          객체 검출 + 규칙(위험구역, 보호구)
        ↓
 [설비 연동] 불량 판정 → 리젝트 트리거 (EtherCAT I/O)
```

## 로드맵

- [ ] **1단계: 데이터 & 베이스라인** (진행 중: MVTec AD 15개 카테고리 베이스라인 완료) — MVTec AD 준비, PatchCore 학습 및 카테고리별 AUROC 측정
- [ ] **2단계: 모델 고도화** — 백본/메모리뱅크 비교, 추론 속도 최적화(ONNX/TensorRT)
- [ ] **3단계: VLM 결함 설명** — CLIP 기반 zero-shot 이상탐지 비교, VLM으로 결함 설명 생성
- [ ] **4단계: 실시간 파이프라인** — 스트림 입력, 이벤트 판단, 대시보드/알림
- [ ] **5단계: 모듈 B (선택)** — 보호구 착용·위험구역 진입 검출
- [ ] **6단계: 설비 연동 설계** — 리젝트 신호 인터페이스와 시퀀스 정리

## 프로젝트 구조

```
smart-factory-vision/
├─ src/sfv/        # 패키지 코드 (데이터 로더, 모델, 파이프라인)
├─ configs/        # 실험 설정
├─ scripts/        # 학습/평가/추론 실행 스크립트
├─ notebooks/      # 탐색 및 실험 노트북
├─ docs/           # 설계 문서, 실험 기록
├─ datasets/       # 데이터셋 (git 제외)
└─ results/        # 가중치, 평가 결과 (git 제외)
```

## 데이터셋

| 데이터셋 | 용도 | 라이선스 |
|---|---|---|
| [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) | 제품 불량 이상탐지 (15개 카테고리) | CC BY-NC-SA 4.0 (비상업적 이용) |

데이터셋은 라이선스에 따라 이 저장소에 포함하지 않습니다. 공식 페이지에서 받은 뒤 `datasets/mvtec_ad/` 아래에 압축을 풀어주세요.

```
datasets/mvtec_ad/
├─ bottle/
│  ├─ train/good/
│  ├─ test/{good, broken_large, ...}/
│  └─ ground_truth/
└─ ...
```

## 실험 결과

### 실험 2 — anomalib PatchCore, MVTec AD 전체 15개 카테고리

실험 1과 같은 설정(WideResNet50 layer2+3, 코어셋 10%)으로 15개 카테고리를 모두 학습·평가했습니다. Image AUROC 순으로 정렬했습니다.

| 카테고리 | 유형 | Image AUROC | Pixel AUROC | Pixel AUPRO | 학습 시간 |
|---|---|---|---|---|---|
| bottle | 물체 | 1.0000 | 0.9856 | 0.9454 | 126초 |
| hazelnut | 물체 | 1.0000 | 0.9884 | 0.9531 | 340초 |
| leather | 텍스처 | 1.0000 | 0.9922 | 0.9753 | 158초 |
| tile | 텍스처 | 1.0000 | 0.9557 | 0.8636 | 145초 |
| metal_nut | 물체 | 0.9980 | 0.9870 | 0.9421 | 115초 |
| transistor | 물체 | 0.9950 | 0.9733 | 0.9466 | 124초 |
| capsule | 물체 | 0.9896 | 0.9901 | 0.9349 | 136초 |
| grid | 텍스처 | 0.9883 | 0.9826 | 0.9133 | 157초 |
| wood | 텍스처 | 0.9877 | 0.9318 | 0.8860 | 162초 |
| carpet | 텍스처 | 0.9872 | 0.9907 | 0.9470 | 207초 |
| cable | 물체 | 0.9828 | 0.9848 | 0.9288 | 148초 |
| zipper | 물체 | 0.9782 | 0.9814 | 0.9346 | 151초 |
| screw | 물체 | 0.9627 | 0.9891 | 0.9376 | 230초 |
| pill | 물체 | 0.9474 | 0.9812 | 0.9504 | 176초 |
| toothbrush | 물체 | 0.9194 | 0.9888 | 0.8836 | 26초 |
| **평균** | | **0.9824** | **0.9802** | **0.9295** | 총 40분 |

- **어려운 카테고리**: toothbrush(학습 이미지 60장으로 가장 적음), pill(미세한 색·인쇄 결함), screw(나사 방향이 제각각)에서 Image AUROC가 0.92~0.96으로 낮습니다.
- **텍스처는 판정은 쉽고 위치는 어렵습니다**: 텍스처 5종의 Image AUROC 평균은 0.993이지만 Pixel AUPRO 평균은 0.917로, 물체 10종(0.936)보다 낮습니다. tile(0.864)과 wood(0.886)처럼 결함이 넓고 경계가 불규칙하면 이상 맵이 결함 경계를 정확히 따라가지 못합니다.
- 평가 지표는 임계값과 무관한 AUROC·AUPRO를 기준으로 봅니다. anomalib 기본 설정은 검증셋을 테스트셋과 같게 두기 때문에, 임계값이 들어가는 Image F1은 낙관적인 값이라 표에서 뺐습니다.

### 실험 1 — anomalib PatchCore (bottle)

anomalib 2.7로 PatchCore를 정식 설정(WideResNet50 layer2+3, 코어셋 10%)으로 학습하고, 이미지 단위 판정과 픽셀 단위 위치 정확도를 함께 평가했습니다. → [`scripts/train_patchcore.py`](scripts/train_patchcore.py)

| 카테고리 | Image AUROC | Image F1 | Pixel AUROC | Pixel AUPRO | 학습 시간 |
|---|---|---|---|---|---|
| bottle | 1.0000 | 0.9920 | 0.9856 | 0.9446 | 117초 |

![bottle 작은 깨짐(broken_small) 검출 결과](docs/images/exp1_bottle_broken_small.png)
![bottle 정상 이미지 결과](docs/images/exp1_bottle_good.png)

작은 깨짐(위)도 정답 마스크 위치에 이상 맵이 집중되고, 정상 이미지(아래)는 예측 마스크가 비어 있습니다. Pixel AUROC 0.9856은 PatchCore 논문의 bottle 수치와 같은 수준입니다.

### 실험 0 — PatchCore 패치 특징 직접 구현 (bottle)

anomalib 없이 PyTorch로 PatchCore의 핵심(중간 층 패치 특징 + 최근접 거리)을 구현해 원리를 검증했습니다. → [`notebooks/01_feature_extraction.ipynb`](notebooks/01_feature_extraction.ipynb)

| 카테고리 | 정상 학습 이미지 | 메모리 뱅크 | Image AUROC |
|---|---|---|---|
| bottle | 20장 (코어셋 없음) | 14,896 패치 × 1,536차원 | 1.0000 |

![bottle 정상/불량 이미지와 이상 맵](docs/images/exp0_bottle_anomaly_map.png)

불량(broken_large) 이미지의 고온 영역이 실제 깨진 위치와 일치합니다. bottle은 MVTec AD에서 가장 쉬운 카테고리라 어려운 카테고리(screw, capsule, transistor)에서 추가 검증이 필요합니다. 자세한 해석은 [개발 기록](docs/devlog.md)에 있습니다.

## 실험 기록

단계별 진행 내용과 의사결정은 [`docs/devlog.md`](docs/devlog.md)에 기록합니다.
