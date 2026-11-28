# 데이터셋: MVTec AD

이 프로젝트의 1차 데이터셋입니다. 산업 제품 15종의 고해상도 이미지로 구성된 비지도 이상탐지 벤치마크로, **학습에는 정상 이미지만** 있고 테스트에는 정상과 결함 이미지, 결함 위치를 표시한 픽셀 단위 정답 마스크가 함께 있습니다.

- 출처: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) — P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," CVPR 2019
- 라이선스: CC BY-NC-SA 4.0 (비상업적 이용). 이 문서의 예시 이미지도 같은 라이선스를 따릅니다.
- 원본 데이터는 저장소에 포함하지 않습니다. 공식 페이지에서 받아 `datasets/mvtec_ad/` 아래에 풀어주세요.

## 한눈에 보기

![15개 카테고리의 정상(왼쪽)과 결함(오른쪽, 빨간 선 = 정답 마스크 경계) 예시](images/dataset_overview.png)

*각 카테고리에서 정상 이미지(왼쪽)와 결함 이미지(오른쪽) 1장씩. 빨간 선은 정답 마스크의 경계입니다.*

## 카테고리별 샘플 수

| 카테고리 | 유형 | 해상도 | 색상 | 학습 정상 | 테스트 정상 | 테스트 결함 | 결함 유형 수 |
|---|---|---|---|---|---|---|---|
| bottle | 물체 | 900×900 | 컬러 | 209 | 20 | 63 | 3 |
| cable | 물체 | 1024×1024 | 컬러 | 224 | 58 | 92 | 8 |
| capsule | 물체 | 1000×1000 | 컬러 | 219 | 23 | 109 | 5 |
| carpet | 텍스처 | 1024×1024 | 컬러 | 280 | 28 | 89 | 5 |
| grid | 텍스처 | 1024×1024 | 흑백 | 264 | 21 | 57 | 5 |
| hazelnut | 물체 | 1024×1024 | 컬러 | 391 | 40 | 70 | 4 |
| leather | 텍스처 | 1024×1024 | 컬러 | 245 | 32 | 92 | 5 |
| metal_nut | 물체 | 700×700 | 컬러 | 220 | 22 | 93 | 4 |
| pill | 물체 | 800×800 | 컬러 | 267 | 26 | 141 | 7 |
| screw | 물체 | 1024×1024 | 흑백 | 320 | 41 | 119 | 5 |
| tile | 텍스처 | 840×840 | 컬러 | 230 | 33 | 84 | 5 |
| toothbrush | 물체 | 1024×1024 | 컬러 | 60 | 12 | 30 | 1 |
| transistor | 물체 | 1024×1024 | 컬러 | 213 | 60 | 40 | 4 |
| wood | 텍스처 | 1024×1024 | 컬러 | 247 | 19 | 60 | 5 |
| zipper | 물체 | 1024×1024 | 흑백 | 240 | 32 | 119 | 7 |
| **합계** | | | | **3,629** | **467** | **1,258** | 73 |

- 전체 5,354장: 학습 정상 3,629장, 테스트 1,725장(정상 467장, 결함 1,258장).
- 물체 10종, 텍스처 5종(carpet, grid, leather, tile, wood).
- grid, screw, zipper는 흑백 이미지입니다. 모델 입력 단계에서 3채널로 변환됩니다.
- 학습 이미지 수는 toothbrush가 60장으로 가장 적고 hazelnut이 391장으로 가장 많습니다.

## 카테고리별 결함 유형 (테스트 이미지 수)

| 카테고리 | 결함 유형 |
|---|---|
| bottle | broken_large 20, broken_small 22, contamination 21 |
| cable | bent_wire 13, cable_swap 12, combined 11, cut_inner_insulation 14, cut_outer_insulation 10, missing_cable 12, missing_wire 10, poke_insulation 10 |
| capsule | crack 23, faulty_imprint 22, poke 21, scratch 23, squeeze 20 |
| carpet | color 19, cut 17, hole 17, metal_contamination 17, thread 19 |
| grid | bent 12, broken 12, glue 11, metal_contamination 11, thread 11 |
| hazelnut | crack 18, cut 17, hole 18, print 17 |
| leather | color 19, cut 19, fold 17, glue 19, poke 18 |
| metal_nut | bent 25, color 22, flip 23, scratch 23 |
| pill | color 25, combined 17, contamination 21, crack 26, faulty_imprint 19, pill_type 9, scratch 24 |
| screw | manipulated_front 24, scratch_head 24, scratch_neck 25, thread_side 23, thread_top 23 |
| tile | crack 17, glue_strip 18, gray_stroke 16, oil 18, rough 15 |
| toothbrush | defective 30 |
| transistor | bent_lead 10, cut_lead 10, damaged_case 10, misplaced 10 |
| wood | color 8, combined 11, hole 10, liquid 10, scratch 21 |
| zipper | broken_teeth 19, combined 16, fabric_border 17, fabric_interior 16, rough 17, split_teeth 18, squeezed_teeth 16 |

`combined`는 한 이미지에 여러 결함이 함께 있는 경우입니다.

## 실험 2에서 어려웠던 카테고리

실험 2(PatchCore, 15개 카테고리)에서 Image AUROC가 가장 낮았던 세 카테고리입니다. 2단계 실험(정상 샘플 수, 검증셋 분리)의 대상입니다.

**screw (Image AUROC 0.9627)** — 나사가 놓인 방향이 이미지마다 달라서, 정상 이미지끼리도 패치 모양이 크게 다릅니다. 결함은 나사 끝, 머리, 목, 나사산의 작은 손상입니다.

![screw 결함 유형](images/dataset_screw_defects.png)

**pill (Image AUROC 0.9474)** — 원래 빨간 반점이 있는 알약이라, 반점과 비슷한 색 결함이나 오염을 구분하기 어렵습니다. 결함 유형이 7가지로 가장 다양합니다.

![pill 결함 유형](images/dataset_pill_defects.png)

**toothbrush (Image AUROC 0.9194)** — 학습 정상 이미지가 60장으로 가장 적고, 결함 유형이 `defective` 하나로만 표시되어 있습니다.

![toothbrush 결함 유형](images/dataset_toothbrush_defects.png)

## 평가 분할

| 실험 | 검증셋 | 테스트셋 |
|---|---|---|
| 실험 1, 2 | 테스트셋 전체의 복사본 (anomalib 기본값) | 테스트셋 전체 |
| 2단계 (실험 3) | 테스트셋의 절반 (결함 비율 유지, 시드 42 고정) | 나머지 절반 |

2단계 실험에서는 임계값을 검증셋에서만 정하므로 F1, 미검출·과검출 수 같은 임계값 기반 지표도 공정하게 평가됩니다. 대신 테스트셋이 절반으로 줄어, toothbrush는 정상 약 6장·결함 약 15장으로 평가됩니다. 이 카테고리의 과검출률은 정상 1장이 약 17%p를 움직이므로 경향만 참고합니다.
