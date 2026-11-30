"""EfficientAD-S를 논문(Batzner et al., WACV 2024) 설정에 맞춘 anomalib 래퍼.

anomalib 2.7.1 EfficientAd가 이미 논문과 같은 것
  - PDN-S 교사(사전 증류 가중치), 학생, 오토인코더 구조와 손실(hard feature p=0.999, ImageNet 페널티)
  - Adam lr 1e-4, weight decay 1e-5, 배치 1, 전체 스텝의 95%에서 lr ×0.1 (70,000 스텝이면 66,500)
  - 입력 256×256, 정규화 없음(ImageNet 정규화는 forward 안에서), 페널티 이미지: 512 리사이즈 → 0.3 확률 흑백 → 256 중앙 크롭
  - 오토인코더 입력 증강: 밝기·대비·채도 중 하나, 배율 U(0.8, 1.2)
  - 이상 지도: 지역(학생–교사)·전역(오토인코더–학생) 지도를 각각 0.9 / 0.995 분위수로 0 / 0.1에 대응시킨 뒤 평균,
    이미지 점수 = 지도 최댓값
이 파일에서 바꾸는 것
  1. 분위수 정규화용 검증 이미지: anomalib은 검증 데이터로더의 정상 이미지를 쓴다. 이 프로젝트의 검증셋은
     테스트 절반이므로 테스트 이미지가 정규화에 섞인다. 논문은 "학습셋에서 떼어 낸 보지 않은 정상 이미지"를
     쓰므로 학습 정상 이미지의 10%를 떼어 분위수 계산에만 쓴다(논문에 비율은 없음 → 10%로 정함).
  2. 점수 후처리: PatchCore와 같은 RawScorePostProcessor (0~1 정규화·자르기 없이 원래 점수로 판정).
학습 속도만 바꾸는 것 (결과는 같음)
  - 학습 이미지 캐시: anomalib은 스텝마다 원본 PNG(예: 900×900)를 읽고 256으로 줄인다(4060 노트북에서 약 70 ms).
    전처리가 무작위가 아닌 고정 리사이즈이므로 처음에 한 번 256으로 줄여 메모리에 두고 재사용한다.
  - Imagenette 로더: 메인 프로세스에서 스텝마다 JPEG를 읽는다(약 20 ms). 상주 작업자 프로세스 2개가 미리 읽게 한다.
    흑백 변환(0.3 확률)은 작업자 안에서 그대로 무작위로 적용된다.
논문과 다르게 남는 것
  - 페널티 이미지: 논문은 ImageNet 전체, anomalib은 Imagenette(ImageNet 10개 클래스, 약 1.5GB).
  - 학습 스텝 수는 Engine(max_steps=...)으로 정한다. 논문 70,000.
"""
from __future__ import annotations

import random

import torch
import torchvision.transforms.v2.functional as TF

from anomalib.data import MVTecAD
from anomalib.models import EfficientAd
from torch.utils.data import DataLoader, Dataset

from sfv.patchcore_paper import RawScorePostProcessor

PAPER_STEPS = 70_000


class _CachedImages(Dataset):
    """데이터셋 항목을 한 번만 읽어 이미지를 size×size로 줄여 둔다."""

    def __init__(self, dataset, size: int) -> None:
        self.items = []
        for i in range(len(dataset)):
            it = dataset[i]
            if tuple(it.image.shape[-2:]) != (size, size):
                it = it.update(in_place=False, image=TF.resize(it.image, [size, size], antialias=True))
            self.items.append(it)
        self.collate_fn = dataset.collate_fn

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class HoldoutMVTecAD(MVTecAD):
    """학습 정상 이미지 일부를 떼어 EfficientAD 분위수 정규화 전용으로 쓰는 MVTecAD."""

    def __init__(self, holdout_ratio: float = 0.1, holdout_seed: int = 0, cache_size: int | None = 256,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.holdout_ratio = holdout_ratio
        self.holdout_seed = holdout_seed
        self.cache_size = cache_size  # None이면 캐시 없이 anomalib 기본 로더
        self.quantile_data = None
        self._cached_train = None

    def setup(self, stage: str | None = None) -> None:
        super().setup(stage)
        if self.quantile_data is None and self.holdout_ratio > 0:
            n = len(self.train_data)
            hold = set(random.Random(self.holdout_seed).sample(range(n), max(1, round(n * self.holdout_ratio))))
            self.quantile_data = self.train_data.subsample(sorted(hold))
            self.train_data = self.train_data.subsample([i for i in range(n) if i not in hold])

    def train_dataloader(self) -> DataLoader:
        if self.cache_size is None:
            return super().train_dataloader()
        if self._cached_train is None:
            self._cached_train = _CachedImages(self.train_data, self.cache_size)
        return DataLoader(self._cached_train, shuffle=True, batch_size=self.train_batch_size, num_workers=0,
                          collate_fn=self._cached_train.collate_fn)

    def quantile_dataloader(self) -> DataLoader:
        return DataLoader(self.quantile_data, batch_size=self.eval_batch_size, shuffle=False,
                          num_workers=self.num_workers, collate_fn=self.quantile_data.collate_fn)


class PaperEfficientAd(EfficientAd):
    def __init__(self, imagenet_dir="./datasets/imagenette", model_size: str = "small", imagenet_workers: int = 2,
                 **kwargs) -> None:
        kwargs.setdefault("post_processor", RawScorePostProcessor())
        super().__init__(imagenet_dir=imagenet_dir, model_size=model_size, **kwargs)
        self.imagenet_workers = imagenet_workers  # 0이면 anomalib 기본(메인 프로세스에서 읽기)

    def prepare_imagenette_data(self, image_size) -> None:
        super().prepare_imagenette_data(image_size)
        if self.imagenet_workers > 0:
            self.imagenet_loader = DataLoader(self.imagenet_loader.dataset, batch_size=self.batch_size, shuffle=True,
                                              pin_memory=True, num_workers=self.imagenet_workers,
                                              persistent_workers=True)
            self.imagenet_iterator = iter(self.imagenet_loader)

    def on_validation_start(self) -> None:
        dm = self.trainer.datamodule
        loader = dm.quantile_dataloader() if getattr(dm, "quantile_data", None) is not None else dm.val_dataloader()
        self.model.quantiles.update(self.map_norm_quantiles(loader))
