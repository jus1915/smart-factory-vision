"""PatchCore 논문(Roth et al., CVPR 2022) 및 공식 구현과 같은 설정의 anomalib 모델.

anomalib 2.7의 Patchcore는 논문과 다른 기본값을 몇 가지 쓴다. 이 모듈은 공식 구현
(amazon-science/patchcore-inspection)의 MVTec AD 기준 실행 설정에 맞춰 다음을 바꾼다.

| 항목 | anomalib 기본값 | 논문 / 공식 구현 (이 모듈) |
|---|---|---|
| 백본 가중치 | timm `wide_resnet50_2` 기본값(racm_in1k, timm 자체 재학습) | torchvision 원본 ImageNet 가중치 (timm `tv_in1k`) |
| 입력 | 256×256 리사이즈만 | 256 리사이즈 → 가운데 224×224 크롭 |
| 이웃 집계 | 채널별 3×3 평균 풀링 | 3×3 패치를 펼친 벡터를 적응형 평균 풀링 |
| 특징 차원 | layer2+layer3 이어 붙여 1536 | 층별 1024로 축소 → 합쳐서 1024 |
| 코어셋 | 희소 랜덤 투영 + 정확한 greedy | 128차원 선형 랜덤 투영 + 근사 greedy (시작점 10개) |
| 이미지 점수 | 최댓값 × 이웃 9개 기반 보정 | 패치 점수 최댓값 (최근접 1개) |

나머지(WideResNet-50-2 layer2·layer3, 패치 크기 3, 최근접 1개 거리, 업샘플 + 가우시안 σ=4)는 같다.

평가 관련: anomalib의 기본 후처리는 점수를 검증셋 기준으로 0~1 정규화하면서 범위를 벗어난 값을 잘라내고(clamp),
지표도 이 잘린 점수로 계산한다. 잘린 값끼리 동점이 생기면 AUROC와 과검출률이 왜곡되므로, 이 모델은 정규화를 끄고
원래 점수(최근접 거리)로 임계값과 지표를 계산한다. 임계값 결정(검증셋 F1 최대)은 그대로 쓴다.
(정규화를 끄면 anomalib이 원래 점수에 정규화 임계값 0.5를 적용하는 문제가 있어 RawScorePostProcessor로 고쳤다.)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from anomalib.models import Patchcore
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from anomalib.post_processing import PostProcessor

PAPER_IMAGE_SIZE = (256, 256)
PAPER_CROP_SIZE = (224, 224)


def _patchify(feature: torch.Tensor, patchsize: int = 3) -> torch.Tensor:
    """(B, C, H, W) → (B, C·p·p, H, W). 각 위치의 p×p 이웃을 채널 방향으로 펼친다 (공식 PatchMaker.patchify와 같은 순서)."""
    b, c, h, w = feature.shape
    unfolded = F.unfold(feature, kernel_size=patchsize, stride=1, padding=(patchsize - 1) // 2)
    return unfolded.reshape(b, c * patchsize * patchsize, h, w)


def _mean_map(vectors: torch.Tensor, dim: int) -> torch.Tensor:
    """(N, D) → (N, dim). 공식 MeanMapper / Aggregator: 1차원 적응형 평균 풀링."""
    return F.adaptive_avg_pool1d(vectors.unsqueeze(1), dim).squeeze(1)


class RawScorePostProcessor(PostProcessor):
    """정규화 없이 원래 점수로 임계값을 적용하는 후처리.

    anomalib 2.7.1의 PostProcessor는 정규화를 꺼도 판정에 정규화된 임계값(1 - sensitivity = 0.5)을 써서,
    원래 점수(거리 값)에 0.5를 적용하는 문제가 있다. 정규화를 끈 경우 원래 임계값을 쓰도록 고친다.
    """

    def __init__(self) -> None:
        super().__init__(enable_normalization=False)

    @property
    def normalized_image_threshold(self) -> torch.Tensor:
        return self.image_threshold

    @property
    def normalized_pixel_threshold(self) -> torch.Tensor:
        return self.pixel_threshold


class PaperPatchcoreModel(PatchcoreModel):
    def __init__(
        self,
        layers: Sequence[str],
        backbone: str = "wide_resnet50_2.tv_in1k",
        pre_trained: bool = True,
        patchsize: int = 3,
        pretrain_embed_dimension: int = 1024,
        target_embed_dimension: int = 1024,
        coreset_projection_dim: int = 128,
        coreset_starting_points: int = 10,
        seed: int = 0,
    ) -> None:
        # num_neighbors=1 → 이미지 점수 = 패치 점수 최댓값 (공식 구현과 동일)
        super().__init__(layers=layers, backbone=backbone, pre_trained=pre_trained, num_neighbors=1)
        self.feature_pooler = torch.nn.Identity()  # 이웃 집계는 generate_embedding에서 수행
        self.patchsize = patchsize
        self.pretrain_embed_dimension = pretrain_embed_dimension
        self.target_embed_dimension = target_embed_dimension
        self.coreset_projection_dim = coreset_projection_dim
        self.coreset_starting_points = coreset_starting_points
        self.seed = seed

    def generate_embedding(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """공식 PatchCore._embed와 같은 방식으로 (B, target_dim, H, W) 임베딩을 만든다."""
        layer_features = [features[layer] for layer in self.layers]
        ref_h, ref_w = layer_features[0].shape[-2:]
        per_layer = []
        for feat in layer_features:
            patches = _patchify(feat, self.patchsize)  # (B, C·9, h, w)
            if patches.shape[-2:] != (ref_h, ref_w):
                patches = F.interpolate(patches, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
            b = patches.shape[0]
            vectors = patches.permute(0, 2, 3, 1).reshape(b * ref_h * ref_w, -1)  # (B·H·W, C·9)
            per_layer.append(_mean_map(vectors, self.pretrain_embed_dimension))
        stacked = torch.stack(per_layer, dim=1).reshape(per_layer[0].shape[0], -1)  # (N, L·1024)
        embedding = _mean_map(stacked, self.target_embed_dimension)  # (N, 1024)
        b = layer_features[0].shape[0]
        return embedding.reshape(b, ref_h, ref_w, -1).permute(0, 3, 1, 2)

    @staticmethod
    def _distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        aa = (a * a).sum(1, keepdim=True)
        bb = (b * b).sum(1, keepdim=True).T
        return (aa - 2 * a @ b.T + bb).clamp(min=0).sqrt()

    @torch.no_grad()
    def approximate_greedy_coreset(self, features: torch.Tensor, ratio: float) -> torch.Tensor:
        """공식 ApproximateGreedyCoresetSampler: 선형 랜덤 투영(128차원) + 시작점 10개 근사 greedy."""
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        projection = torch.nn.Linear(features.shape[1], self.coreset_projection_dim, bias=False)
        bound = 1 / np.sqrt(features.shape[1])  # nn.Linear 기본 초기화와 같은 분포
        projection.weight.data = (torch.rand(projection.weight.shape, generator=generator) * 2 - 1) * bound
        reduced = projection.to(features.device)(features)

        n = len(reduced)
        n_start = min(self.coreset_starting_points, n)
        rng = np.random.default_rng(self.seed)
        start = torch.as_tensor(rng.choice(n, n_start, replace=False), device=reduced.device)
        anchor = self._distances(reduced, reduced[start]).mean(dim=1)  # 시작점들까지 평균 거리

        k = int(n * ratio)
        selected = []
        for _ in range(k):
            idx = int(torch.argmax(anchor))
            selected.append(idx)
            anchor = torch.minimum(anchor, self._distances(reduced, reduced[idx : idx + 1]).squeeze(1))
        return features[selected]

    def subsample_embedding(self, sampling_ratio: float, embeddings: torch.Tensor | None = None) -> None:
        del embeddings
        if len(self.embedding_store) == 0:
            msg = "Embedding store is empty. Cannot perform coreset selection."
            raise ValueError(msg)
        memory_bank = torch.vstack(self.embedding_store)
        self.embedding_store.clear()
        self.memory_bank = self.approximate_greedy_coreset(memory_bank, sampling_ratio)


class PaperPatchcore(Patchcore):
    """논문 설정 PatchCore. 사용법은 anomalib Patchcore와 같다."""

    def __init__(
        self,
        backbone: str = "wide_resnet50_2.tv_in1k",
        layers: Sequence[str] = ("layer2", "layer3"),
        pre_trained: bool = True,
        coreset_sampling_ratio: float = 0.1,
        seed: int = 0,
        **kwargs,
    ) -> None:
        kwargs.setdefault("post_processor", RawScorePostProcessor())  # 잘림 없는 원래 점수 + 원래 임계값
        kwargs.setdefault(
            "pre_processor",
            Patchcore.configure_pre_processor(image_size=PAPER_IMAGE_SIZE, center_crop_size=PAPER_CROP_SIZE),
        )
        super().__init__(
            backbone=backbone,
            layers=layers,
            pre_trained=pre_trained,
            coreset_sampling_ratio=coreset_sampling_ratio,
            num_neighbors=1,
            **kwargs,
        )
        self.model = PaperPatchcoreModel(layers=layers, backbone=backbone, pre_trained=pre_trained, seed=seed)
