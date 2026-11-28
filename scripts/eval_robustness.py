"""3단계 실험 4: 촬영 조건 변화에 대한 강건성과 대책.

무엇을 하나
    1) 깨끗한 정상 이미지로 PatchCore(논문 설정)를 학습하고, 깨끗한 검증셋으로 임계값을 정한다.
       → 실제 라인에서 검사기를 세팅한 상태와 같다.
    2) 테스트 이미지에만 현장에서 흔한 조건 변화(밝기, 블러, 노이즈, 회전, 위치 이동)를 넣고
       같은 임계값으로 평가한다. → 세팅 후 조건이 바뀌었을 때 무슨 일이 생기는지 본다.
    3) 대책: 학습 정상 이미지에 무작위 조건 변화를 준 패치를 메모리 뱅크에 추가하고(재학습 없음),
       임계값을 다시 정한 뒤 같은 평가를 반복한다.

평가 분할은 실험 3과 같다(테스트셋을 불량 비율 유지하며 반분할, 시드 42).
점수는 정규화하지 않은 원래 점수(최근접 거리)를 쓴다. 조건 변화로 점수가 크게 움직여도 잘리지 않는다.
조건 변화는 256×256으로 줄인 이미지에 적용한다(모델 입력 직전 해상도 기준). 회전·이동은 정답 마스크도 같이 변환한다.
대책에 쓰는 변화는 테스트 강도와 겹치지 않도록 연속 구간에서 무작위로 뽑는다.

사용 예
    python scripts/eval_robustness.py                                 # 기본 5개 카테고리
    python scripts/eval_robustness.py --categories screw --no-mitigation

결과
    results/robustness_paper.csv   카테고리 × 모델(baseline/augmented) × 조건별 지표
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torchvision.transforms.v2.functional as TF
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from lightning.pytorch import seed_everything
from torchmetrics.functional.classification import binary_auroc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sfv.patchcore_paper import PaperPatchcore  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "datasets" / "mvtec_ad"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLIT_SEED = 42
SIZE, CROP = 256, 224

# (조건 이름, 강도). 강도 단위: brightness 배율, blur 표준편차(px, 256 기준), noise 표준편차(0~1 밝기),
# rotate 도, shift 이미지 폭 대비 비율
CONDITIONS = [
    ("clean", 0.0),
    ("brightness", 0.7), ("brightness", 0.8), ("brightness", 0.9),
    ("brightness", 1.1), ("brightness", 1.2), ("brightness", 1.3),
    ("blur", 1.0), ("blur", 2.0), ("blur", 3.0),
    ("noise", 0.02), ("noise", 0.05), ("noise", 0.10),
    ("rotate", 5.0), ("rotate", 10.0),
    ("shift", 0.05), ("shift", 0.10),
]


def _border_fill(img: torch.Tensor) -> list[float]:
    """회전·이동으로 생기는 빈 영역을 이미지 가장자리 평균색으로 채운다(인위적인 검은 띠 방지)."""
    edge = torch.cat([img[:, 0, :], img[:, -1, :], img[:, :, 0], img[:, :, -1]], dim=1)
    return edge.mean(dim=1).tolist()


def perturb(img: torch.Tensor, mask: torch.Tensor, kind: str, level: float, gen: torch.Generator):
    """img: (3, 256, 256) float 0~1, mask: (1, 256, 256) float 0/1."""
    if kind == "clean":
        return img, mask
    if kind == "brightness":
        return TF.adjust_brightness(img, level).clamp(0, 1), mask
    if kind == "blur":
        k = 2 * math.ceil(3 * level) + 1
        return TF.gaussian_blur(img, [k, k], [level, level]), mask
    if kind == "noise":
        return (img + torch.randn(img.shape, generator=gen) * level).clamp(0, 1), mask
    if kind in ("rotate", "shift"):
        angle = level if kind == "rotate" else 0.0
        shift = [round(level * SIZE), round(level * SIZE)] if kind == "shift" else [0, 0]
        out = TF.affine(img, angle=angle, translate=shift, scale=1.0, shear=[0.0, 0.0],
                        interpolation=TF.InterpolationMode.BILINEAR, fill=_border_fill(img))
        out_mask = TF.affine(mask, angle=angle, translate=shift, scale=1.0, shear=[0.0, 0.0],
                             interpolation=TF.InterpolationMode.NEAREST, fill=0.0)
        return out, out_mask
    raise ValueError(kind)


def random_perturb(img: torch.Tensor, rng: random.Random, gen: torch.Generator) -> torch.Tensor:
    """대책용: 연속 구간에서 조건 하나를 무작위로 골라 적용한다."""
    kind = rng.choice(["brightness", "blur", "noise", "rotate", "shift"])
    level = {
        "brightness": rng.uniform(0.7, 1.3),
        "blur": rng.uniform(0.5, 3.0),
        "noise": rng.uniform(0.01, 0.1),
        "rotate": rng.uniform(-10, 10),
        "shift": rng.uniform(-0.1, 0.1),
    }[kind]
    dummy = torch.zeros(1, *img.shape[-2:])
    return perturb(img, dummy, kind, level, gen)[0]


def load_items(dataset) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    items = []
    for i in range(len(dataset)):
        it = dataset[i]
        img = TF.resize(it.image, [SIZE, SIZE], antialias=True)
        mask = it.gt_mask if it.gt_mask is not None else torch.zeros(it.image.shape[-2:])
        mask = TF.resize(mask.float().reshape(1, *mask.shape[-2:]), [SIZE, SIZE],
                         interpolation=TF.InterpolationMode.NEAREST)
        items.append((img, mask, int(it.gt_label)))
    return items


@torch.no_grad()
def evaluate(model, items, kind: str, level: float, device: str) -> dict:
    gen = torch.Generator().manual_seed(0)
    scores, labels, preds, maps, masks = [], [], [], [], []
    for img, mask, label in items:
        x, m = perturb(img, mask, kind, level, gen)
        out = model(x.unsqueeze(0).to(device))
        scores.append(float(out.pred_score.flatten()[0]))
        preds.append(int(out.pred_label.flatten()[0]))
        labels.append(label)
        maps.append(out.anomaly_map.reshape(-1).cpu())
        masks.append(TF.center_crop(m, [CROP, CROP]).reshape(-1))
    s, y, p = torch.tensor(scores), torch.tensor(labels), torch.tensor(preds)
    normal, anomal = s[y == 0], s[y == 1]
    threshold = float(model.post_processor.image_threshold)
    pix_map, pix_mask = torch.cat(maps), torch.cat(masks).long()
    return {
        "image_AUROC": round(float(binary_auroc(s, y)), 4),
        "pixel_AUROC": round(float(binary_auroc(pix_map, pix_mask)), 4),
        "missed_defects": int(((p == 0) & (y == 1)).sum()),
        "false_alarms": int(((p == 1) & (y == 0)).sum()),
        "fpr_at_zero_miss": round(float((normal >= anomal.min()).float().mean()), 4),
        "normal_score_to_threshold": round(float(normal.mean()) / threshold, 4),  # 정상 점수 평균 / 임계값 (1.0 = 임계값)
        "n_test_normal": int((y == 0).sum()),
        "n_test_anomalous": int((y == 1).sum()),
    }


@torch.no_grad()
def augment_memory_bank(model, train_items, ratio: float, device: str, seed: int = 0) -> int:
    """조건 변화를 준 정상 이미지의 패치를 코어셋으로 줄여 메모리 뱅크에 추가한다."""
    rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
    core = model.model
    embeddings = []
    for img, _, _ in train_items:
        x = model.pre_processor.transform(random_perturb(img, rng, gen)).unsqueeze(0).to(device)
        feats = core.feature_extractor(x)
        feats = {k: core.feature_pooler(v) for k, v in feats.items()}
        embeddings.append(core.reshape_embedding(core.generate_embedding(feats)))
    extra = core.approximate_greedy_coreset(torch.vstack(embeddings), ratio)
    core.memory_bank = torch.vstack([core.memory_bank, extra.to(core.memory_bank.device)])
    return len(extra)


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_category(category: str, coreset: float, num_workers: int, mitigation: bool, out: Path) -> None:
    seed_everything(0, workers=True)  # 데이터 순서·코어셋 시작점 고정 → 같은 설정이면 같은 결과
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datamodule = MVTecAD(
        root=DATA_ROOT, category=category, train_batch_size=16, eval_batch_size=16, num_workers=num_workers,
        val_split_mode="from_test", val_split_ratio=0.5, seed=SPLIT_SEED,
    )
    model = PaperPatchcore(coreset_sampling_ratio=coreset, visualizer=False, evaluator=False)
    engine = Engine(default_root_dir=RESULTS_DIR / "robustness", logger=False, enable_progress_bar=False)
    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)  # 학습 + 깨끗한 검증셋으로 임계값 결정
    print(f"[{category}] 학습 {time.perf_counter() - t0:.0f}s, 메모리 뱅크 {len(model.model.memory_bank)}개")

    model = model.to(device).eval()
    test_items = load_items(datamodule.test_data)
    variants = [("baseline", None)]
    if mitigation:
        variants.append(("augmented", None))

    for variant, _ in variants:
        bank_size = len(model.model.memory_bank)
        if variant == "augmented":
            train_items = load_items(datamodule.train_data)
            added = augment_memory_bank(model, train_items, coreset, device)
            engine.validate(model=model, datamodule=datamodule, verbose=False)  # 늘어난 뱅크로 임계값 다시 결정
            model = model.to(device).eval()
            bank_size = len(model.model.memory_bank)
            print(f"[{category}] 대책: 조건 변화 정상 패치 {added}개 추가 → 메모리 뱅크 {bank_size}개")
        for kind, level in CONDITIONS:
            res = evaluate(model, test_items, kind, level, device)
            row = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "category": category, "model": variant, "memory_bank": bank_size,
                "condition": kind, "level": level, **res,
            }
            append_csv(out, row)
            print(
                f"[{category} {variant:9s} {kind:10s} {level:>5}] AUROC {res['image_AUROC']:.4f} | "
                f"미검출 {res['missed_defects']:>2} 과검출 {res['false_alarms']:>2}/{res['n_test_normal']} | "
                f"미검출 0일 때 과검출률 {res['fpr_at_zero_miss']:.0%} | 정상 점수/임계값 {res['normal_score_to_threshold']:.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=["bottle", "carpet", "screw", "pill", "toothbrush"])
    parser.add_argument("--coreset", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-mitigation", action="store_true", help="대책(메모리 뱅크 보강) 실험 생략")
    args = parser.parse_args()

    out = RESULTS_DIR / "robustness_paper.csv"
    for category in args.categories:
        if not (DATA_ROOT / category).exists():
            print(f"[skip] {category}: {DATA_ROOT / category} 없음")
            continue
        run_category(category, args.coreset, args.num_workers, not args.no_mitigation, out)
    print(f"기록: {out}")


if __name__ == "__main__":
    main()
