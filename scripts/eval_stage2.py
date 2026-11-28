"""2단계 묶음 실험: 검증셋 분리 + 정상 샘플 수 실험 + 순수 추론 지연.

무엇을 하나
    1) 검증셋 분리: 테스트셋을 라벨 비율을 유지한 채 반으로 나눠, 절반(검증)으로 임계값을 정하고
       나머지 절반(테스트)으로만 평가한다. 실험 1·2와 달리 임계값이 들어간 지표(F1, 미검출·과검출 수)도 공정하다.
    2) 정상 샘플 수 실험: 학습에 쓰는 정상 이미지를 5, 20, 50장, 전체로 바꿔가며 같은 테스트셋에서 비교한다.
       적은 장수는 어떤 이미지를 뽑느냐에 따라 결과가 흔들리므로 시드 3개로 반복한다.
    3) 순수 추론 지연: 전체 정상 이미지로 학습한 모델에서, 시각화·지표 계산을 빼고 이미지 1장 추론 시간을 잰다.

사용 예
    python scripts/eval_stage2.py                         # screw, pill, toothbrush 기본 실행
    python scripts/eval_stage2.py --categories screw --shots 5 20 all --seeds 0
    python scripts/eval_stage2.py --categories all        # 15개 카테고리 전체

결과
    results/stage2_paper.csv    카테고리 × 정상 샘플 수 × 시드별 지표 (논문 설정, 기본)
    results/latency_paper.csv   카테고리별 추론 지연 (ms)
    (--setting anomalib으로 돌리면 stage2.csv, latency.csv에 기록)
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from lightning.pytorch import seed_everything
from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score
from anomalib.models import Patchcore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sfv.patchcore_paper import PaperPatchcore  # noqa: E402
DATA_ROOT = PROJECT_ROOT / "datasets" / "mvtec_ad"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLIT_SEED = 42  # 검증/테스트 분할은 모든 실행에서 같게 고정 (비교 가능하도록)

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]


class FewShotMVTecAD(MVTecAD):
    """정상 학습 이미지를 n장만 무작위로 남기는 MVTecAD."""

    def __init__(self, n_train: int | None, subset_seed: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_train = n_train
        self.subset_seed = subset_seed
        self._subsampled = False

    def setup(self, stage: str | None = None) -> None:
        super().setup(stage)
        if self.n_train is not None and not self._subsampled:
            total = len(self.train_data)
            if self.n_train < total:
                idx = sorted(random.Random(self.subset_seed).sample(range(total), self.n_train))
                self.train_data = self.train_data.subsample(idx)
            self._subsampled = True


def build_evaluator() -> Evaluator:
    return Evaluator(
        test_metrics=[
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
            AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
            AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
        ],
    )


def operating_metrics(predictions) -> dict:
    """테스트셋 예측으로 현장 기준 지표를 계산한다."""
    scores = torch.cat([b.pred_score.flatten().cpu() for b in predictions]).numpy()
    preds = torch.cat([b.pred_label.flatten().cpu() for b in predictions]).numpy().astype(int)
    labels = torch.cat([b.gt_label.flatten().cpu() for b in predictions]).numpy().astype(int)
    normal, anomal = scores[labels == 0], scores[labels == 1]
    # 미검출 0이 되도록 임계값을 가장 낮은 불량 점수에 맞췄을 때, 정상을 불량으로 잡는 비율
    fpr_at_tpr100 = float((normal >= anomal.min()).mean()) if len(anomal) and len(normal) else float("nan")
    return {
        "n_test_normal": int((labels == 0).sum()),
        "n_test_anomalous": int((labels == 1).sum()),
        "missed_defects": int(((preds == 0) & (labels == 1)).sum()),  # 미검출 (검증셋 임계값 기준)
        "false_alarms": int(((preds == 1) & (labels == 0)).sum()),    # 과검출 (검증셋 임계값 기준)
        "fpr_at_zero_miss": round(fpr_at_tpr100, 4),
    }


def measure_latency(model: Patchcore, datamodule: MVTecAD, warmup: int = 10, runs: int = 50) -> dict:
    """전처리 + 모델 + 후처리, 이미지 1장 기준. 시각화·지표 계산·데이터 로딩은 제외."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    image = next(iter(datamodule.test_dataloader())).image[:1].to(device)
    times = []
    with torch.no_grad():
        for i in range(warmup + runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(image)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    return {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "memory_bank": int(model.model.memory_bank.shape[0]),
        "ms_mean": round(float(np.mean(times)), 2),
        "ms_p95": round(float(np.percentile(times, 95)), 2),
    }


def run_one(category: str, n_train: int | None, seed: int, coreset: float, num_workers: int, latency: bool, setting: str = "paper"):
    seed_everything(0, workers=True)  # 데이터 순서·코어셋 시작점 고정 → 같은 설정이면 같은 결과
    datamodule = FewShotMVTecAD(
        n_train=n_train,
        subset_seed=seed,
        root=DATA_ROOT,
        category=category,
        train_batch_size=16,
        eval_batch_size=16,
        num_workers=num_workers,
        val_split_mode="from_test",
        val_split_ratio=0.5,
        seed=SPLIT_SEED,
    )
    common = {"coreset_sampling_ratio": coreset, "evaluator": build_evaluator(), "visualizer": False}  # 시각화 저장 생략 (속도)
    if setting == "paper":
        model = PaperPatchcore(**common)
    else:
        model = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), num_neighbors=9, **common)
    engine = Engine(default_root_dir=RESULTS_DIR / "stage2", logger=False, enable_progress_bar=False)

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)
    fit_sec = time.perf_counter() - t0

    metrics = engine.test(model=model, datamodule=datamodule, verbose=False)[0]
    predictions = engine.predict(model=model, dataloaders=datamodule.test_dataloader(), return_predictions=True)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "category": category,
        "n_train": len(datamodule.train_data),
        "seed": seed,
        "coreset": coreset,
        "image_AUROC": round(float(metrics["image_AUROC"]), 4),
        "image_F1": round(float(metrics["image_F1Score"]), 4),
        "pixel_AUROC": round(float(metrics["pixel_AUROC"]), 4),
        "pixel_AUPRO": round(float(metrics["pixel_AUPRO"]), 4),
        **operating_metrics(predictions),
        "fit_sec": round(fit_sec, 1),
    }
    lat = measure_latency(model, datamodule) if latency else None
    return row, lat


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=["screw", "pill", "toothbrush"], help="카테고리들 또는 all")
    parser.add_argument("--shots", nargs="+", default=["5", "20", "50", "all"], help="정상 학습 이미지 수 (all = 전체)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="적은 장수에서 반복할 시드")
    parser.add_argument("--coreset", type=float, default=0.1)
    parser.add_argument("--setting", choices=["paper", "anomalib"], default="paper", help="paper: 논문 설정(기본), anomalib: 라이브러리 기본값")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    categories = CATEGORIES if args.categories == ["all"] else args.categories
    suffix = "_paper" if args.setting == "paper" else ""
    stage2_name, latency_name = f"stage2{suffix}.csv", f"latency{suffix}.csv"
    for category in categories:
        if not (DATA_ROOT / category).exists():
            print(f"[skip] {category}: {DATA_ROOT / category} 없음")
            continue
        for shot in args.shots:
            n_train = None if shot == "all" else int(shot)
            seeds = [0] if n_train is None else args.seeds  # 전체 사용은 뽑기가 없으니 1회
            for seed in seeds:
                row, lat = run_one(category, n_train, seed, args.coreset, args.num_workers, latency=n_train is None, setting=args.setting)
                append_csv(RESULTS_DIR / stage2_name, row)
                print(
                    f"[{category} n={row['n_train']:>3} seed={seed}] image AUROC {row['image_AUROC']:.4f} | "
                    f"F1 {row['image_F1']:.4f} | 미검출 {row['missed_defects']} 과검출 {row['false_alarms']} | "
                    f"미검출 0일 때 과검출률 {row['fpr_at_zero_miss']:.1%} | AUPRO {row['pixel_AUPRO']:.4f}"
                )
                if lat:
                    append_csv(RESULTS_DIR / latency_name, {"category": category, **lat})
                    print(f"[{category}] 추론 {lat['ms_mean']} ms (p95 {lat['ms_p95']} ms), 메모리 뱅크 {lat['memory_bank']}개, {lat['device']}")
    print(f"기록: {RESULTS_DIR / stage2_name}, {RESULTS_DIR / latency_name}")


if __name__ == "__main__":
    main()
