"""MVTec AD 카테고리별 PatchCore 학습 및 평가 (anomalib 2.x).

사용 예:
    python scripts/train_patchcore.py --category bottle
    python scripts/train_patchcore.py --category screw --coreset 0.01
    python scripts/train_patchcore.py --category all

결과:
    results/metrics.csv          카테고리별 지표 누적 기록 (실행할 때마다 한 줄씩 추가)
    results/Patchcore/MVTecAD/<category>/...   이상 맵 시각화 이미지와 체크포인트
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score
from anomalib.models import Patchcore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "datasets" / "mvtec_ad"
RESULTS_DIR = PROJECT_ROOT / "results"

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]


def build_evaluator() -> Evaluator:
    """이미지 단위(판정)와 픽셀 단위(위치) 지표를 함께 계산한다."""
    return Evaluator(
        test_metrics=[
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
            AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
            AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
        ],
    )


def run(category: str, coreset: float, backbone: str, num_workers: int) -> dict:
    datamodule = MVTecAD(
        root=DATA_ROOT,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=num_workers,  # Windows에서 문제가 생기면 0으로
    )
    model = Patchcore(
        backbone=backbone,
        layers=("layer2", "layer3"),
        coreset_sampling_ratio=coreset,
        num_neighbors=9,
        evaluator=build_evaluator(),
    )
    engine = Engine(default_root_dir=RESULTS_DIR, logger=False)

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)      # 정상 패치 수집 + 코어셋 (역전파 없음)
    fit_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    metrics = engine.test(model=model, datamodule=datamodule, verbose=False)[0]
    test_sec = time.perf_counter() - t0

    n_test = len(datamodule.test_data)
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "category": category,
        "backbone": backbone,
        "coreset": coreset,
        "image_AUROC": round(float(metrics["image_AUROC"]), 4),
        "image_F1Score": round(float(metrics["image_F1Score"]), 4),
        "pixel_AUROC": round(float(metrics["pixel_AUROC"]), 4),
        "pixel_AUPRO": round(float(metrics["pixel_AUPRO"]), 4),
        "fit_sec": round(fit_sec, 1),
        "test_ms_per_image": round(test_sec / n_test * 1000, 1),
    }
    return row


def append_csv(row: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "metrics.csv"
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", default="bottle", help="카테고리 이름 또는 all")
    parser.add_argument("--coreset", type=float, default=0.1, help="코어셋 비율 (논문 기본 0.1, 빠른 실험 0.01)")
    parser.add_argument("--backbone", default="wide_resnet50_2")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    categories = CATEGORIES if args.category == "all" else [args.category]
    path = RESULTS_DIR / "metrics.csv"
    for category in categories:
        if not (DATA_ROOT / category).exists():
            print(f"[skip] {category}: {DATA_ROOT / category} 없음")
            continue
        row = run(category, args.coreset, args.backbone, args.num_workers)
        path = append_csv(row)
        print(
            f"[{category}] image AUROC {row['image_AUROC']:.4f} | pixel AUROC {row['pixel_AUROC']:.4f} | "
            f"AUPRO {row['pixel_AUPRO']:.4f} | fit {row['fit_sec']}s | {row['test_ms_per_image']} ms/img"
        )
    print(f"기록: {path}")


if __name__ == "__main__":
    main()
