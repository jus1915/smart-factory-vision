"""실험 6 — 모델 비교(PatchCore 코어셋 1·10·25% vs EfficientAD-S)와 ONNX 변환.

같은 평가 분할(실험 3과 같음: 테스트 절반 = 검증, seed 42)에서 모델마다 측정한다.
  - 정확도: Image AUROC, Pixel AUROC, AUPRO(FPR 30%까지) — 테스트 전체(검증 절반 + 테스트 절반)로 계산해 논문 수치와 비교
  - 현장 지표: 검증 절반으로 정한 임계값을 테스트 절반에 적용한 미검출·과검출, 미검출 0일 때 과검출률
  - 비용: 학습(세팅) 시간, 추론 지연(배치 1, 256×256 CPU 텐서 입력 → 점수가 CPU에 돌아올 때까지, 전송 포함),
          추론 GPU 메모리 최댓값, ONNX 파일 크기
  - ONNX: anomalib to_onnx(전처리·후처리 포함)로 내보낸 뒤 onnxruntime CPU·CUDA 지연, PyTorch 대비 점수 차이와 판정 일치율

모델 이름
  patchcore_1 / patchcore_10 / patchcore_25   논문 설정 PatchCore, 코어셋 1·10·25% (논문 표의 세 비율)
  efficientad_s                               논문 설정 EfficientAD-S (70,000 스텝, src/sfv/efficientad_paper.py)

결과는 results/models.csv 에 한 줄씩 추가되고, 이미 있는 (모델, 카테고리)는 건너뛴다(중단 후 이어서 실행 가능).
"""
from __future__ import annotations

import argparse
import csv
import gc
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.metrics.aupro import _AUPRO
from lightning.pytorch import seed_everything
from torchmetrics.functional.classification import binary_auroc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sfv.efficientad_paper import PAPER_STEPS, HoldoutMVTecAD, PaperEfficientAd  # noqa: E402
from sfv.patchcore_paper import PaperPatchcore  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "datasets" / "mvtec_ad"
IMAGENET_DIR = PROJECT_ROOT / "datasets" / "imagenette"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_PATH = RESULTS_DIR / "models.csv"
SPLIT_SEED = 42
SIZE = 256
ALL_CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
                  "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
MODELS = ["patchcore_1", "patchcore_10", "patchcore_25", "efficientad_s"]

FIELDS = ["model", "category", "image_AUROC", "pixel_AUROC", "pixel_AUPRO", "missed_defects", "false_alarms",
          "fpr_at_zero_miss", "n_test_normal", "n_test_anomalous", "train_s", "torch_ms", "torch_ms_p95",
          "torch_gpu_mb", "size_note", "onnx_mb", "ort_cpu_ms", "ort_cuda_ms", "ort_max_score_diff",
          "ort_label_agree", "device", "steps"]


# ---------------------------------------------------------------- 모델·데이터 구성
def build(model_name: str, category: str, num_workers: int, steps: int, fast_data: bool = True):
    split = dict(root=DATA_ROOT, category=category, eval_batch_size=16, num_workers=num_workers,
                 val_split_mode="from_test", val_split_ratio=0.5, seed=SPLIT_SEED)
    if model_name.startswith("patchcore"):
        ratio = int(model_name.split("_")[1]) / 100
        dm = MVTecAD(train_batch_size=16, **split)
        model = PaperPatchcore(coreset_sampling_ratio=ratio, visualizer=False, evaluator=False)
        engine = Engine(default_root_dir=RESULTS_DIR / "models", logger=False, enable_progress_bar=False)
    elif model_name == "efficientad_s":
        # 논문: 배치 1. fast_data: 학습 이미지 256 캐시 + Imagenette 상주 작업자 2개 (결과는 같고 속도만 다름)
        dm = HoldoutMVTecAD(train_batch_size=1, cache_size=SIZE if fast_data else None, **split)
        model = PaperEfficientAd(imagenet_dir=IMAGENET_DIR, model_size="small", imagenet_workers=2 if fast_data else 0,
                                 visualizer=False, evaluator=False)
        # 학습 중 검증은 끄고(매 에폭 분위수 재계산 방지) 학습이 끝난 뒤 한 번만 validate 한다.
        engine = Engine(default_root_dir=RESULTS_DIR / "models", logger=False, enable_progress_bar=True,
                        max_steps=steps, max_epochs=-1, check_val_every_n_epoch=10**6)
    else:
        raise ValueError(model_name)
    return dm, model, engine


def size_note(model_name: str, model) -> str:
    if model_name.startswith("patchcore"):
        return f"memory_bank={int(model.model.memory_bank.shape[0])}"
    n = sum(p.numel() for p in model.model.parameters())
    return f"params={n / 1e6:.1f}M"


# ---------------------------------------------------------------- 평가
def _resize256(img: torch.Tensor) -> torch.Tensor:
    return TF.resize(img, [SIZE, SIZE], antialias=True)


@torch.no_grad()
def predict(model, dataset, device) -> dict:
    """256×256으로 줄인 이미지를 넣어 점수·판정·지도를 얻고, 마스크를 지도와 같은 좌표로 맞춘다."""
    scores, labels, preds, maps, masks, inputs = [], [], [], [], [], []
    for i in range(len(dataset)):
        it = dataset[i]
        x = _resize256(it.image)
        out = model(x.unsqueeze(0).to(device))
        amap = out.anomaly_map.reshape(out.anomaly_map.shape[-2:]).cpu()
        m = it.gt_mask if it.gt_mask is not None else torch.zeros(it.image.shape[-2:])
        m = TF.resize(m.float().reshape(1, *m.shape[-2:]), [SIZE, SIZE], interpolation=TF.InterpolationMode.NEAREST)
        m = TF.center_crop(m, list(amap.shape))[0]  # PatchCore 224 중앙 크롭과 같은 영역 / EfficientAD는 그대로
        scores.append(float(out.pred_score.flatten()[0]))
        preds.append(int(out.pred_label.flatten()[0]))
        labels.append(int(it.gt_label))
        maps.append(amap)
        masks.append(m)
        inputs.append(x)
    return {"scores": torch.tensor(scores), "labels": torch.tensor(labels), "preds": torch.tensor(preds),
            "maps": torch.stack(maps), "masks": torch.stack(masks), "inputs": inputs}


def metrics(val: dict, test: dict) -> dict:
    s = torch.cat([val["scores"], test["scores"]])
    y = torch.cat([val["labels"], test["labels"]])
    maps = torch.cat([val["maps"], test["maps"]])
    masks = torch.cat([val["masks"], test["masks"]]).long()
    aupro = _AUPRO(fpr_limit=0.3)
    aupro.update(maps, masks)
    ts, ty, tp = test["scores"], test["labels"], test["preds"]
    normal, anomal = ts[ty == 0], ts[ty == 1]
    return {
        "image_AUROC": round(float(binary_auroc(s, y)), 4),
        "pixel_AUROC": round(float(binary_auroc(maps.flatten(), masks.flatten())), 4),
        "pixel_AUPRO": round(float(aupro.compute()), 4),
        "missed_defects": int(((tp == 0) & (ty == 1)).sum()),
        "false_alarms": int(((tp == 1) & (ty == 0)).sum()),
        "fpr_at_zero_miss": round(float((normal >= anomal.min()).float().mean()), 4),
        "n_test_normal": int((ty == 0).sum()),
        "n_test_anomalous": int((ty == 1).sum()),
    }


def _timeit(fn, warmup: int, runs: int, cuda: bool) -> list[float]:
    times = []
    for i in range(warmup + runs):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return times


@torch.no_grad()
def torch_latency(model, x_cpu: torch.Tensor, device: str, warmup=20, runs=100) -> dict:
    cuda = device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t = _timeit(lambda: model(x_cpu.to(device)).pred_score.cpu(), warmup, runs, cuda)
    return {"torch_ms": round(float(np.mean(t)), 2), "torch_ms_p95": round(float(np.percentile(t, 95)), 2),
            "torch_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else ""}


def onnx_eval(model, test: dict, x_cpu: torch.Tensor, export_dir: Path) -> dict:
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):  # torch가 가진 CUDA·cuDNN DLL을 onnxruntime-gpu가 쓰게 한다
        try:
            ort.preload_dlls()
        except Exception:
            pass
    model = model.cpu().eval()
    path = model.to_onnx(export_dir, input_size=(SIZE, SIZE), opset_version=18)
    # 큰 가중치(메모리 뱅크 등)는 .onnx 옆 외부 데이터 파일로 저장되므로 폴더 전체 크기를 잰다
    res = {"onnx_mb": round(sum(f.stat().st_size for f in path.parent.iterdir() if f.is_file()) / 2**20, 1)}
    x = x_cpu.numpy()
    sessions = {"cpu": ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])}
    if "CUDAExecutionProvider" in ort.get_available_providers():
        s = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        if s.get_providers()[0] == "CUDAExecutionProvider":
            sessions["cuda"] = s
    names = [o.name for o in sessions["cpu"].get_outputs()]
    i_score, i_label = names.index("pred_score"), names.index("pred_label")
    for k, s in sessions.items():
        t = _timeit(lambda: s.run(None, {"input": x}), 10, 50 if k == "cuda" else 20, False)
        res[f"ort_{k}_ms"] = round(float(np.mean(t)), 2)
    # 테스트 절반 전체로 PyTorch(CPU) vs ONNX 점수·판정 비교 (빠른 쪽 세션 사용)
    s = sessions.get("cuda", sessions["cpu"])
    diffs, agree = [], []
    with torch.no_grad():
        for img, tscore, tpred in zip(test["inputs"], test["scores"], test["preds"]):
            out = s.run(None, {"input": img.unsqueeze(0).numpy()})
            diffs.append(abs(float(out[i_score].flatten()[0]) - float(tscore)))
            agree.append(int(out[i_label].flatten()[0]) == int(tpred))
    res["ort_max_score_diff"] = f"{max(diffs):.2e}"
    res["ort_label_agree"] = round(float(np.mean(agree)), 4)
    return res


# ---------------------------------------------------------------- 실행
def run_one(model_name, category, args, device) -> dict:
    seed_everything(0, workers=True)
    dm, model, engine = build(model_name, category, args.num_workers, args.steps)
    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=dm)
    if model_name == "efficientad_s":
        engine.validate(model=model, datamodule=dm, verbose=False)  # 분위수(학습 10% 홀드아웃) + 임계값(검증 절반)
    train_s = round(time.perf_counter() - t0, 1)
    model = model.to(device).eval()
    val, test = predict(model, dm.val_data, device), predict(model, dm.test_data, device)
    row = {"model": model_name, "category": category, **metrics(val, test), "train_s": train_s,
           "size_note": size_note(model_name, model),
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "steps": args.steps if model_name == "efficientad_s" else ""}
    x_cpu = test["inputs"][0].unsqueeze(0).contiguous()
    row.update(torch_latency(model, x_cpu, device))
    if not args.no_onnx:
        keep = args.keep_onnx and category in args.keep_onnx
        if keep:
            row.update(onnx_eval(model, test, x_cpu, RESULTS_DIR / "onnx" / model_name / category))
        else:
            with tempfile.TemporaryDirectory() as d:
                row.update(onnx_eval(model, test, x_cpu, Path(d)))
    del model, engine, dm
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return row


def summarize(rows: list[dict]) -> None:
    print("\n=== 모델별 평균 (카테고리 수가 같을 때만 비교 가능) ===")
    print(f"{'model':<15}{'n':>3}{'imgAUROC':>9}{'pixAUROC':>9}{'AUPRO':>7}{'zeroMiss_FPR':>13}"
          f"{'train_s':>8}{'torch_ms':>9}{'ortCPU':>8}{'ortCUDA':>8}{'onnxMB':>8}")
    for m in MODELS:
        r = [x for x in rows if x["model"] == m]
        if not r:
            continue

        def avg(k):
            v = [float(x[k]) for x in r if x.get(k) not in ("", None)]
            return float(np.mean(v)) if v else float("nan")
        print(f"{m:<15}{len(r):>3}{avg('image_AUROC'):>9.4f}{avg('pixel_AUROC'):>9.4f}{avg('pixel_AUPRO'):>7.3f}"
              f"{avg('fpr_at_zero_miss'):>13.3f}{avg('train_s'):>8.0f}{avg('torch_ms'):>9.1f}"
              f"{avg('ort_cpu_ms'):>8.1f}{avg('ort_cuda_ms'):>8.1f}{avg('onnx_mb'):>8.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--categories", nargs="+", default=ALL_CATEGORIES)
    ap.add_argument("--steps", type=int, default=PAPER_STEPS, help="EfficientAD 학습 스텝 (논문 70,000)")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--keep-onnx", nargs="*", default=["bottle"], help="ONNX 파일을 results/onnx에 남길 카테고리")
    ap.add_argument("--out", type=Path, default=OUT_PATH, help="결과 CSV (빠른 점검은 다른 파일로)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = list(csv.DictReader(args.out.open(encoding="utf-8"))) if args.out.exists() else []
    if args.summary_only:
        summarize([r for r in rows if r["category"] in args.categories])
        return
    done = {(r["model"], r["category"]) for r in rows}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    new = not args.out.exists()
    with args.out.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for m in args.models:            # 모델 순서대로: PatchCore 세 개를 먼저 끝내고 EfficientAD
            for cat in args.categories:
                if (m, cat) in done:
                    continue
                t0 = time.perf_counter()
                row = run_one(m, cat, args, device)
                w.writerow(row)
                f.flush()
                rows.append({k: str(v) for k, v in row.items()})
                print(f"[{m} | {cat}] AUROC {row['image_AUROC']:.4f}, AUPRO {row['pixel_AUPRO']:.3f}, "
                      f"학습 {row['train_s']:.0f}s, torch {row['torch_ms']}ms, "
                      f"ORT CUDA {row.get('ort_cuda_ms', '-')}ms — 총 {time.perf_counter() - t0:.0f}s")
    summarize([r for r in rows if r["category"] in args.categories])


if __name__ == "__main__":
    main()
