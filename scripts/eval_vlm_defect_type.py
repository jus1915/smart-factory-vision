"""실험 5 — VLM이 결함 '종류'를 맞히는가 (PatchCore가 짚은 위치를 주면 더 잘 맞히는가).

PatchCore는 "이상하다/어디가"까지만 알려주고 "무슨 결함인지"는 모른다. 그 빈칸을 VLM이 채울 수
있는지 정량으로 본다. MVTec 테스트 결함 이미지의 폴더 이름(crack, scratch, ...)이 정답이다.

과제: 카테고리별 결함 유형 객관식 (보기 순서는 이미지마다 섞음, 답은 보기 글자 로짓 비교)
  - combined(여러 결함 섞임) 유형과 toothbrush(결함 유형 1개)는 제외 → 14개 카테고리
조건:
  A  전체 이미지만
  B  전체 이미지 + PatchCore 이상 지도 최댓값 위치를 중심으로 자른 확대 이미지
  C  전체 이미지 + 정답 마스크 위치로 자른 확대 이미지 (상한선: 위치를 완벽히 알 때)
  D  B + 같은 카테고리 정상 이미지 1장 (비교 기준)
지표: 정확도(전체, 카테고리별), 무작위 기준선(1/보기 수 평균), PatchCore 최댓값이 결함 마스크 안에 든 비율

2단계로 나눠 GPU 메모리를 아낀다.
  1) 카테고리별 PatchCore 학습 → 결함 이미지마다 이상 지도 최댓값 위치를 results/vlm_peaks.json에 저장
  2) VLM을 한 번만 띄워 모든 조건 평가 → results/vlm_defect_cls.csv (중단 후 다시 실행하면 이어서 진행)
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATA_ROOT = PROJECT_ROOT / "datasets" / "mvtec_ad"
RESULTS_DIR = PROJECT_ROOT / "results"
PEAKS_PATH = RESULTS_DIR / "vlm_peaks.json"
OUT_PATH = RESULTS_DIR / "vlm_defect_cls.csv"
DESC_PATH = RESULTS_DIR / "vlm_descriptions.csv"
SIZE, CROP = 256, 224
OFFSET = (SIZE - CROP) // 2  # 256 → 224 중앙 크롭에서 잘려 나간 한쪽 폭 (16px)

# 보기에 쓰는 결함 설명. 폴더 이름만 주면 모델이 'poke' 같은 말을 해석하기 어려우므로 짧은 영어 설명을 붙인다.
DEFECTS: dict[str, dict[str, str]] = {
    "bottle": {
        "broken_large": "a large piece of the bottle rim is broken off",
        "broken_small": "a small chip is broken off the bottle rim",
        "contamination": "foreign material or dirt inside the bottle",
    },
    "cable": {
        "bent_wire": "a wire strand is bent out of place",
        "cable_swap": "two of the three cables are in swapped positions (wrong colors)",
        "cut_inner_insulation": "the inner insulation of a cable is cut",
        "cut_outer_insulation": "the outer sheath of the cable is cut",
        "missing_cable": "one of the three cables is missing",
        "missing_wire": "the copper wire inside a cable is missing",
        "poke_insulation": "the insulation of a cable is poked or pierced",
    },
    "capsule": {
        "crack": "a crack in the capsule shell",
        "faulty_imprint": "the printed text on the capsule is faulty or missing",
        "poke": "a small poke hole in the capsule",
        "scratch": "a scratch on the capsule surface",
        "squeeze": "the capsule is squeezed or deformed",
    },
    "carpet": {
        "color": "a stain or discolored spot",
        "cut": "a cut in the carpet",
        "hole": "a hole in the carpet",
        "metal_contamination": "a piece of metal lying on the carpet",
        "thread": "a loose thread lying on the carpet",
    },
    "grid": {
        "bent": "part of the grid is bent",
        "broken": "part of the grid is broken",
        "glue": "a glue drop on the grid",
        "metal_contamination": "a piece of metal on the grid",
        "thread": "a thread caught on the grid",
    },
    "hazelnut": {
        "crack": "a crack in the shell",
        "cut": "a cut in the shell",
        "hole": "a hole in the shell",
        "print": "printed marks or text on the shell",
    },
    "leather": {
        "color": "a discolored spot",
        "cut": "a cut in the leather",
        "fold": "a fold or crease in the leather",
        "glue": "a glue stain on the leather",
        "poke": "a small poke hole in the leather",
    },
    "metal_nut": {
        "bent": "the nut is bent",
        "color": "a discolored or painted spot on the nut",
        "flip": "the nut is flipped upside down",
        "scratch": "a scratch on the nut",
    },
    "pill": {
        "color": "a spot of different color on the pill",
        "contamination": "foreign material on the pill",
        "crack": "a crack in the pill",
        "faulty_imprint": "the imprint on the pill is faulty",
        "pill_type": "the pill is of the wrong type (different speckle pattern)",
        "scratch": "a scratch on the pill",
    },
    "screw": {
        "manipulated_front": "the tip of the screw is damaged",
        "scratch_head": "a scratch on the screw head",
        "scratch_neck": "a scratch on the screw neck (just below the head)",
        "thread_side": "the thread is damaged on the side",
        "thread_top": "the thread is damaged near the top",
    },
    "tile": {
        "crack": "a crack in the tile",
        "glue_strip": "a strip of glue on the tile",
        "gray_stroke": "a gray stroke or mark on the tile",
        "oil": "an oil stain on the tile",
        "rough": "a rough, worn area of the tile surface",
    },
    "transistor": {
        "bent_lead": "a lead (leg) of the transistor is bent",
        "cut_lead": "a lead (leg) of the transistor is cut short",
        "damaged_case": "the transistor body is damaged",
        "misplaced": "the transistor is misplaced or missing",
    },
    "wood": {
        "color": "a discolored spot",
        "hole": "a hole in the wood",
        "liquid": "a liquid stain on the wood",
        "scratch": "a scratch on the wood",
    },
    "zipper": {
        "broken_teeth": "some zipper teeth are broken",
        "fabric_border": "the fabric at the border of the zipper is damaged",
        "fabric_interior": "the fabric next to the teeth is damaged",
        "rough": "the zipper teeth look rough or frayed",
        "split_teeth": "the zipper teeth are split apart",
        "squeezed_teeth": "some zipper teeth are squeezed together",
    },
}
CATEGORIES = list(DEFECTS)
CONDITIONS = ["A", "B", "C", "D"]
CROP_FRAC = 0.4  # 확대 이미지 한 변 = 원본 짧은 변의 40%

FIELDS = ["category", "defect_type", "image", "condition", "pred_type", "correct", "n_options",
          "p_true", "patchcore_detected", "peak_in_mask"]


# ---------------------------------------------------------------- 데이터
def defect_images(category: str) -> list[tuple[str, Path, Path]]:
    """(결함 유형, 이미지 경로, 마스크 경로). 이름순 정렬로 항상 같은 순서."""
    out = []
    for t in sorted(DEFECTS[category]):
        for p in sorted((DATA_ROOT / category / "test" / t).glob("*.png")):
            out.append((t, p, DATA_ROOT / category / "ground_truth" / t / f"{p.stem}_mask.png"))
    return out


def normal_reference(category: str) -> Path:
    return sorted((DATA_ROOT / category / "train" / "good").glob("*.png"))[0]


def square_crop(img: Image.Image, cx: float, cy: float, side: float) -> Image.Image:
    w, h = img.size
    side = min(side, w, h)
    x0 = min(max(cx - side / 2, 0), w - side)
    y0 = min(max(cy - side / 2, 0), h - side)
    return img.crop((round(x0), round(y0), round(x0 + side), round(y0 + side)))


def mask_box(mask_path: Path) -> tuple[float, float, float] | None:
    """정답 마스크의 (중심 x, 중심 y, 한 변). 결함 bbox에 여유 50%를 주고, 최소 CROP_FRAC/2."""
    m = np.array(Image.open(mask_path).convert("L")) > 0
    if not m.any():
        return None
    ys, xs = np.nonzero(m)
    h, w = m.shape
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.5
    side = max(side, CROP_FRAC / 2 * min(h, w))
    return (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, side


def peak_to_original(r: int, c: int, w: int, h: int) -> tuple[float, float]:
    """224 이상 지도의 (행, 열) → 원본 이미지 좌표. 256으로 줄인 뒤 가운데 224를 잘랐으므로 +16 후 비율 복원."""
    return (c + OFFSET + 0.5) * w / SIZE, (r + OFFSET + 0.5) * h / SIZE


# ---------------------------------------------------------------- 1단계: PatchCore 최댓값 위치
def compute_peaks(categories: list[str], coreset: float, num_workers: int) -> dict:
    import torch
    import torchvision.transforms.v2.functional as TF
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from lightning.pytorch import seed_everything
    from torchvision.io import read_image

    from sfv.patchcore_paper import PaperPatchcore

    peaks = json.loads(PEAKS_PATH.read_text(encoding="utf-8")) if PEAKS_PATH.exists() else {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for cat in categories:
        if cat in peaks:
            print(f"[{cat}] 최댓값 위치 캐시 있음 → 건너뜀")
            continue
        seed_everything(0, workers=True)
        dm = MVTecAD(root=DATA_ROOT, category=cat, train_batch_size=16, eval_batch_size=16,
                     num_workers=num_workers, val_split_mode="from_test", val_split_ratio=0.5, seed=42)
        model = PaperPatchcore(coreset_sampling_ratio=coreset, visualizer=False, evaluator=False)
        engine = Engine(default_root_dir=RESULTS_DIR / "vlm_patchcore", logger=False, enable_progress_bar=False)
        t0 = time.perf_counter()
        engine.fit(model=model, datamodule=dm)  # 학습 + 검증 절반으로 임계값
        model = model.to(device).eval()
        thr = float(model.post_processor.image_threshold)
        entries = {}
        with torch.no_grad():
            for t, p, mpath in defect_images(cat):
                img = read_image(str(p)).float() / 255.0
                if img.shape[0] == 1:
                    img = img.repeat(3, 1, 1)
                h, w = img.shape[-2:]
                x = TF.resize(img[:3], [SIZE, SIZE], antialias=True)
                out = model(x.unsqueeze(0).to(device))
                amap = out.anomaly_map.reshape(CROP, CROP).cpu()
                r, c = divmod(int(amap.argmax()), CROP)
                px, py = peak_to_original(r, c, w, h)
                m = np.array(Image.open(mpath).convert("L")) > 0 if mpath.exists() else None
                hit = bool(m[min(int(py), h - 1), min(int(px), w - 1)]) if m is not None else None
                entries[str(p.relative_to(DATA_ROOT)).replace("\\", "/")] = {
                    "x": round(px, 1), "y": round(py, 1), "score": round(float(out.pred_score.flatten()[0]), 4),
                    "detected": bool(float(out.pred_score.flatten()[0]) >= thr), "peak_in_mask": hit,
                }
        peaks[cat] = {"threshold": round(thr, 4), "images": entries}
        PEAKS_PATH.write_text(json.dumps(peaks, indent=1), encoding="utf-8")
        hits = [e["peak_in_mask"] for e in entries.values() if e["peak_in_mask"] is not None]
        print(f"[{cat}] {time.perf_counter() - t0:.0f}s, 결함 {len(entries)}장, "
              f"최댓값이 마스크 안 {sum(hits)}/{len(hits)}")
        del model, engine, dm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return peaks


# ---------------------------------------------------------------- 2단계: VLM 평가
def build_prompt(category: str, condition: str, options: list[str]) -> str:
    obj = category.replace("_", " ")
    if condition == "A":
        head = f"This is an image of a {obj} from a factory inspection line. It has exactly one type of defect."
    elif condition in ("B", "C"):
        head = (f"Image 1 is a {obj} from a factory inspection line. Image 2 is a zoomed-in view of the "
                "region where the defect is located. The product has exactly one type of defect.")
    else:  # D
        head = (f"Image 1 is a defect-free reference {obj}. Image 2 is a {obj} from the inspection line that "
                "has exactly one type of defect. Image 3 is a zoomed-in view of the region where the defect is "
                "likely located. Compare Image 2 with the reference.")
    lines = [head, "Which defect does it have?"]
    lines += [f"{chr(65 + i)}. {o}" for i, o in enumerate(options)]
    lines.append("Answer with the letter only.")
    return "\n".join(lines)


def make_images(condition, full, crop_pc, crop_gt, ref):
    if condition == "A":
        return [full]
    if condition == "B":
        return [full, crop_pc]
    if condition == "C":
        return [full, crop_gt]
    return [ref, full, crop_pc]


def summarize(rows: list[dict]) -> None:
    print("\n=== 결함 유형 정확도 (random = 무작위로 찍을 때 기대 정확도) ===")
    cats = sorted({r["category"] for r in rows})
    header = f"{'category':<12}" + "".join(f"{c:>8}" for c in CONDITIONS) + f"{'random':>8}{'n':>5}"
    print(header)
    for cat in cats + ["ALL"]:
        sel = [r for r in rows if cat == "ALL" or r["category"] == cat]
        line = f"{cat:<12}"
        for c in CONDITIONS:
            s = [int(r["correct"]) for r in sel if r["condition"] == c]
            line += f"{(sum(s) / len(s)) if s else float('nan'):>8.3f}"
        a = [r for r in sel if r["condition"] == sel[0]["condition"]]
        line += f"{np.mean([1 / int(r['n_options']) for r in a]):>8.3f}{len(a):>5}"
        print(line)


def run_vlm(categories, peaks, args) -> None:
    from sfv.vlm import QwenVL

    done = set()
    rows: list[dict] = []
    if OUT_PATH.exists():
        with OUT_PATH.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        done = {(r["image"], r["condition"]) for r in rows}
        print(f"기존 결과 {len(rows)}행 → 이어서 진행")
    new_file = not OUT_PATH.exists()
    f = OUT_PATH.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    vlm = QwenVL(args.model, quant=args.quant, max_side=args.max_side)
    desc_rows = []
    t0, n_calls = time.perf_counter(), 0
    for cat in categories:
        types = sorted(DEFECTS[cat])
        ref = Image.open(normal_reference(cat)).convert("RGB")
        items = defect_images(cat)
        if args.limit_per_type:
            by_t: dict[str, list] = {}
            for it in items:
                by_t.setdefault(it[0], []).append(it)
            items = [it for t in types for it in by_t.get(t, [])[: args.limit_per_type]]
        for idx, (t, p, mpath) in enumerate(items):
            key = str(p.relative_to(DATA_ROOT)).replace("\\", "/")
            pk = peaks[cat]["images"][key]
            full = Image.open(p).convert("RGB")
            w, h = full.size
            crop_pc = square_crop(full, pk["x"], pk["y"], CROP_FRAC * min(w, h))
            box = mask_box(mpath) if mpath.exists() else None
            crop_gt = square_crop(full, *box) if box else crop_pc
            rng = random.Random(f"{key}")  # 이미지마다 고정된 보기 순서 (조건끼리는 같은 순서)
            order = types[:]
            rng.shuffle(order)
            options = [DEFECTS[cat][o] for o in order]
            for cond in args.conditions:
                if (key, cond) in done:
                    continue
                ans = vlm.choose(make_images(cond, full, crop_pc, crop_gt, ref),
                                 build_prompt(cat, cond, options), len(options))
                n_calls += 1
                row = {"category": cat, "defect_type": t, "image": key, "condition": cond,
                       "pred_type": order[ans.index], "correct": int(order[ans.index] == t),
                       "n_options": len(options), "p_true": ans.probs[order.index(t)],
                       "patchcore_detected": int(pk["detected"]), "peak_in_mask": pk["peak_in_mask"]}
                writer.writerow(row)
                rows.append({k: str(v) for k, v in row.items()})
            f.flush()
            if idx < args.describe:
                text = vlm.describe(
                    [full, crop_pc],
                    f"Image 1 is a {cat.replace('_', ' ')} from an inspection line; Image 2 zooms into the "
                    "suspicious region. Describe the defect in one or two sentences: what it is, where it is, "
                    "and how severe it looks.")
                desc_rows.append({"category": cat, "defect_type": t, "image": key, "description": text})
        el = time.perf_counter() - t0
        print(f"[{cat}] 완료 — VLM 호출 {n_calls}회, 경과 {el / 60:.1f}분"
              + (f" ({el / n_calls:.2f}s/회)" if n_calls else ""))
    f.close()
    if desc_rows:
        with DESC_PATH.open("w", newline="", encoding="utf-8-sig") as g:
            dw = csv.DictWriter(g, fieldnames=list(desc_rows[0]))
            dw.writeheader()
            dw.writerows(desc_rows)
        print(f"자유 서술 {len(desc_rows)}건 → {DESC_PATH}")
    summarize([r for r in rows if r["category"] in categories])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "bf16", "fp16"])
    ap.add_argument("--max-side", type=int, default=448, help="VLM에 넣는 이미지의 긴 변 최대 길이(px)")
    ap.add_argument("--limit-per-type", type=int, default=0, help="유형별 최대 이미지 수 (0=전부). 빠른 점검용")
    ap.add_argument("--describe", type=int, default=0, help="카테고리별 앞 N장에 자유 서술 설명도 생성")
    ap.add_argument("--coreset", type=float, default=0.1)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--peaks-only", action="store_true", help="1단계(PatchCore 위치)만 실행")
    ap.add_argument("--summary-only", action="store_true", help="저장된 CSV로 표만 다시 출력")
    args = ap.parse_args()
    bad = [c for c in args.categories if c not in DEFECTS]
    if bad:
        ap.error(f"지원하지 않는 카테고리: {bad} (toothbrush는 결함 유형이 1개라 제외)")
    RESULTS_DIR.mkdir(exist_ok=True)

    if args.summary_only:
        with OUT_PATH.open(encoding="utf-8") as f:
            summarize([r for r in csv.DictReader(f) if r["category"] in args.categories])
        return
    peaks = compute_peaks(args.categories, args.coreset, args.num_workers)
    if args.peaks_only:
        return
    try:  # PatchCore가 쓰던 GPU 메모리를 VLM 전에 비운다
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    run_vlm(args.categories, peaks, args)


if __name__ == "__main__":
    main()
