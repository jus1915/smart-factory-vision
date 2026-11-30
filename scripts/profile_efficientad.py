"""EfficientAD-S 학습 한 스텝이 어디서 시간을 쓰는지 나눠 잰다 (데이터 읽기 / GPU 계산 / Lightning 전체).

점검 실행에서 1,000 스텝이 약 5분(0.29 s/스텝)이 걸려, 70,000 스텝 × 15개 카테고리면 80시간이 넘는다.
GPU 계산만으로는 그렇게 느릴 이유가 없으므로 병목을 찾는다.
  1) 데이터만: MVTec 학습 이미지 + Imagenette 이미지를 읽고 256으로 바꾸는 시간
  2) 계산만: GPU에 올려 둔 같은 배치로 순전파·역전파·Adam 갱신
  3) Lightning 전체: 진행 표시줄 끔 / 켬 각각 (Windows 콘솔에서 진행 표시줄 갱신이 느릴 수 있음)
  4) 2)를 데이터 로더 작업자(num_workers) 수를 바꿔 Lightning 전체로 다시
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import torch
from lightning.pytorch import Callback, seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import eval_models as E  # noqa: E402


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StepTimer(Callback):
    def __init__(self, skip: int) -> None:
        self.skip, self.t0, self.n = skip, None, 0

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if trainer.global_step == self.skip:
            _sync()
            self.t0 = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.t0 is not None:
            self.n += 1

    def ms_per_step(self) -> float:
        _sync()
        return (time.perf_counter() - self.t0) / max(self.n, 1) * 1000


def lightning_run(category, steps, skip, progress, workers, fast_data=False):
    from anomalib.engine import Engine

    seed_everything(0, workers=True)
    dm, model, _ = E.build("efficientad_s", category, workers, steps, fast_data)
    timer = StepTimer(skip)
    engine = Engine(default_root_dir=E.RESULTS_DIR / "profile", logger=False, enable_progress_bar=progress,
                    max_steps=steps, max_epochs=-1, check_val_every_n_epoch=10**6, callbacks=[timer])
    engine.fit(model=model, datamodule=dm)
    return timer.ms_per_step()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--fast-only", action="store_true", help="데이터 단독·계산 단독 측정 후 개선된 로더만 Lightning으로 측정")
    ap.add_argument("--out", type=Path, default=E.RESULTS_DIR / "profile_efficientad.txt")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}

    # ---- 1) 데이터만
    dm, model, _ = E.build("efficientad_s", args.category, 0, args.steps, fast_data=False)
    dm.setup("fit")
    model.prepare_pretrained_model()
    model.prepare_imagenette_data((E.SIZE, E.SIZE))
    tf = model.pre_processor.transform
    loader = itertools.cycle(dm.train_dataloader())
    imnet = itertools.cycle(model.imagenet_loader)
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        b = next(loader)
        img = tf(b.image)
    res["data_mvtec_ms"] = (time.perf_counter() - t0) / n * 1000
    t0 = time.perf_counter()
    for _ in range(n):
        im = next(imnet)[0]
    res["data_imagenette_ms"] = (time.perf_counter() - t0) / n * 1000
    print(f"MVTec 원본 크기 {tuple(b.image.shape[-2:])}, Imagenette {tuple(im.shape[-2:])}")

    # ---- 2) 계산만
    model = model.to(dev)
    batches = [tf(next(loader).image) for _ in range(8)]
    model.model.mean_std.update(model.teacher_channel_mean_std(
        [type("B", (), {"image": x})() for x in batches]))
    opt = torch.optim.Adam(itertools.chain(model.model.student.parameters(), model.model.ae.parameters()),
                           lr=1e-4, weight_decay=1e-5)
    x, xi = img.to(dev), im.to(dev)
    model.model.train()
    for i in range(20 + n):
        if i == 20:
            _sync()
            t0 = time.perf_counter()
        loss = sum(model.model(batch=x, batch_imagenet=xi))
        opt.zero_grad()
        loss.backward()
        opt.step()
    _sync()
    res["compute_ms"] = (time.perf_counter() - t0) / n * 1000
    del model, dm
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ---- 3) 4) Lightning 전체
    skip = 50
    if not args.fast_only:
        res["lightning_no_bar_ms"] = lightning_run(args.category, args.steps, skip, False, 0)
        res["lightning_bar_ms"] = lightning_run(args.category, args.steps, skip, True, 0)
        res["lightning_no_bar_4workers_ms"] = lightning_run(args.category, args.steps, skip, False, 4)
    res["lightning_fast_data_ms"] = lightning_run(args.category, args.steps, skip, False, 0, fast_data=True)

    print("\n=== EfficientAD-S 한 스텝 시간 (ms) ===")
    for k, v in res.items():
        print(f"{k:<30}{v:8.1f}")
    best = min(v for k, v in res.items() if k.startswith("lightning"))
    lines = [f"{k:<30}{v:8.1f}" for k, v in res.items()]
    lines.append(f"가장 빠른 설정 기준 70,000 스텝 ≈ {best * 70000 / 3.6e6:.1f}시간 / 카테고리")
    print("\n".join(lines[-1:]))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
