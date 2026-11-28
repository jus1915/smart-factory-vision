"""VLM 래퍼 — Qwen3-VL-Instruct로 결함 유형 객관식 판정과 자유 서술 설명.

판정 방식: 답을 생성(generate)해서 글자를 파싱하지 않고, 프롬프트 직후 첫 토큰 위치의
로짓에서 보기 글자(A, B, C, ...) 토큰끼리만 비교해 가장 큰 것을 답으로 본다.
→ 파싱 실패가 없고, 같은 입력이면 항상 같은 답(결정적)이며, 보기별 확률도 남길 수 있다.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
LETTERS = "ABCDEFGHIJ"


def fit_image(img: Image.Image, max_side: int) -> Image.Image:
    """긴 변을 max_side 이하로 줄인다(비율 유지). 비전 토큰 수 = VRAM·속도를 좌우."""
    img = img.convert("RGB")
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((max(28, round(w * s)), max(28, round(h * s))), Image.BICUBIC)
    return img


@dataclass
class MCAnswer:
    index: int            # 고른 보기 번호 (0부터)
    probs: list[float]    # 보기 글자들 사이에서 softmax 한 확률


class QwenVL:
    def __init__(self, model_id: str = DEFAULT_MODEL, quant: str = "4bit", max_side: int = 448):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        kwargs: dict = {"device_map": "auto"}
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
            )
        elif quant == "8bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quant in ("bf16", "fp16"):
            kwargs["dtype"] = torch.bfloat16 if quant == "bf16" else torch.float16
        else:
            raise ValueError(f"알 수 없는 quant: {quant}")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.max_side = max_side
        tok = self.processor.tokenizer
        self.letter_ids = []
        for ch in LETTERS:
            ids = tok.encode(ch, add_special_tokens=False)
            assert len(ids) == 1, f"보기 글자 {ch!r}가 토큰 1개가 아님: {ids}"
            self.letter_ids.append(ids[0])

    def _inputs(self, images: list[Image.Image], text: str):
        content = [{"type": "image", "image": fit_image(im, self.max_side)} for im in images]
        content.append({"type": "text", "text": text})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        return inputs.to(self.model.device)

    @torch.no_grad()
    def choose(self, images: list[Image.Image], text: str, n_options: int) -> MCAnswer:
        inputs = self._inputs(images, text)
        logits = self.model(**inputs).logits[0, -1]
        sel = logits[self.letter_ids[:n_options]].float()
        probs = torch.softmax(sel, dim=0)
        return MCAnswer(index=int(probs.argmax()), probs=[round(float(p), 4) for p in probs])

    @torch.no_grad()
    def describe(self, images: list[Image.Image], text: str, max_new_tokens: int = 160) -> str:
        inputs = self._inputs(images, text)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()
