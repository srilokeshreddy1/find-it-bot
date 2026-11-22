"""Local vision-language model (Qwen2.5-VL by default): room captions, query reasoning, verification.

4-bit (bitsandbytes NF4) brings Qwen2.5-VL-3B from ~7 GB to ~3 GB of GPU memory, so it fits next to
Isaac Sim (~5.3 GB) and perception (~3.7 GB) on a 16 GB GPU (measured, Day 6).
"""

from __future__ import annotations

import time

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


class VLM:
    def __init__(self, model_id: str = DEFAULT_MODEL, four_bit: bool = False, device: str = "cuda"):
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as Auto
        except ImportError:                                  # older transformers
            from transformers import Qwen2_5_VLForConditionalGeneration as Auto
        self.torch, self.device, self.model_id, self.four_bit = torch, device, model_id, four_bit
        t = time.perf_counter()
        self.proc = AutoProcessor.from_pretrained(model_id)
        kw = {"device_map": device}
        if four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        try:                                                 # transformers >= 4.56 calls it dtype
            self.model = Auto.from_pretrained(model_id, dtype=torch.bfloat16, **kw).eval()
        except TypeError:
            self.model = Auto.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw).eval()
        self.load_s = time.perf_counter() - t

    def ask(self, images, prompt: str, max_new_tokens: int = 120) -> str:
        """images: list of PIL images (may be empty for a text-only question)."""
        content = [*({"type": "image"} for _ in images), {"type": "text", "text": prompt}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        kw = {"images": list(images)} if images else {}
        inputs = self.proc(text=[text], return_tensors="pt", **kw).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def gpu_gib(self) -> float:
        return self.torch.cuda.max_memory_allocated() / 2 ** 30
