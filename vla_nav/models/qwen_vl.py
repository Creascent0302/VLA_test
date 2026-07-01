"""
Qwen2.5-VL backend: load once, run (multi-)image + text -> text.

Shared by the reactive VLMPolicy and the hierarchical VLMPlannerPolicy so the 7B
weights are loaded once and the inference path lives in one place.

Note (RTX 5090 / sm_120): use attn_implementation="sdpa". flash_attention_2 needs a
recompile for compute capability 12.0 and will otherwise fail to load.
"""

from __future__ import annotations
import time
import logging
from typing import List, Union
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class QwenVL:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        attn_implementation: str = "sdpa",
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1280 * 28 * 28,
        default_max_new_tokens: int = 192,
    ):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        self._torch = torch
        self._device = device
        self._default_max_new_tokens = default_max_new_tokens

        logger.info("Loading Qwen2.5-VL from %s ...", model_path)
        t0 = time.time()
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            device_map=device,
        )
        self._model.eval()
        self._processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=min_pixels, max_pixels=max_pixels
        )
        logger.info("Qwen2.5-VL loaded in %.1fs", time.time() - t0)

    # ------------------------------------------------------------------
    def generate(
        self,
        images: Union[Image.Image, np.ndarray, List[Union[Image.Image, np.ndarray]]],
        prompt: str,
        max_new_tokens: int = None,
    ) -> str:
        """Run one turn with one or more images + a text prompt; return decoded text."""
        from qwen_vl_utils import process_vision_info
        torch = self._torch

        if not isinstance(images, list):
            images = [images]
        pil_images = [im if isinstance(im, Image.Image) else Image.fromarray(im) for im in images]

        content = [{"type": "image", "image": im} for im in pil_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs,
            return_tensors="pt", padding=True,
        ).to(self._device)

        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self._default_max_new_tokens,
                do_sample=False, temperature=None, top_p=None,   # greedy = reproducible
            )
        generated = out_ids[:, inputs["input_ids"].shape[1]:]
        return self._processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]
