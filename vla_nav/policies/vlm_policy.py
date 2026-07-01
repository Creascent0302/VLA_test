"""
VLM-based navigation policy using Qwen2.5-VL.

Architecture:
  - Qwen2.5-VL-7B runs asynchronously on a dedicated GPU (default: cuda:0)
  - Per-episode episodic memory (rolling window of action history)
  - Optional visual arrow overlay on the input image
  - Chain-of-thought or concise prompting, configurable

Usage:
    policy = VLMPolicy(
        model_path="/home/liuzonghao/pretrained_models/Qwen2.5-VL-7B-Instruct",
        prompt_style="cot",           # "concise" | "cot" | "visual"
        use_arrow_overlay=True,
        device="cuda:0",
    )
    obs = env.reset()
    policy.reset()
    while not done:
        action = policy.act(obs)
        obs, reward, done, info = env.step(action)
"""

from __future__ import annotations
import time
import logging
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Optional

from .base_policy import BasePolicy
from .prompts import build_concise_prompt, build_cot_prompt, build_visual_overlay_prompt
from ..envs.base_env import Observation, NavAction
from ..models.qwen_vl import QwenVL

logger = logging.getLogger(__name__)


class VLMPolicy(BasePolicy):

    def __init__(
        self,
        model_path: str,
        prompt_style: str = "cot",           # "concise" | "cot" | "visual"
        use_arrow_overlay: bool = True,
        device: str = "cuda:0",
        max_new_tokens: int = 64,            # enough for CoT; 8 suffices for concise
        history_len: int = 8,                # number of past actions to include in prompt
        image_size: tuple[int, int] = (480, 480),  # resize input to this (H, W)
        attn_implementation: str = "sdpa",   # "sdpa" works on RTX 5090; flash_attention_2 needs recompile for CC 12.0
    ):
        self._prompt_style = prompt_style
        self._use_arrow_overlay = use_arrow_overlay
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._history_len = history_len
        self._image_size = image_size

        self._action_history: list[str] = []

        # Shared Qwen2.5-VL backend (same loader/inference path as VLMPlannerPolicy).
        self._vlm = QwenVL(
            model_path,
            device=device,
            attn_implementation=attn_implementation,
            default_max_new_tokens=max_new_tokens,
        )

    # ------------------------------------------------------------------
    def reset(self):
        self._action_history = []

    def act(self, obs: Observation) -> NavAction:
        t0 = time.time()
        pil_img = self._prepare_image(obs.rgb)
        prompt = self._build_prompt(obs.goal_text)

        raw = self._vlm.generate([pil_img], prompt, max_new_tokens=self._max_new_tokens)
        # Digits (1/2/3/0) are only meaningful for the arrow-overlay prompt; enabling
        # them elsewhere causes false matches on stray numbers in CoT text.
        allow_digits = (self._prompt_style == "visual")
        parsed = NavAction.parse(raw, allow_digits=allow_digits)
        if parsed is None:
            logger.warning("Step %d | unparseable VLM output %r — defaulting to FORWARD",
                           obs.step, raw[:120])
            action = NavAction.FORWARD
        else:
            action = parsed

        self._action_history.append(action.to_text())
        if len(self._action_history) > self._history_len:
            self._action_history.pop(0)

        elapsed = time.time() - t0
        logger.debug("Step %d | goal: %s | raw: %r | action: %s | %.2fs",
                     obs.step, obs.goal_text, raw[:80], action.name, elapsed)
        return action

    # ------------------------------------------------------------------
    def _prepare_image(self, rgb: np.ndarray) -> Image.Image:
        h, w = self._image_size
        img = Image.fromarray(rgb).resize((w, h), Image.BILINEAR)
        if self._use_arrow_overlay and self._prompt_style == "visual":
            img = _draw_action_arrows(img)
        return img

    def _build_prompt(self, goal: str) -> str:
        hist = self._action_history
        if self._prompt_style == "concise":
            return build_concise_prompt(goal, hist)
        elif self._prompt_style == "visual":
            return build_visual_overlay_prompt(goal, hist)
        else:
            return build_cot_prompt(goal, hist)


# ---------------------------------------------------------------------------
# Visual arrow overlay (VLMnav-style)
# ---------------------------------------------------------------------------

def _draw_action_arrows(img: Image.Image) -> Image.Image:
    """
    Overlay three directional arrows on the image so the VLM can refer
    to numbered actions without needing to remember the text legend.
    """
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except (IOError, OSError):
        font = ImageFont.load_default()

    # Arrow dimensions
    arrow_len = 40
    arrow_head = 12

    def draw_arrow(cx: int, cy: int, angle_rad: float, label: str):
        """Draw a filled arrow at (cx, cy) pointing in angle_rad direction."""
        ex = cx + int(math.cos(angle_rad) * arrow_len)
        ey = cy + int(math.sin(angle_rad) * arrow_len)
        draw.line([(cx, cy), (ex, ey)], fill=(255, 220, 0), width=4)
        # arrowhead
        for da in [-0.5, 0.5]:
            hx = ex - int(math.cos(angle_rad + da) * arrow_head)
            hy = ey - int(math.sin(angle_rad + da) * arrow_head)
            draw.line([(ex, ey), (hx, hy)], fill=(255, 220, 0), width=4)
        # label
        draw.text((ex + 4, ey - 10), label, fill=(255, 220, 0), font=font)

    # FORWARD — up arrow, bottom-centre
    draw_arrow(w // 2, h - 50, -math.pi / 2, "↑1")
    # TURN_LEFT — left arrow, middle-left
    draw_arrow(50, h // 2, math.pi, "←2")
    # TURN_RIGHT — right arrow, middle-right
    draw_arrow(w - 50, h // 2, 0, "→3")

    return img
