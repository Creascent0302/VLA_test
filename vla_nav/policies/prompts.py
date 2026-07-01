"""
Prompt templates for VLM-based navigation.

Two strategies:
  CONCISE   — minimal tokens, fast inference, good for small models.
  COT       — chain-of-thought reasoning, better accuracy at the cost of speed.

The VLMnav insight: framing navigation as "answer a question about this image"
is more reliable than asking the VLM to generate raw action tokens.
"""

ACTION_LEGEND = """\
Available actions:
  FORWARD    — move 0.25 m straight ahead
  TURN_LEFT  — rotate 30° to the left (no translation)
  TURN_RIGHT — rotate 30° to the right (no translation)
  STOP       — declare arrival (only if the target is visible AND within ~1 m)"""


def build_concise_prompt(goal: str, history: list[str]) -> str:
    """
    Minimal-token prompt. Best for 3B-7B models or when inference speed matters.
    Target: ≤ 10 new tokens in the response.
    """
    hist_str = ""
    if history:
        hist_str = f"\nRecent actions: {', '.join(history[-6:])}"

    return (
        f"You are an indoor navigation robot.\n"
        f"GOAL: {goal}\n"
        f"{hist_str}\n\n"
        f"Look at the camera image carefully.\n"
        f"IMPORTANT: Only choose STOP if the {goal.replace('find the ', '')} "
        f"is CLEARLY VISIBLE and within 1 metre in the image. "
        f"If you do NOT see it, explore by moving FORWARD, TURN_LEFT, or TURN_RIGHT.\n"
        f"Reply with ONE word: FORWARD, TURN_LEFT, TURN_RIGHT, or STOP."
    )


def build_cot_prompt(goal: str, history: list[str]) -> str:
    """
    Chain-of-thought prompt. Better success rate, ~3× more output tokens.
    Use for Qwen2.5-VL-7B+ where latency is acceptable.
    """
    hist_str = ""
    if history:
        hist_str = (
            f"\nYour recent action history (oldest→newest): {', '.join(history[-8:])}\n"
            f"If you have been turning the same direction many times in a row, "
            f"consider switching direction or going forward."
        )

    obj_name = goal.replace("find the ", "")
    stop_cue = (
        f"CRITICAL: Use STOP ONLY if the {obj_name} is clearly visible AND within ~1 metre. "
        f"If you cannot see the {obj_name}, you MUST explore (FORWARD / TURN_LEFT / TURN_RIGHT). "
        f"Do NOT stop just because you are uncertain."
    )

    return (
        f"You are an indoor navigation robot with a front-facing camera.\n"
        f"GOAL: {goal}\n"
        f"{ACTION_LEGEND}\n"
        f"{stop_cue}\n"
        f"{hist_str}\n\n"
        f"Looking at the current camera image:\n"
        f"Step 1 — Describe briefly what you see (1 sentence).\n"
        f"Step 2 — Is the {obj_name} visible AND within 1 m? "
        f"Answer YES or NO. If YES → STOP. If NO → continue exploring.\n"
        f"Step 3 — Which direction looks most promising? "
        f"Is there open space ahead (FORWARD), a turn needed (LEFT/RIGHT)?\n"
        f"Final answer — the action name on its own line: "
        f"FORWARD, TURN_LEFT, TURN_RIGHT, or STOP."
    )


def build_planner_prompt(
    goal: str,
    candidate_labels: list[str],
    spatial_summary: str,
    history: list[str],
) -> str:
    """
    Hierarchical planner prompt (Pillars 1+2+4). The image is annotated with numbered
    candidate moves (set-of-marks); the VLM picks ONE number, or STOP. The spatial map
    summary gives it the context a single frame lacks.
    """
    obj = goal.replace("find the ", "")
    hist = f"\nRecent moves: {', '.join(history[-6:])}" if history else ""
    menu = "\n".join(f"  {lbl}" for lbl in candidate_labels)
    return (
        f"You are an indoor robot looking for: {goal}.\n"
        f"The camera image is annotated with NUMBERED candidate moves (arrows).\n"
        f"{spatial_summary}{hist}\n\n"
        f"Candidate moves:\n{menu}\n"
        f"  STOP — only if the {obj} is clearly visible AND right in front, within ~1 m.\n\n"
        f"Reason in ONE sentence about which move best makes progress toward the {obj} "
        f"(prefer unexplored directions; avoid revisiting). Then answer on the final line "
        f"EXACTLY as:\n"
        f"ACTION: <number or STOP>\n"
        f"CONFIDENCE: <0.0-1.0>"
    )


def build_visual_overlay_prompt(goal: str, history: list[str]) -> str:
    """
    Prompt for use with visual arrow overlay on the image.
    The image has arrows labeled ↑1 (forward), ←2 (left), →3 (right) drawn on it.
    """
    hist_str = ""
    if history:
        hist_str = f"\nRecent actions: {', '.join(history[-5:])}"
    return (
        f"Navigate to: {goal}\n"
        f"The image shows your current camera view with labeled action arrows.\n"
        f"Arrow ↑1 = FORWARD, ←2 = TURN_LEFT, →3 = TURN_RIGHT\n"
        f"(Choose STOP only when the goal object is visible and very close)\n"
        f"{hist_str}\n\n"
        f"Which numbered action should you take? Reply: 1, 2, 3, or STOP."
    )
