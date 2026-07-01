"""
Phase 0 regression tests — no GPU / no Habitat required.

Covers the three bugs found in the SR=0 diagnosis:
  1. NavAction parser (CoT-robust, text-order, no false STOP)
  2. Physically-stuck detection (position-based, forward != stuck)
  3. Escape maneuver (committed turn+forward, NOT a LEFT/RIGHT ping-pong)

Run:  conda run -n qwen python -m pytest tests/test_phase0_fixes.py -q
  or: conda run -n qwen python tests/test_phase0_fixes.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from vla_nav.envs.base_env import NavAction, Observation
from vla_nav.memory.episodic import EpisodicMemory


# --------------------------------------------------------------------------
# 1. Parser
# --------------------------------------------------------------------------
def test_parser_cot_does_not_false_stop():
    # The classic failure: "STOP" mentioned in reasoning, real answer is FORWARD.
    txt = "I do not see the chair, so I should NOT stop. Final answer:\nFORWARD"
    assert NavAction.parse(txt) == NavAction.FORWARD


def test_parser_last_line_wins():
    txt = "Step 1: open space ahead.\nStep 2: not visible.\nFinal answer: TURN_LEFT"
    assert NavAction.parse(txt) == NavAction.TURN_LEFT


def test_parser_real_stop():
    txt = "The chair is right in front of me and within 1 metre.\nSTOP"
    assert NavAction.parse(txt) == NavAction.STOP


def test_parser_bare_words():
    assert NavAction.parse("turn right") == NavAction.TURN_RIGHT
    assert NavAction.parse("LEFT") == NavAction.TURN_LEFT


def test_parser_digits_only_when_allowed():
    # Without allow_digits, a lone "1" must NOT be read as FORWARD.
    assert NavAction.parse("1") is None
    assert NavAction.parse("1", allow_digits=True) == NavAction.FORWARD
    assert NavAction.parse("answer: 3", allow_digits=True) == NavAction.TURN_RIGHT


def test_parser_no_match_returns_none_but_from_text_defaults():
    assert NavAction.parse("the weather is nice") is None
    assert NavAction.from_text("the weather is nice") == NavAction.FORWARD


# --------------------------------------------------------------------------
# 2. Stuck detection
# --------------------------------------------------------------------------
def _obs(pos, step):
    return Observation(rgb=np.zeros((4, 4, 3), np.uint8), goal_text="find the chair",
                       step=step, position=np.array(pos, float))


def test_forward_progress_is_not_stuck():
    m = EpisodicMemory(max_frames=30)
    for i in range(10):
        m.add(_obs([i * 0.25, 0, 0], i), NavAction.FORWARD)   # moving down a corridor
    assert not m.is_physically_stuck()
    assert not m.is_stuck(8)   # repeated FORWARD must NOT count as stuck


def test_spinning_in_place_is_stuck():
    m = EpisodicMemory(max_frames=30)
    for i in range(10):
        m.add(_obs([0.0, 0, 0], i), NavAction.TURN_LEFT)      # never moves
    assert m.is_physically_stuck()
    assert m.is_stuck(8)       # repeated rotation IS stuck


# --------------------------------------------------------------------------
# 3. Escape maneuver (runner logic, with a dummy policy/env-free harness)
# --------------------------------------------------------------------------
def test_escape_is_committed_not_pingpong():
    from vla_nav.eval.runner import EpisodeRunner

    class _StuckPolicy:
        def reset(self): pass
        def act(self, obs): return NavAction.FORWARD

    # Build a runner without touching env; we only exercise the escape method.
    runner = EpisodeRunner.__new__(EpisodeRunner)
    runner._policy = _StuckPolicy()
    runner._memory = EpisodicMemory(max_frames=30)
    runner._stuck_window = 8
    runner._escape_queue = []
    runner._escape_dir = NavAction.TURN_LEFT
    runner._consecutive_escapes = 0

    # Feed it a spinning-in-place history so stuck triggers.
    for i in range(8):
        runner._memory.add(_obs([0.0, 0, 0], i), NavAction.TURN_LEFT)

    actions = [runner._get_action_with_unstuck(_obs([0.0, 0, 0], 8 + i)) for i in range(6)]
    # First escape = 3 turns (2 + 1) then forwards — a committed maneuver.
    assert actions[:3] == [NavAction.TURN_LEFT] * 3, actions
    assert NavAction.FORWARD in actions[3:], actions
    # It must NOT be the old alternating ping-pong.
    assert actions != [NavAction.TURN_LEFT, NavAction.TURN_RIGHT] * 3, actions


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception:
            print(f"  FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
