"""
Phase 2 architecture tests — no GPU / no Habitat / no model downloads.

Exercises the v2 modules with perception disabled and a stubbed VLM:
  - control.macro.expand_subgoal
  - mapping.SpatialMemory
  - perception.Traversability (prior + metric-depth paths)
  - policies.VLMPlannerPolicy choice parsing, candidate generation, act() flow

Run:  conda run -n qwen python tests/test_phase2_arch.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from vla_nav.envs.base_env import NavAction, Observation, Subgoal
from vla_nav.control.macro import expand_subgoal
from vla_nav.mapping.spatial_memory import SpatialMemory
from vla_nav.perception.traversability import Traversability
from vla_nav.policies.vlm_planner import VLMPlannerPolicy


def _obs(pos=(0, 0, 0), heading=0.0, step=0, depth=None, goal="find the chair"):
    return Observation(rgb=np.full((120, 160, 3), 128, np.uint8), goal_text=goal,
                       step=step, position=np.array(pos, float), heading=heading, depth=depth)


# --------------------------------------------------------------------------
# macro expander
# --------------------------------------------------------------------------
def test_expand_turn_then_forward():
    sg = Subgoal(turn_deg=-60, forward_m=0.5)        # -60 -> turn RIGHT twice (30deg each)
    a = expand_subgoal(sg, turn_angle_deg=30, step_size_m=0.25)
    assert a == [NavAction.TURN_RIGHT, NavAction.TURN_RIGHT, NavAction.FORWARD, NavAction.FORWARD], a


def test_expand_left_sign():
    a = expand_subgoal(Subgoal(turn_deg=30, forward_m=0.0), 30, 0.25)
    assert a == [NavAction.TURN_LEFT], a


def test_expand_stop_and_cap():
    assert expand_subgoal(Subgoal(stop=True), 30, 0.25) == [NavAction.STOP]
    capped = expand_subgoal(Subgoal(forward_m=100), 30, 0.25, max_forward_steps=6)
    assert capped == [NavAction.FORWARD] * 6, capped
    assert expand_subgoal(Subgoal(), 30, 0.25) == [NavAction.FORWARD]   # never empty


# --------------------------------------------------------------------------
# spatial memory
# --------------------------------------------------------------------------
def test_map_tracks_visits_and_frontiers():
    m = SpatialMemory(cell_size=0.25, fov_deg=79)
    clr = np.array([0.2, 0.5, 1.0, 0.5, 0.2])         # clear ahead, blocked sides
    m.update(_obs(pos=(0, 0, 0), heading=0.0), clr)
    m.update(_obs(pos=(0, 0, 0), heading=0.0), clr)   # same spot twice
    assert m.visit_count_here() == 2
    assert len(m.frontiers()) > 0
    s = m.text_summary(_obs(pos=(0, 0, 0), heading=0.0))
    assert "explored" in s.lower() and "2 times" in s


def test_map_relative_direction():
    m = SpatialMemory(cell_size=0.25, fov_deg=79)
    # heading 0 => forward is +x. A point at +x should bucket "front".
    m.update(_obs(pos=(0, 0, 0), heading=0.0), np.array([1.0] * 5))
    b = m._relative_bucket(np.array([2.0, 0.0]), np.array([0.0, 0.0]))
    assert b == "front", b


# --------------------------------------------------------------------------
# traversability
# --------------------------------------------------------------------------
def test_clearance_prior_when_no_depth():
    t = Traversability(depth=None)
    clr = t.region_clearance(_obs(), n_bins=5)
    assert clr.shape == (5,) and clr.max() <= 1.0 and clr.min() >= 0.0
    assert t.center_proximity(_obs()) is None        # no depth -> None


def test_clearance_from_metric_depth():
    t = Traversability(depth=None, max_range_m=5.0)
    depth = np.full((120, 160), 5.0, np.float32)      # far everywhere -> very clear
    depth[:, 70:90] = 0.3                             # a near obstacle dead centre
    clr = t.region_clearance(_obs(depth=depth), n_bins=5)
    assert clr[2] < clr[0] and clr[2] < clr[4], clr   # centre least clear
    assert t.center_proximity(_obs(depth=depth)) > 0.5


# --------------------------------------------------------------------------
# planner choice parser
# --------------------------------------------------------------------------
def test_parse_choice():
    f = VLMPlannerPolicy._parse_choice
    assert f("reason\nACTION: 2\nCONFIDENCE: 0.9", 5) == (1, False, 0.9)
    assert f("ACTION: STOP\nCONFIDENCE: 0.8", 5) == (None, True, 0.8)
    # "do not stop" in the action line must NOT be read as STOP
    idx, is_stop, _ = f("ACTION: 3 (do not stop yet)", 5)
    assert (idx, is_stop) == (2, False)
    # number out of range -> not chosen
    idx, is_stop, _ = f("ACTION: 9", 5)
    assert idx is None


# --------------------------------------------------------------------------
# planner act() flow with a stub VLM (no GPU)
# --------------------------------------------------------------------------
class _StubVLM:
    def __init__(self, reply): self.reply = reply
    def generate(self, images, prompt, max_new_tokens=None): return self.reply


def _make_planner(reply):
    return VLMPlannerPolicy(model_path="unused", use_depth=False, vlm=_StubVLM(reply))


def test_planner_emits_macro_queue():
    p = _make_planner("go ahead\nACTION: 2\nCONFIDENCE: 0.9")
    first = p.act(_obs())
    # First action of a forward subgoal is a FORWARD or a turn, never STOP here.
    assert isinstance(first, NavAction) and first != NavAction.STOP
    # Subsequent calls drain the queue without calling the VLM again.
    seq = [first] + [p.act(_obs(step=i + 1)) for i in range(5)]
    assert NavAction.FORWARD in seq, seq


def test_planner_stop_trusted_without_depth():
    p = _make_planner("the chair is right here\nACTION: STOP\nCONFIDENCE: 0.95")
    # No depth -> STOP is trusted (distance gate can't veto).
    assert p.act(_obs()) == NavAction.STOP


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn(); print(f"  PASS  {fn.__name__}"); passed += 1
        except Exception:
            print(f"  FAIL  {fn.__name__}"); traceback.print_exc()
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
