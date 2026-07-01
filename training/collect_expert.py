#!/usr/bin/env python3
"""
Phase 4.1 — Expert data collection (the simulator IS the dataset generator).

Runs Habitat's geodesic shortest-path oracle (ShortestPathFollower) across
HM3D-ObjectNav episodes and records, at every step:
    (RGB frame, goal category, expert micro-action, pose, geodesic distance)

This is the supervision for behavior cloning (Track A): no human labels needed.
Output:
    <out>/images/ep{E}_st{S}.jpg
    <out>/samples.jsonl     one JSON object per step

Run (after Habitat + HM3D are installed):
    conda activate vlanav
    python training/collect_expert.py --episodes 200 --split train --out data/expert/train

Principle: this is the "expert" in imitation learning. The follower has privileged
info (the navmesh + goal location) the VLM never sees; the VLM learns to imitate its
decisions from RGB alone. See training/PRINCIPLES.md.
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from vla_nav.envs.base_env import NavAction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("collect_expert")


def _reverse_action_map():
    """Habitat action index -> NavAction."""
    from habitat.sims.habitat_simulator.actions import HabitatSimActions
    return {
        int(HabitatSimActions.stop): NavAction.STOP,
        int(HabitatSimActions.move_forward): NavAction.FORWARD,
        int(HabitatSimActions.turn_left): NavAction.TURN_LEFT,
        int(HabitatSimActions.turn_right): NavAction.TURN_RIGHT,
    }


def _goal_targets(episode) -> list:
    """All goal viewpoint positions (fallback: object centres)."""
    targets = []
    for g in episode.goals:
        vps = getattr(g, "view_points", None)
        if vps:
            targets += [np.asarray(vp.agent_state.position, float) for vp in vps]
        elif getattr(g, "position", None) is not None:
            targets.append(np.asarray(g.position, float))
    return targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data/expert/train")
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--goal-radius", type=float, default=0.5)
    args = ap.parse_args()

    from PIL import Image
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
    from vla_nav.envs.habitat_env import HabitatObjectNavEnv

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    manifest = open(out / "samples.jsonl", "w")

    env = HabitatObjectNavEnv(split=args.split, max_steps=args.max_steps)
    rev = _reverse_action_map()
    follower = ShortestPathFollower(env.sim, goal_radius=args.goal_radius, return_one_hot=False)

    n_samples = 0
    for ep in range(args.episodes):
        obs = env.reset()
        targets = _goal_targets(env.current_episode)
        if not targets:
            log.warning("ep %d has no goal targets; skipping", ep)
            continue
        done = False
        step = 0
        while not done:
            agent = np.asarray(env.sim.get_agent_state().position, float)
            # Target the geodesically-nearest goal viewpoint.
            best = min(targets, key=lambda t: env.sim.geodesic_distance(agent, t))
            hab_a = follower.get_next_action(best)
            if hab_a is None:                         # follower says we've arrived
                action = NavAction.STOP
            else:
                idx = int(hab_a["action"] if isinstance(hab_a, dict) else hab_a)  # [VERIFY] dict vs int
                action = rev.get(idx, NavAction.FORWARD)

            img_path = out / "images" / f"ep{ep:04d}_st{step:03d}.jpg"
            Image.fromarray(obs.rgb).save(img_path, quality=85)
            manifest.write(json.dumps({
                "image": str(img_path.relative_to(out)),
                "goal": obs.goal_text,
                "object_category": obs.goal.object_category if obs.goal else None,
                "action": action.to_text(),
                "episode": ep, "step": step,
            }) + "\n")
            n_samples += 1

            obs, _, done, info = env.step(action)
            step += 1

        if (ep + 1) % 10 == 0:
            log.info("ep %d/%d | samples=%d | last NE=%.2f",
                     ep + 1, args.episodes, n_samples, info.get("distance_to_goal", -1))

    manifest.close()
    env.close()
    log.info("DONE — %d samples across %d episodes -> %s", n_samples, args.episodes, out)


if __name__ == "__main__":
    main()
