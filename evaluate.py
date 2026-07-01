#!/usr/bin/env python3
"""
Main evaluation script.

Quick start (SimpleGrid, no install needed):
    conda activate qwen
    python evaluate.py

Quick start with custom settings:
    python evaluate.py env.type=simple_grid eval.num_episodes=5 policy.vlm.prompt_style=concise

With Habitat (after installing habitat-sim):
    python evaluate.py env.type=habitat env.habitat.split=val_mini

Baseline comparison:
    python evaluate.py policy.type=random eval.save_dir=results/random_baseline
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Set headless SDL before any pygame import (needed on servers without display)
if "DISPLAY" not in os.environ:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

import yaml


def load_config(config_path: str, overrides: list[str]) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    for override in overrides:
        key, _, value = override.partition("=")
        _set_nested(cfg, key.split("."), _coerce(value))
    return cfg


def _set_nested(d: dict, keys: list, value):
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _coerce(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def setup_logging(cfg: dict):
    log_dir = Path(cfg["logging"].get("file", "results/eval.log")).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler()]
    if "file" in cfg["logging"]:
        handlers.append(logging.FileHandler(cfg["logging"]["file"]))
    logging.basicConfig(
        level=getattr(logging, cfg["logging"].get("level", "INFO")),
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def build_env(cfg: dict):
    env_type = cfg["env"]["type"]
    if env_type == "simple_grid":
        from vla_nav.envs.simple_env import SimpleGridEnv
        return SimpleGridEnv(
            max_steps=cfg["env"]["max_steps"],
            render=cfg["env"]["simple_grid"].get("render_display", False),
        )
    elif env_type == "habitat":
        from vla_nav.envs.habitat_env import HabitatObjectNavEnv
        hab_cfg = cfg["env"]["habitat"]
        return HabitatObjectNavEnv(
            config_path=hab_cfg.get("config_path", "benchmark/nav/objectnav/objectnav_hm3d.yaml"),
            split=hab_cfg.get("split", "val_mini"),
            max_steps=cfg["env"]["max_steps"],
            hfov=hab_cfg.get("hfov", 79),
            turn_angle=hab_cfg.get("turn_angle", 30),
            forward_step=hab_cfg.get("forward_step", 0.25),
            rgb_hw=tuple(hab_cfg.get("rgb_hw", [480, 640])),
            data_path=hab_cfg.get("data_path"),
            scenes_dir=hab_cfg.get("scenes_dir"),
        )
    else:
        raise ValueError(f"Unknown env type: {env_type!r}")


def build_policy(cfg: dict):
    pol_type = cfg["policy"]["type"]
    if pol_type == "random":
        from vla_nav.policies.random_policy import RandomPolicy
        return RandomPolicy()
    elif pol_type == "forward":
        from vla_nav.policies.random_policy import ForwardPolicy
        return ForwardPolicy()
    elif pol_type == "vlm":
        from vla_nav.policies.vlm_policy import VLMPolicy
        vc = cfg["policy"]["vlm"]
        return VLMPolicy(
            model_path=vc["model_path"],
            prompt_style=vc.get("prompt_style", "cot"),
            use_arrow_overlay=vc.get("use_arrow_overlay", True),
            device=vc.get("device", "cuda:0"),
            max_new_tokens=vc.get("max_new_tokens", 64),
            history_len=vc.get("history_len", 8),
            image_size=tuple(vc.get("image_size", [480, 480])),
            attn_implementation=vc.get("attn_implementation", "sdpa"),
        )
    elif pol_type == "planner":
        from vla_nav.policies.vlm_planner import VLMPlannerPolicy
        pc = cfg["policy"]["planner"]
        return VLMPlannerPolicy(
            model_path=pc["model_path"],
            device=pc.get("device", "cuda:0"),
            attn_implementation=pc.get("attn_implementation", "sdpa"),
            max_new_tokens=pc.get("max_new_tokens", 160),
            fov_deg=pc.get("fov_deg", 79.0),
            turn_angle_deg=pc.get("turn_angle_deg", 30.0),
            step_size_m=pc.get("step_size_m", 0.25),
            reach_m=pc.get("reach_m", 1.5),
            look_deg=pc.get("look_deg", 60.0),
            max_forward_steps=pc.get("max_forward_steps", 6),
            use_depth=pc.get("use_depth", True),
            use_map_thumbnail=pc.get("use_map_thumbnail", False),
            n_bins=pc.get("n_bins", 5),
            feasible_thresh=pc.get("feasible_thresh", 0.25),
            stop_min_prox=pc.get("stop_min_prox", 0.55),
            history_len=pc.get("history_len", 8),
        )
    else:
        raise ValueError(f"Unknown policy type: {pol_type!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*", help="key=value overrides, e.g. env.type=habitat")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    setup_logging(cfg)
    log = logging.getLogger("evaluate")

    log.info("=" * 60)
    log.info("VLA Navigation Evaluation")
    log.info("Env: %s | Policy: %s | Episodes: %d",
             cfg["env"]["type"], cfg["policy"]["type"], cfg["eval"]["num_episodes"])
    log.info("=" * 60)

    env = build_env(cfg)
    policy = build_policy(cfg)

    from vla_nav.eval.runner import EpisodeRunner
    runner = EpisodeRunner(
        env=env,
        policy=policy,
        max_episodes=cfg["eval"]["num_episodes"],
        save_dir=cfg["eval"].get("save_dir"),
        stuck_window=cfg["eval"].get("stuck_window", 8),
        verbose=cfg["eval"].get("verbose", True),
    )

    t0 = time.time()
    metrics = runner.run()
    total_time = time.time() - t0

    log.info("")
    log.info("=" * 60)
    log.info("FINAL RESULTS")
    log.info(metrics.summary())
    log.info("Total wall time: %.1f min", total_time / 60)
    log.info("=" * 60)
    log.info(metrics.per_episode_log())

    if cfg["eval"].get("save_dir"):
        results_file = Path(cfg["eval"]["save_dir"]) / "summary.yaml"
        with open(results_file, "w") as f:
            yaml.dump(
                {
                    "sr": metrics.sr,
                    "spl": metrics.spl,
                    "ne": metrics.ne,
                    "avg_steps": metrics.avg_steps,
                    "avg_time_s": metrics.avg_time_s,
                    "n_episodes": metrics.n,
                    "env": cfg["env"]["type"],
                    "policy": cfg["policy"]["type"],
                },
                f,
            )
        log.info("Results saved to %s", results_file)

    env.close()


if __name__ == "__main__":
    main()
