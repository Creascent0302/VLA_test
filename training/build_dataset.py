#!/usr/bin/env python3
"""
Phase 4.2 — Turn collected expert steps into VLM SFT samples.

Reads <in>/samples.jsonl (from collect_expert.py) and writes two formats:
  - train_sft.jsonl         our transparent trainer's format {image, prompt, answer}
  - train_llamafactory.json ShareGPT-VLM format for LLaMA-Factory / ms-swift

The prompt is the SAME concise prompt the reactive policy uses at inference
(prompts.build_concise_prompt), so train/test prompts match — fine-tune, then run
with  policy.type=vlm policy.vlm.prompt_style=concise  to deploy the trained model.

Run:
    python training/build_dataset.py --in data/expert/train --out data/expert/train
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from vla_nav.policies.prompts import build_concise_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/expert/train")
    ap.add_argument("--out", dest="out", default="data/expert/train")
    ap.add_argument("--balance", action="store_true",
                    help="downsample the majority action so classes are balanced")
    args = ap.parse_args()

    inp, out = Path(args.inp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(inp / "samples.jsonl") if l.strip()]

    if args.balance:
        rows = _balance(rows)

    sft = open(out / "train_sft.jsonl", "w")
    lf = []
    for r in rows:
        img_abs = str((inp / r["image"]).resolve())
        prompt = build_concise_prompt(r["goal"], history=[])
        answer = r["action"]
        sft.write(json.dumps({"image": img_abs, "prompt": prompt, "answer": answer}) + "\n")
        lf.append({
            "messages": [
                {"role": "user", "content": "<image>" + prompt},
                {"role": "assistant", "content": answer},
            ],
            "images": [img_abs],
        })
    sft.close()
    json.dump(lf, open(out / "train_llamafactory.json", "w"), indent=1)

    from collections import Counter
    dist = Counter(r["action"] for r in rows)
    print(f"Wrote {len(rows)} samples -> {out}")
    print("Action distribution:", dict(dist))
    print("  - transparent trainer: train_sft.jsonl")
    print("  - LLaMA-Factory/ms-swift: train_llamafactory.json")


def _balance(rows):
    from collections import defaultdict
    import random
    by = defaultdict(list)
    for r in rows:
        by[r["action"]].append(r)
    if not by:
        return rows
    k = min(len(v) for v in by.values())
    out = []
    for v in by.values():
        random.shuffle(v)
        out += v[:k]
    random.shuffle(out)
    return out


if __name__ == "__main__":
    main()
