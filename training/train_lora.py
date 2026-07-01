#!/usr/bin/env python3
"""
Phase 4.3 — Transparent LoRA fine-tuning of Qwen2.5-VL for ObjectNav (Track A, BC).

This is the EDUCATIONAL route: it shows the actual mechanics —
  - LoRA: freeze the 7B backbone, train tiny low-rank adapters on the attention/MLP
    projections (≈0.1-1% of params). Cheap, fast, no catastrophic forgetting.
  - Vision tower frozen; we only adapt the language/decision part.
  - Answer-only loss: labels mask every prompt + image token to -100, so the model
    is supervised ONLY on the action tokens (FORWARD / TURN_LEFT / ...).

For a battle-tested production run, the LLaMA-Factory route in PRINCIPLES.md is the
safer bet (consumes train_llamafactory.json directly). Use whichever you prefer.

Run (after build_dataset.py):
    conda activate vlanav   # or qwen
    python training/train_lora.py \
        --data data/expert/train/train_sft.jsonl \
        --model /home/liuzonghao/pretrained_models/Qwen2.5-VL-7B-Instruct \
        --out checkpoints/objnav_lora --epochs 1 --bs 2

Deploy the result:
    python training/train_lora.py ... --merge          # writes a merged model dir
    python evaluate.py env.type=habitat policy.type=vlm \
        policy.vlm.prompt_style=concise \
        policy.vlm.model_path=checkpoints/objnav_lora/merged
"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_lora")


def build_collator(processor):
    from PIL import Image
    import torch

    processor.tokenizer.padding_side = "right"   # prompt at front -> mask leading tokens

    def collate(batch):
        texts, images, prompt_texts = [], [], []
        for ex in batch:
            img = Image.open(ex["image"]).convert("RGB")
            user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["prompt"]}]}
            asst = {"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]}
            texts.append(processor.apply_chat_template([user, asst], tokenize=False, add_generation_prompt=False))
            prompt_texts.append(processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True))
            images.append(img)

        enc = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        # Mask the prompt (incl. expanded image tokens) per sample -> answer-only loss.
        for i, ptext in enumerate(prompt_texts):
            p = processor(text=[ptext], images=[images[i]], return_tensors="pt")
            labels[i, : p["input_ids"].shape[1]] = -100
        enc["labels"] = labels
        return enc

    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="/home/liuzonghao/pretrained_models/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", default="checkpoints/objnav_lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--merge", action="store_true", help="also save a merged (base+LoRA) model dir")
    args = ap.parse_args()

    import torch
    from torch.utils.data import Dataset
    from transformers import (Qwen2_5_VLForConditionalGeneration, AutoProcessor,
                              Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model

    class JsonlDS(Dataset):
        def __init__(self, path): self.rows = [json.loads(l) for l in open(path) if l.strip()]
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return self.rows[i]

    ds = JsonlDS(args.data)
    log.info("Loaded %d training samples", len(ds))

    processor = AutoProcessor.from_pretrained(args.model, min_pixels=256*28*28, max_pixels=1024*28*28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0")

    # Freeze the vision tower; LoRA only on the language decision layers.
    for n, p in model.named_parameters():
        if "visual" in n:
            p.requires_grad_(False)
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        bf16=True, logging_steps=10, save_strategy="epoch",
        gradient_checkpointing=True, remove_unused_columns=False, report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=build_collator(processor))
    trainer.train()

    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    log.info("Saved LoRA adapter -> %s", args.out)

    if args.merge:
        merged = model.merge_and_unload()
        mdir = Path(args.out) / "merged"
        merged.save_pretrained(mdir)
        processor.save_pretrained(mdir)
        log.info("Saved merged model -> %s (point policy.vlm.model_path here)", mdir)


if __name__ == "__main__":
    main()
