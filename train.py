"""FILE 5. LoRA from scratch + SFT loop (loss on the assistant turn only).
  python train.py --data sets/filtered.jsonl --out runs/filtered
Always trains from the original base model. Saves <out>/lora.pt.
"""
import argparse
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate import build_prompt
from utils import read_jsonl

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """base(x) + (alpha / r) * B(A(dropout(x))). B starts at zero."""

    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base, self.scale = base, alpha / r
        dev = base.weight.device
        self.A = nn.Linear(base.in_features, r, bias=False, device=dev, dtype=torch.float32)
        self.B = nn.Linear(r, base.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        lora = self.B(self.A(self.drop(x.float())))
        return out + (self.scale * lora).to(out.dtype)


def add_lora(model, r=16, alpha=32, dropout=0.05, targets=TARGETS):
    for p in model.parameters():
        p.requires_grad = False
    for module in list(model.modules()):  # snapshot first, so new wrappers aren't revisited
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(module, name, LoRALinear(child, r, alpha, dropout))
    model.lora_cfg = {"r": r, "alpha": alpha}
    return model


def save_lora(model, path):
    state = {k: v for k, v in model.state_dict().items() if ".A." in k or ".B." in k}
    torch.save({**model.lora_cfg, "state": state}, path)


def load_lora(model, path):
    ck = torch.load(path, map_location="cpu")
    add_lora(model, r=ck["r"], alpha=ck["alpha"])
    res = model.load_state_dict(ck["state"], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    return model


def encode(example, tok, max_len=768):
    """prompt tokens -> label -100; target + end-of-turn token -> real labels."""
    p = tok(build_prompt(tok, example["question"]), add_special_tokens=False).input_ids
    t = tok(example["target"] + tok.eos_token, add_special_tokens=False).input_ids
    if len(p) + len(t) > max_len:  # drop instead of truncating (truncation would cut the EOS)
        return None
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}


def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id)
    lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return ids, lab, att


def train(data_path, out_dir, model_name="Qwen/Qwen2.5-0.5B-Instruct", epochs=2,
          lr=2e-4, bs=2, accum=8, r=16, alpha=32, max_len=768, seed=0):
    random.seed(seed)
    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map={"": 0})
    add_lora(model, r=r, alpha=alpha)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    data = [encode(x, tok, max_len) for x in read_jsonl(data_path)]
    kept = [d for d in data if d]
    print(f"{len(kept)} examples ({len(data) - len(kept)} too long, dropped)")
    # sanity check: this must print only the target text
    print("LABELS DECODE TO:", repr(tok.decode([t for t in kept[0]["labels"] if t != -100])))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = epochs * math.ceil(len(kept) / (bs * accum))
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / total))
    scaler = torch.amp.GradScaler("cuda")

    step = 0
    for ep in range(epochs):
        random.shuffle(kept)
        for i in range(0, len(kept), bs):
            ids, lab, att = [x.to("cuda") for x in collate(kept[i : i + bs], tok.pad_token_id)]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   lab[:, 1:].reshape(-1), ignore_index=-100)
            scaler.scale(loss / accum).backward()
            if ((i // bs) + 1) % accum == 0 or i + bs >= len(kept):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 20 == 0:
                    print(f"epoch {ep} step {step}/{total} loss {loss.item():.4f}", flush=True)
        save_lora(model, f"{out_dir}/lora.pt")
    print("saved", f"{out_dir}/lora.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    a = ap.parse_args()
    train(a.data, a.out, a.model, a.epochs, a.lr)