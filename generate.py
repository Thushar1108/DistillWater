"""FILE 3. Run any model (optionally + LoRA adapter) over a split.
Used for: baseline, teacher traces, dev/test scoring, self-training samples.
Greedy (temperature 0) = evaluation. temperature > 0 = N samples per problem.
Resumable: rerun the same command and finished problems are skipped.
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval import is_correct, score
from utils import read_jsonl

INSTRUCTION = "Solve the problem step by step. End with '#### <number>'."


def load_model(name, adapter=None, four_bit=False):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    kw = {"torch_dtype": torch.float16,
          "device_map": {"": 0} if torch.cuda.is_available() else None}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if adapter:
        from train import load_lora  # imported here to avoid a circular import
        load_lora(model, adapter)
    return model.eval(), tok


def build_prompt(tok, question):
    msgs = [{"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batch(model, tok, prompts, n_samples, temperature, max_new_tokens):
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
              repetition_penalty=1.0)  # Qwen's default config sets 1.05
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=0.95,
                  num_return_sequences=n_samples)
    else:
        kw.update(do_sample=False)
    out = model.generate(**enc, **kw)
    gen = out[:, enc.input_ids.shape[1]:]
    n_tokens = (gen != tok.pad_token_id).sum(1).tolist()
    return tok.batch_decode(gen, skip_special_tokens=True), n_tokens


def done_ids(path):
    try:
        return {r["id"] for r in read_jsonl(path)}
    except FileNotFoundError:
        return set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="dev")  # train | dev | test
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None)  # first N rows of the split
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    n = a.samples if a.temperature > 0 else 1
    rows = read_jsonl(f"data/{a.split}.jsonl")[: a.limit]
    rows = rows[a.shard :: a.num_shards]
    done = done_ids(a.out)
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(todo)} to do, {len(done)} already done")

    model, tok = load_model(a.model, a.adapter, a.four_bit)
    with open(a.out, "a") as f:
        for i in range(0, len(todo), a.batch_size):
            batch = todo[i : i + a.batch_size]
            prompts = [build_prompt(tok, r["question"]) for r in batch]
            texts, ntoks = generate_batch(model, tok, prompts, n, a.temperature, a.max_new_tokens)
            for j, (t, k) in enumerate(zip(texts, ntoks)):
                r = batch[j // n]  # samples of one prompt are consecutive
                f.write(json.dumps({"id": r["id"], "sample": j % n, "output": t,
                                    "n_tokens": k, "gold": r["gold"],
                                    "correct": is_correct(t, r["gold"])}) + "\n")
            f.flush()
            print(f"{min(i + a.batch_size, len(todo))}/{len(todo)}", flush=True)
    print(score(read_jsonl(a.out)))


if __name__ == "__main__":
    main()