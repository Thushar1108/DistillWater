"""FILE 2. Parse model output, compare with gold, compute accuracy.
  python eval.py selftest        # dataset's own answers on dev -> must be 100%
  python eval.py out.jsonl       # score a generate.py output file
"""
import re
import sys

from utils import read_jsonl

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_float(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def parse_number(text):
    """Number after '####'; if there is none, the last number in the text."""
    if not text:
        return None
    if "####" in text:
        m = NUM.search(text.split("####")[-1])
        if m:
            return _to_float(m.group())
    nums = NUM.findall(text)
    return _to_float(nums[-1]) if nums else None


def is_correct(output, gold):
    p, g = parse_number(output), parse_number(gold)
    return p is not None and g is not None and abs(p - g) < 1e-6


def score(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "mean_tokens": 0.0}
    correct = sum(is_correct(r["output"], r["gold"]) for r in rows)
    toks = sum(r.get("n_tokens", 0) for r in rows)
    return {"n": n, "accuracy": correct / n, "mean_tokens": toks / n}


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        rows = [{"output": r["answer"], "gold": r["gold"]} for r in read_jsonl("data/dev.jsonl")]
    else:
        rows = read_jsonl(sys.argv[1])
    print(score(rows))