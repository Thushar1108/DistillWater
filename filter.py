"""FILE 4. Teacher traces -> three training sets on the SAME problems.
  python filter.py --problems data/train.jsonl --traces traces.jsonl --out-dir sets
"""
import argparse
import os
import random
from collections import defaultdict

from utils import read_jsonl, write_jsonl


def group_by_id(traces):
    g = defaultdict(list)
    for t in traces:
        g[t["id"]].append(t)
    return g


def build_sets(problems, grouped, seed=42):
    rng = random.Random(seed)
    answer_only, unfiltered, filtered = [], [], []
    for p in problems:
        samples = grouped.get(p["id"], [])
        good = [s for s in samples if s["correct"]]
        if not good:  # keep only problems the teacher solved at least once
            continue
        base = {"id": p["id"], "question": p["question"]}
        answer_only.append({**base, "target": f"#### {p['gold']}"})
        unfiltered.append({**base, "target": rng.choice(samples)["output"]})
        filtered.append({**base, "target": rng.choice(good)["output"]})
    return answer_only, unfiltered, filtered


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default="data/train.jsonl")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out-dir", default="sets")
    a = ap.parse_args()

    traces = read_jsonl(a.traces)
    grouped = group_by_id(traces)
    problems = [p for p in read_jsonl(a.problems) if p["id"] in grouped]
    sets = build_sets(problems, grouped)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, rows in zip(["answer_only", "unfiltered", "filtered"], sets):
        write_jsonl(f"{a.out_dir}/{name}.jsonl", rows)
    print(f"problems attempted {len(problems)}, kept {len(sets[0])}, "
          f"teacher sample accuracy {sum(t['correct'] for t in traces) / len(traces):.3f}")