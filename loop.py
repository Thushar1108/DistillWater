"""FILE 6. Self-training rounds. Run after round 0 (the filtered adapter) works.
  python loop.py --start-adapter runs/filtered/lora.pt --teacher-traces traces.jsonl \
                 --limit 3500 --start-acc 0.70
Each round: student samples on train -> keep correct (teacher trace as fallback)
-> retrain from the ORIGINAL base -> score on dev. Stops when dev stops improving.
"""
import argparse
import json
import os
import random
import subprocess
import sys

from eval import score
from filter import group_by_id
from utils import read_jsonl, write_jsonl


def sh(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)  # separate process frees GPU memory


def build_round_data(problems, student_rows, teacher_rows, seed=0):
    rng = random.Random(seed)
    stu, tea = group_by_id(student_rows), group_by_id(teacher_rows)
    out, from_student = [], 0
    for p in problems:
        good = [s for s in stu.get(p["id"], []) if s["correct"]]
        src = "student"
        if not good:
            good = [s for s in tea.get(p["id"], []) if s["correct"]]
            src = "teacher"
        if not good:
            continue
        from_student += src == "student"
        out.append({"id": p["id"], "question": p["question"],
                    "target": rng.choice(good)["output"], "source": src})
    print(f"{len(out)} examples, {from_student} from the student")
    return out


def run_round(n, adapter, a):
    d = f"rounds/r{n}"
    os.makedirs(d, exist_ok=True)
    sh("generate.py", "--adapter", adapter, "--split", "train", "--limit", a.limit,
       "--samples", 4, "--temperature", 0.8, "--out", f"{d}/student.jsonl")
    problems = read_jsonl("data/train.jsonl")[: a.limit]
    data = build_round_data(problems, read_jsonl(f"{d}/student.jsonl"),
                            read_jsonl(a.teacher_traces))
    write_jsonl(f"{d}/data.jsonl", data)
    sh("train.py", "--data", f"{d}/data.jsonl", "--out", d)
    sh("generate.py", "--adapter", f"{d}/lora.pt", "--split", "dev", "--out", f"{d}/dev.jsonl")
    res = score(read_jsonl(f"{d}/dev.jsonl"))
    with open("rounds/results.jsonl", "a") as f:
        f.write(json.dumps({"round": n, **res}) + "\n")
    print(f"round {n}:", res)
    return f"{d}/lora.pt", res["accuracy"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-adapter", required=True)
    ap.add_argument("--teacher-traces", required=True)
    ap.add_argument("--limit", type=int, default=3500)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--start-acc", type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs("rounds", exist_ok=True)

    adapter, best = a.start_adapter, a.start_acc
    for n in range(1, a.rounds + 1):
        adapter, acc = run_round(n, adapter, a)
        if acc <= best:
            print("dev accuracy stopped improving, stopping")
            break
        best = acc