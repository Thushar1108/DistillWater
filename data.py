import random
import json
import os

from datasets import load_dataset

dataset = load_dataset("openai/gsm8k","main")



def gold_number(answer: str) -> str:
    return answer.split("####")[-1].strip()



def load_split(name: str) -> list[dict]:
    if name not in {"train", "test"}:
        raise ValueError(f"Unknown split name: {name}")
    rows = list(dataset[name])
    for i,row in enumerate(rows):
        row["gold"] = gold_number(row["answer"])
        row["id"] = f"{name}_{i}"

    return rows


def split_train_dev(rows, n_dev=500, seed=42):

    rows = list(rows)
    random.Random(seed).shuffle(rows)
    
    return rows[:-n_dev],rows[-n_dev:]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            json.dump(row, f)
            f.write("\n")


def main():
    os.makedirs("data", exist_ok=True)
    train, dev = split_train_dev(load_split("train"))
    test = load_split("test")

    write_jsonl("data/train.jsonl", train)
    write_jsonl("data/dev.jsonl", dev)
    write_jsonl("data/test.jsonl", test)

    assert (len(train), len(dev), len(test)) == (6973, 500, 1319)
    assert not {r["id"] for r in train} & {r["id"] for r in dev}
    assert all(r["gold"] for r in train + dev + test)
    print("ok:", len(train), len(dev), len(test))
 

if "__main__" == __name__:
    main()