import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
from pathlib import Path
from datasets import load_dataset

OUT = Path("data/raw/huatuo_3000.jsonl")
N = 3000


def main():
    print("1/3 加载 Huatuo26M-Lite ...")
    ds = load_dataset("FreedomIntelligence/Huatuo26M-Lite", split="train")
    ds = ds.shuffle(seed=42).select(range(N))
    print(f"2/3 抽样 {N} 条，写入 {OUT} ...")
    with OUT.open("w", encoding="utf-8") as f:
        for row in ds:
            item = {
                "id": str(row["id"]),
                "question": str(row["question"]).strip(),
                "answer": str(row["answer"]).strip(),
                "label": str(row["label"]).strip(),
                "score": int(row["score"]),
                "related_diseases": str(row["related_diseases"]).strip(),
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("3/3 完成")


if __name__ == "__main__":
    main()
