import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from pathlib import Path
from datasets import load_dataset

RAW_DIR = Path("data/raw")
N = 3000
BATCH = 500


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("1/3 正在加载 Huatuo26M-Lite ...")
    ds = load_dataset("FreedomIntelligence/Huatuo26M-Lite", split="train")
    print(f"    全量条数: {len(ds)}")

    ds = ds.shuffle(seed=42).select(range(N))
    print(f"2/3 已随机抽样 {N} 条，开始写入 ...")

    file_no = 1
    count = 0
    f = (RAW_DIR / f"huatuo_{file_no:03d}.txt").open("w", encoding="utf-8")
    for row in ds:
        if count > 0 and count % BATCH == 0:
            f.close()
            file_no += 1
            f = (RAW_DIR / f"huatuo_{file_no:03d}.txt").open("w", encoding="utf-8")
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        f.write(f"问题：{q}\n回答：{a}\n\n")
        count += 1
    f.close()
    print(f"3/3 完成：共 {count} 条，{file_no} 个文件")


if __name__ == "__main__":
    main()
