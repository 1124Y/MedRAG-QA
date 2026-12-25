import json
from pathlib import Path
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

RAW_JSONL = Path("data/raw/huatuo_3000.jsonl")
STORE_DIR = Path("data/faiss_index")


def main():
    docs = []
    for line in RAW_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        it = json.loads(line)
        docs.append(
            Document(
                text=f"问题：{it['question']}\n回答：{it['answer']}",
                metadata={
                    "article_id": it["id"],
                    "title": it["question"][:80],
                    "department": it["label"],
                    "score": it["score"],
                    "related_diseases": it["related_diseases"],
                },
            )
        )
    splitter = SentenceSplitter(chunk_size=400, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(docs)
    embed = OllamaEmbedding(model_name="bge-m3")
    index = VectorStoreIndex(nodes, embed_model=embed)
    index.storage_context.persist(persist_dir=str(STORE_DIR))
    print(f"建库完成：{len(docs)} 条，{len(nodes)} 个 chunk")


if __name__ == "__main__":
    main()