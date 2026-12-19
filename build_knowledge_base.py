import os
import re
from pathlib import Path
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

RAW_DIR = Path("data/raw")
STORE_DIR = Path("data/faiss_index")
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

def clean_text(text):
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def load_documents():
    docs = []
    for f in sorted(RAW_DIR.glob("*")):
        if f.suffix.lower() not in (".txt", ".md"):
            continue
        text = clean_text(f.read_text(encoding="utf-8", errors="ignore"))
        if text:
            docs.append(Document(text=text, metadata={"source": f.name}))
            print(f"  加载: {f.name} ({len(text)} 字)")
    return docs

def main():
    embed = OllamaEmbedding(model_name="bge-m3")
    docs = load_documents()
    if not docs:
        print("data/raw/ 下没有找到文档！")
        return
    print(f"共加载 {len(docs)} 篇文档")

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(docs)
    print(f"切分为 {len(nodes)} 个片段（每片约 {CHUNK_SIZE} 字，重叠 {CHUNK_OVERLAP} 字）")

    index = VectorStoreIndex(nodes, embed_model=embed)
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(STORE_DIR))
    print(f"索引已保存到 {STORE_DIR}，知识库构建完成！")

if __name__ == "__main__":
    main()
