from database import save_qa
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.query_engine import RetrieverQueryEngine


embed = OllamaEmbedding(model_name="bge-m3")
llm = Ollama(model="qwen2.5:7b-instruct", request_timeout=120)

storage = StorageContext.from_defaults(persist_dir="data/faiss_index")
index = load_index_from_storage(storage, embed_model=embed)

nodes = list(index.docstore.docs.values())
bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=10)
vector = index.as_retriever(similarity_top_k=10)

retriever = QueryFusionRetriever(
    retrievers=[vector, bm25],
    llm=llm,
    mode="reciprocal_rerank",
    num_queries=1,
    similarity_top_k=5,
)

engine = RetrieverQueryEngine.from_args(retriever=retriever, llm=llm)


question = "痔疮为什么会复发，怎么预防？"
response = engine.query(question)
save_qa(question, str(response), response.source_nodes)
print("【回答】", response)
print("\n【引用来源】")
for i, node in enumerate(response.source_nodes, 1):
    print(f"[{i}] 来源: {node.metadata.get('source', '未知')}")
    print(f"    片段: {node.text[:80]}...")