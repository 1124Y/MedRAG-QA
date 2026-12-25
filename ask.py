from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.retrievers.bm25 import BM25Retriever

from article_resolver import resolve_articles
from database import save_qa

STORE_DIR = "data/faiss_index"
question = "痔疮为什么会复发，怎么预防？"


def main():
    llm = Ollama(model="qwen2.5:7b-instruct", request_timeout=120.0)
    embed = OllamaEmbedding(model_name="bge-m3")

    index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir=STORE_DIR),
        embed_model=embed,
    )
    nodes = [
        n for n in index.storage_context.docstore.docs.values()
        if isinstance(n, TextNode)
    ]

    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=10)
    vector = index.as_retriever(similarity_top_k=10)
    retriever = QueryFusionRetriever(
        retrievers=[vector, bm25],
        llm=llm,
        mode="reciprocal_rerank",
        num_queries=1,
        similarity_top_k=3,
    )
    engine = RetrieverQueryEngine.from_args(retriever=retriever, llm=llm)

    response = engine.query(question)
    answer = str(response)

    # 溯源条目只用来生成超链接，不展示给用户
    articles = resolve_articles(answer, response.source_nodes, max_links=3)

    # 数据库仍静默保存问答与来源，供历史记录与多会话使用
    save_qa(question, answer, response.source_nodes)

    print("【回答】")
    print(answer)
    if articles:
        print("\n【参考文章】")
        for a in articles:
            print(f"[{a['title']}]({a['url']})")


if __name__ == "__main__":
    main()