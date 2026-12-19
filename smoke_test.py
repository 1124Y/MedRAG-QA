from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

llm = Ollama(model="qwen2.5:7b-instruct", request_timeout=120)
embed = OllamaEmbedding(model_name="bge-m3")
docs = [Document(text="高血压常用药物包括氨氯地平、缬沙坦、氢氯噻嗪等。")]
index = VectorStoreIndex.from_documents(docs, embed_model=embed)
query_engine = index.as_query_engine(llm=llm)
print(query_engine.query("高血压常用药物有哪些？"))
