# week7_04_hybrid_search.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 문서
documents = [
    Document(page_content="Python은 프로그래밍 언어입니다."),
    Document(page_content="Python은 데이터 분석에 사용됩니다."),
    Document(page_content="머신러닝은 Python으로 많이 개발합니다."),
    Document(page_content="JavaScript는 웹 개발 언어입니다."),
    Document(page_content="웹 프론트엔드는 JavaScript로 만듭니다."),
]

# 1. BM25 Retriever (키워드 기반)
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 2

# 2. Vector Retriever (의미 기반)
vectorstore = Chroma.from_documents(documents, embeddings)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 3. Ensemble Retriever (하이브리드)
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]  # 동일한 가중치
)

# 테스트
query = "Python 데이터 분석"

print("=== BM25 검색 (키워드) ===")
bm25_results = bm25_retriever.invoke(query)
for doc in bm25_results:
    print(f"- {doc.page_content}")

print("\n=== Vector 검색 (의미) ===")
vector_results = vector_retriever.invoke(query)
for doc in vector_results:
    print(f"- {doc.page_content}")

print("\n=== Hybrid 검색 (BM25 + Vector) ===")
hybrid_results = ensemble_retriever.invoke(query)
for doc in hybrid_results:
    print(f"- {doc.page_content}")