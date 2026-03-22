# week7_05_weight_tuning.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

documents = [
    Document(page_content="연차 휴가는 입사 1년 후 15일 제공됩니다."),
    Document(page_content="병가는 연 10일까지 사용 가능합니다."),
    Document(page_content="재택근무는 주 2회까지 허용됩니다."),
    Document(page_content="휴가 신청은 최소 1일 전에 해야 합니다."),
]

bm25 = BM25Retriever.from_documents(documents)
bm25.k = 3

vectorstore = Chroma.from_documents(documents, embeddings)
vector = vectorstore.as_retriever(search_kwargs={"k": 3})

# 다양한 가중치 조합 테스트
weight_combinations = [
    (0.7, 0.3, "키워드 중심"),
    (0.5, 0.5, "균형"),
    (0.3, 0.7, "의미 중심")
]

query = "휴가 사용"

for bm25_weight, vector_weight, description in weight_combinations:
    ensemble = EnsembleRetriever(
        retrievers=[bm25, vector],
        weights=[bm25_weight, vector_weight]
    )
    
    results = ensemble.invoke(query)
    
    print(f"\n=== {description} (BM25:{bm25_weight}, Vector:{vector_weight}) ===")
    for i, doc in enumerate(results[:2], 1):
        print(f"{i}. {doc.page_content}")