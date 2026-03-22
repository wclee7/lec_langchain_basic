# week7_11_embedding_filter.py
from langchain_classic.retrievers.document_compressors import EmbeddingsFilter
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 문서 (일부는 관련 없음)
documents = [
    Document(page_content="Python은 프로그래밍 언어입니다."),
    Document(page_content="Python은 데이터 분석에 좋습니다."),
    Document(page_content="날씨가 좋습니다."),  # 관련 없음
    Document(page_content="Python 라이브러리는 풍부합니다."),
    Document(page_content="점심 메뉴는 파스타입니다."),  # 관련 없음
]

vectorstore = Chroma.from_documents(documents, embeddings)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Embedding 기반 필터 (유사도 임계값)
embeddings_filter = EmbeddingsFilter(
    embeddings=embeddings,
    similarity_threshold=0.67  # 임계값 이하는 제거
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=embeddings_filter,
    base_retriever=base_retriever
)

query = "Python 프로그래밍"

print("=== 기본 검색 (필터 전) ===")
base_results = base_retriever.invoke(query)
for i, doc in enumerate(base_results, 1):
    print(f"{i}. {doc.page_content}")

print("\n=== 필터된 검색 (관련도 높은 것만) ===")
filtered_results = compression_retriever.invoke(query)
for i, doc in enumerate(filtered_results, 1):
    print(f"{i}. {doc.page_content}")