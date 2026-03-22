# week7_02_self_query_retriever.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 문서 (다양한 메타데이터)
documents = [
    Document(
        page_content="LangChain 1.0 릴리즈 노트입니다.",
        metadata={"year": 2024, "category": "release", "importance": "high"}
    ),
    Document(
        page_content="LangChain 프롬프트 엔지니어링 가이드입니다.",
        metadata={"year": 2023, "category": "tutorial", "importance": "medium"}
    ),
    Document(
        page_content="LangChain RAG 구현 예제입니다.",
        metadata={"year": 2024, "category": "tutorial", "importance": "high"}
    ),
    Document(
        page_content="LangChain 0.x에서 1.0 마이그레이션 가이드입니다.",
        metadata={"year": 2024, "category": "migration", "importance": "high"}
    )
]

vectorstore = Chroma.from_documents(documents, embeddings)

# 메타데이터 필터를 사용한 검색
print("=== 메타데이터 필터 검색 ===\n")

# 2024년 문서만
query = "LangChain 튜토리얼"
results = vectorstore.similarity_search(
    query, 
    k=3,
    filter={"year": 2024}
)

print(f"질문: {query} (2024년만)\n")
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")
    print(f"   연도: {doc.metadata['year']}, 카테고리: {doc.metadata['category']}\n")

# 중요도가 high인 문서만
results2 = vectorstore.similarity_search(
    query,
    k=3,
    filter={"importance": "high"}
)

print(f"\n질문: {query} (중요도 high만)\n")
for i, doc in enumerate(results2, 1):
    print(f"{i}. {doc.page_content}")
    print(f"   중요도: {doc.metadata['importance']}\n")