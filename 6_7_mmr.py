# week6_07_mmr_search.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 유사한 문서들
documents = [
    Document(page_content="Python 프로그래밍 기초 강좌입니다."),
    Document(page_content="Python 입문자를 위한 튜토리얼입니다."),
    Document(page_content="Python 기본 문법을 배웁니다."),
    Document(page_content="JavaScript 웹 개발 강좌입니다."),
    Document(page_content="데이터베이스 SQL 기초입니다.")
]

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

query = "Python 학습 자료"

# 일반 유사도 검색 (비슷한 문서만)
print("=== 일반 유사도 검색 ===")
similar_docs = vectorstore.similarity_search(query, k=3)
for i, doc in enumerate(similar_docs, 1):
    print(f"{i}. {doc.page_content}")

# MMR 검색 (다양성 고려)
print("\n=== MMR 검색 (다양성 고려) ===")
mmr_docs = vectorstore.max_marginal_relevance_search(
    query, 
    k=3,
    fetch_k=5  # 먼저 5개 가져온 후 다양한 3개 선택
)
for i, doc in enumerate(mmr_docs, 1):
    print(f"{i}. {doc.page_content}")