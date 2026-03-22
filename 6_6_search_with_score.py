# week6_06_search_with_score.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 기술 문서
documents = [
    Document(page_content="Python은 데이터 분석에 널리 사용됩니다."),
    Document(page_content="JavaScript는 웹 개발의 필수 언어입니다."),
    Document(page_content="SQL은 데이터베이스 쿼리 언어입니다."),
    Document(page_content="Docker는 컨테이너 기술입니다."),
    Document(page_content="Git은 버전 관리 시스템입니다.")
]

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# 점수와 함께 검색
query = "데이터 분석 도구"
results = vectorstore.similarity_search_with_score(query, k=3)

print(f"질문: {query}\n")
print("=== 검색 결과 (점수 포함) ===")
for i, (doc, score) in enumerate(results, 1):
    print(f"\n{i}. {doc.page_content}")
    print(f"   유사도 점수: {score:.4f}")
    print(f"   (낮을수록 유사함)")