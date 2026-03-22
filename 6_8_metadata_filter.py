# week6_08_metadata_filter.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 부서별 문서
documents = [
    Document(
        page_content="신입사원 온보딩 프로세스입니다.",
        metadata={"department": "인사", "year": 2024, "confidential": False}
    ),
    Document(
        page_content="급여 정책 및 지급 일정입니다.",
        metadata={"department": "인사", "year": 2024, "confidential": True}
    ),
    Document(
        page_content="개발 환경 설정 가이드입니다.",
        metadata={"department": "개발", "year": 2024, "confidential": False}
    ),
    Document(
        page_content="코드 리뷰 체크리스트입니다.",
        metadata={"department": "개발", "year": 2024, "confidential": False}
    ),
    Document(
        page_content="영업 전략 및 목표입니다.",
        metadata={"department": "영업", "year": 2024, "confidential": True}
    )
]

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# 필터 1: 개발팀 문서만
print("=== 개발팀 문서만 검색 ===")
dev_docs = vectorstore.similarity_search(
    "설정 방법",
    k=3,
    filter={"department": "개발"}
)
for doc in dev_docs:
    print(f"- {doc.page_content}")
    print(f"  부서: {doc.metadata['department']}\n")

# 필터 2: 비공개가 아닌 문서만
print("=== 공개 문서만 검색 ===")
public_docs = vectorstore.similarity_search(
    "프로세스",
    k=3,
    filter={"confidential": False}
)
for doc in public_docs:
    print(f"- {doc.page_content}")
    print(f"  부서: {doc.metadata['department']}\n")