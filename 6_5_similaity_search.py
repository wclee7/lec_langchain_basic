# week6_05_similarity_search.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 샘플 문서 (회사 정책)
documents = [
    Document(
        page_content="연차 휴가는 입사 1년 후부터 연 15일이 제공됩니다.",
        metadata={"category": "휴가", "department": "인사"}
    ),
    Document(
        page_content="재택근무는 주 2회까지 가능하며 사전 승인이 필요합니다.",
        metadata={"category": "근무", "department": "인사"}
    ),
    Document(
        page_content="점심시간은 12시부터 1시까지이며 자유롭게 사용 가능합니다.",
        metadata={"category": "근무", "department": "인사"}
    ),
    Document(
        page_content="회사 차량 예약은 전날 오후 5시까지 신청해야 합니다.",
        metadata={"category": "차량", "department": "총무"}
    ),
    Document(
        page_content="회의실 예약은 사내 시스템을 통해 가능합니다.",
        metadata={"category": "시설", "department": "총무"}
    )
]

# 벡터 저장소 생성
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="company_policy"
)

# 유사도 검색
query = "휴가는 어떻게 사용하나요?"
results = vectorstore.similarity_search(query, k=3)

print(f"질문: {query}\n")
print("=== 관련 문서 ===")
for i, doc in enumerate(results, 1):
    print(f"\n{i}. {doc.page_content}")
    print(f"   카테고리: {doc.metadata['category']}")