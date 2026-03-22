# week7_10_contextual_compression.py
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0)

# 긴 문서
documents = [
    Document(
        page_content="""회사 휴가 정책 안내

1. 연차 휴가
- 입사 1년 미만: 월 1개
- 입사 1년 이상: 연 15개
- 3년 이상 근속: 2년마다 1개 추가

2. 병가
- 연 10일 제공
- 진단서 필수

3. 경조사 휴가
- 본인 결혼: 5일
- 가족 경조사: 3일

휴가 신청은 최소 1일 전까지 해야 하며, 부서장 승인이 필요합니다."""
    ),
    Document(
        page_content="""재택근무 안내

허용 범위: 주 2회
신청 방법: 전날 오후 5시까지
필수 사항:
- 업무 시작/종료 체크인
- 회의는 화상 참여
- 긴급 연락 가능해야 함

재택근무 시에도 정규 근무시간(9-6시)을 준수해야 합니다."""
    )
]

vectorstore = Chroma.from_documents(documents, embeddings)
base_retriever = vectorstore.as_retriever()

# Compressor 설정
compressor = LLMChainExtractor.from_llm(llm)

# Contextual Compression Retriever
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

query = "연차는 몇 개인가요?"

# 기본 검색
print("=== 기본 검색 (압축 전) ===")
base_results = base_retriever.invoke(query)
for doc in base_results:
    print(f"\n{doc.page_content}\n")
    print(f"길이: {len(doc.page_content)} 문자")

# 압축된 검색
print("\n=== 압축된 검색 (관련 부분만) ===")
compressed_results = compression_retriever.invoke(query)
for doc in compressed_results:
    print(f"\n{doc.page_content}\n")
    print(f"길이: {len(doc.page_content)} 문자")