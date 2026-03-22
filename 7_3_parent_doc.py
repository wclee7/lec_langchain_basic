# week7_03_parent_document_retriever.py

# 1. 최신 표준 Import 경로
# from langchain_community.retrievers import ParentDocumentRetriever
# ✅ LangChain 1.2 기준 정확한 경로
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.stores import InMemoryStore
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# 2. 임베딩 모델 설정
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 3. 샘플 긴 문서 (부모 문서)
parent_documents = [
    Document(
        page_content="""LangChain 소개

LangChain은 대규모 언어 모델(LLM)을 활용한 애플리케이션 개발 프레임워크입니다.

주요 기능:
1. 프롬프트 관리: 재사용 가능한 템플릿
2. 체인 구성: 복잡한 워크플로우 구축
3. 메모리 관리: 대화 컨텍스트 유지
4. RAG 구현: 문서 기반 질의응답

LangChain을 사용하면 AI 애플리케이션을 빠르게 개발할 수 있습니다.""",
        metadata={"source": "langchain_intro.md"}
    )
]

# 4. 문서 분할기 설정
# 자식 청크: 100자 단위 (검색용, 벡터DB에 들어감)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=50)
# 부모 청크: 400자 단위 (맥락 제공용, 메모리에 들어감)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

# 5. 저장소 준비
# VectorStore는 검색을 위해 자식 청크의 벡터(숫자)를 저장합니다.
vectorstore = Chroma(
    collection_name="split_parents",
    embedding_function=embeddings
)
# InMemoryStore는 답변을 위해 부모 청크(원본 텍스트)를 저장합니다.
store = InMemoryStore()

# 6. 리트리버 결합
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

# 7. 문서 추가 (이 과정에서 자동으로 자식/부모가 쪼개져서 각 저장소에 들어갑니다)
retriever.add_documents(parent_documents)

# 8. 검색 테스트
query = "프롬프트 관리"
results = retriever.invoke(query)

# 9. 결과 출력
print(f"질문: {query}\n")
print("=== 검색 결과 (부모 문서 반환) ===\n")
for i, doc in enumerate(results, 1):
    print(f"[{i}번 결과]")
    print(f"{doc.page_content}\n")
    print(f"   💡 (작은 청크로 정확히 검색한 뒤, 이렇게 큰 컨텍스트를 통째로 가져옵니다)\n")