# week6_03_chroma_basic.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
# from langchain_schema import Document
from langchain_core.documents import Document

# Embeddings 초기화
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 문서 준비
documents = [
    Document(
        page_content="LangChain은 LLM 애플리케이션 개발 프레임워크입니다.",
        metadata={"source": "docs", "topic": "langchain"}
    ),
    Document(
        page_content="Python은 인기 있는 프로그래밍 언어입니다.",
        metadata={"source": "docs", "topic": "python"}
    ),
    Document(
        page_content="Vector DB는 임베딩을 저장하는 데이터베이스입니다.",
        metadata={"source": "docs", "topic": "database"}
    ),
    Document(
        page_content="RAG는 검색 기반 생성 기법입니다.",
        metadata={"source": "docs", "topic": "rag"}
    )
]

# Chroma DB 생성
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="my_collection",
    persist_directory="./chroma_db"  # 저장 경로
)

print(f"✓ 벡터 저장소 생성 완료!")
print(f"✓ 저장된 문서 수: {len(documents)}")
print(f"✓ 저장 위치: ./chroma_db")