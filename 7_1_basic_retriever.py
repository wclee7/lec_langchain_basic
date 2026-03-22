# week7_01_basic_retriever.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 샘플 문서
documents = [
    Document(
        page_content="Python은 1991년 귀도 반 로섬이 개발한 프로그래밍 언어입니다.",
        metadata={"language": "Python", "year": 1991, "topic": "역사"}
    ),
    Document(
        page_content="Python은 데이터 분석, 웹 개발, AI 개발에 널리 사용됩니다.",
        metadata={"language": "Python", "topic": "활용"}
    ),
    Document(
        page_content="JavaScript는 1995년 브렌단 아이크가 개발한 언어입니다.",
        metadata={"language": "JavaScript", "year": 1995, "topic": "역사"}
    ),
    Document(
        page_content="JavaScript는 웹 브라우저에서 동작하는 프로그래밍 언어입니다.",
        metadata={"language": "JavaScript", "topic": "활용"}
    )
]

# 벡터 저장소
vectorstore = Chroma.from_documents(documents, embeddings)

# Retriever 생성
retriever = vectorstore.as_retriever(
    search_type="similarity",  # 유사도 검색
    search_kwargs={
        "k": 2,
        "filter": {
            "language": "Python"  # 언어 필터
        }                   
    }     # 상위 2개
)

# 검색
query = "데이터 분석 에 사용하는 언어"
results = retriever.invoke(query)

print(f"질문: {query}\n")
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")
    print(f"   메타: {doc.metadata}\n")