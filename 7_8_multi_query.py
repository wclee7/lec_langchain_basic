# week7_08_multi_query.py
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 문서
documents = [
    Document(page_content="Python은 간단하고 읽기 쉬운 문법을 가진 언어입니다."),
    Document(page_content="Python은 다양한 라이브러리를 제공합니다."),
    Document(page_content="Python은 데이터 과학 분야에서 인기가 많습니다."),
    Document(page_content="JavaScript는 웹 개발의 표준 언어입니다."),
]

vectorstore = Chroma.from_documents(documents, embeddings)
base_retriever = vectorstore.as_retriever()

# Multi-Query Retriever
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm
)

query = "Python의 장점"

# 검색
print(f"원본 질문: {query}\n")

# 내부적으로 생성된 다양한 질문들로 검색
results = multi_query_retriever.invoke(query)

print("=== Multi-Query 검색 결과 ===")
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")

# 수동으로 다각화 (설명용)
print("\n=== 질문 다각화 예시 ===")
alternative_queries = [
    "Python이 다른 언어보다 나은 점은?",
    "Python을 사용하면 어떤 이점이 있나요?",
    "Python의 강점을 알려주세요"
]

all_results = set()
for alt_query in alternative_queries:
    results = vectorstore.similarity_search(alt_query, k=2)
    for doc in results:
        all_results.add(doc.page_content)

print("다각화된 질문들로 검색한 고유 결과:")
for i, content in enumerate(all_results, 1):
    print(f"{i}. {content}")