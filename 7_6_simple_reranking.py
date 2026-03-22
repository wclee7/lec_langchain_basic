# week7_06_simple_reranking.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0)

# 문서
documents = [
    Document(page_content="LangChain은 LLM 애플리케이션 프레임워크입니다."),
    Document(page_content="LangChain 1.0에서는 LCEL이 도입되었습니다."),
    Document(page_content="RAG는 검색 기반 생성 기법입니다."),
    Document(page_content="벡터 데이터베이스는 임베딩을 저장합니다."),
    Document(page_content="Python은 AI 개발에 인기 있는 언어입니다."),
]

vectorstore = Chroma.from_documents(documents, embeddings)

query = "LangChain의 주요 기능"

# 1단계: 초기 검색 (많이 가져오기)
initial_results = vectorstore.similarity_search(query, k=5)

print("=== 1단계: 초기 검색 결과 ===")
for i, doc in enumerate(initial_results, 1):
    print(f"{i}. {doc.page_content}")

# 2단계: LLM으로 Re-ranking
rerank_prompt = ChatPromptTemplate.from_template("""다음 문서들을 질문과의 관련도 순으로 정렬하세요.

질문: {query}

문서들:
{documents}

관련도가 높은 순서대로 번호만 출력하세요 (예: 1,3,2,5,4)
순서:""")

docs_text = "\n".join([f"{i+1}. {doc.page_content}" for i, doc in enumerate(initial_results)])

chain = rerank_prompt | llm
ranking = chain.invoke({"query": query, "documents": docs_text})

print(f"\n=== 2단계: Re-ranking 결과 ===")
print(f"순서: {ranking}")

# 순서대로 재정렬
try:
    order = [int(x.strip())-1 for x in ranking.strip().split(',')]
    reranked_results = [initial_results[i] for i in order if i < len(initial_results)]
    
    print("\n=== 최종 Re-ranked 결과 ===")
    for i, doc in enumerate(reranked_results[:3], 1):
        print(f"{i}. {doc.page_content}")
except:
    print("Re-ranking 파싱 실패, 원본 순서 유지")