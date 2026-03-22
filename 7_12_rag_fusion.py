# week7_12_rag_fusion.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document
from collections import defaultdict

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

documents = [
    Document(page_content="LangChain은 LLM 애플리케이션 프레임워크입니다."),
    Document(page_content="LangChain은 프롬프트, 체인, 메모리를 관리합니다."),
    Document(page_content="RAG는 검색 기반 생성입니다."),
    Document(page_content="벡터 데이터베이스는 임베딩 저장소입니다."),
]

vectorstore = Chroma.from_documents(documents, embeddings)

def generate_queries(original_query, num_queries=3):
    """원본 질문을 여러 관점으로 변환"""
    prompt = f"""다음 질문을 {num_queries}가지 다른 관점으로 재작성하세요.

원본: {original_query}

재작성 (각 줄에 하나씩):
1."""
    
    response = llm.invoke(prompt)
    queries = [original_query]
    
    for line in response.split('\n'):
        clean = line.strip()
        if clean and clean[0].isdigit():
            query = clean.split('.', 1)[-1].strip()
            if query:
                queries.append(query)
    
    return queries[:num_queries+1]

def reciprocal_rank_fusion(results_list, k=60):
    """Reciprocal Rank Fusion으로 결과 통합"""
    scores = defaultdict(float)
    
    for results in results_list:
        for rank, doc in enumerate(results):
            # RRF 점수 계산
            scores[doc.page_content] += 1 / (rank + k)
    
    # 점수 순 정렬
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs

# RAG-Fusion 실행
original_query = "LangChain의 주요 기능"

print(f"원본 질문: {original_query}\n")

# 1. 다양한 질문 생성
queries = generate_queries(original_query, num_queries=3)
print("=== 생성된 질문들 ===")
for i, q in enumerate(queries, 1):
    print(f"{i}. {q}")

# 2. 각 질문으로 검색
print("\n=== 각 질문별 검색 결과 ===")
all_results = []
for i, query in enumerate(queries, 1):
    results = vectorstore.similarity_search(query, k=3)
    all_results.append(results)
    print(f"\n질문 {i}: {query}")
    for j, doc in enumerate(results, 1):
        print(f"  {j}. {doc.page_content}")

# 3. RRF로 통합
print("\n=== RAG-Fusion 최종 결과 (RRF) ===")
fused_results = reciprocal_rank_fusion(all_results)
for i, (content, score) in enumerate(fused_results, 1):
    print(f"{i}. [점수: {score:.3f}] {content}")