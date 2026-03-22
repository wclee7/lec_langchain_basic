# week7_07_score_reranking.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0)

documents = [
    Document(page_content="연차는 입사 1년 후 15일입니다."),
    Document(page_content="병가는 10일 제공됩니다."),
    Document(page_content="재택근무는 주 2회 가능합니다."),
    Document(page_content="회의실 예약은 1시간 전까지입니다."),
]

vectorstore = Chroma.from_documents(documents, embeddings)

query = "휴가 정책"

# 점수와 함께 검색
results_with_scores = vectorstore.similarity_search_with_score(query, k=4)

print("=== 초기 검색 (거리 점수) ===")
for doc, score in results_with_scores:
    print(f"점수: {score:.4f} - {doc.page_content}")

# 관련도 계산 (LLM 활용)
def calculate_relevance(query, doc_content):
    """LLM으로 관련도 점수 계산 (0-10)"""
    prompt = f"""질문과 문서의 관련도를 0-10 점수로 평가하세요.
10: 매우 관련 있음
5: 보통
0: 전혀 관련 없음

질문: {query}
문서: {doc_content}

점수만 숫자로 출력하세요:"""
    
    try:
        score = llm.invoke(prompt).strip()
        return float(score)
    except:
        return 5.0

# Re-ranking
print("\n=== Re-ranking (LLM 관련도 점수) ===")
scored_docs = []
for doc, _ in results_with_scores:
    relevance = calculate_relevance(query, doc.page_content)
    scored_docs.append((doc, relevance))

# 점수 순 정렬
scored_docs.sort(key=lambda x: x[1], reverse=True)

for doc, score in scored_docs:
    print(f"점수: {score:.1f}/10 - {doc.page_content}")