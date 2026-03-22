# week8_06_rag_agent.py
"""검색 기반 Agent"""

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOllama(model="qwen3:1.7b", temperature=0)
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 지식베이스 구축
documents = [
    Document(
        page_content="연차 휴가는 입사 1년 후부터 연 15일이 제공됩니다.",
        metadata={"category": "휴가"}
    ),
    Document(
        page_content="재택근무는 주 2회까지 가능하며, 전날 오후 5시까지 신청해야 합니다.",
        metadata={"category": "근무"}
    ),
    Document(
        page_content="회의실 예약은 사내 시스템에서 최소 1시간 전까지 해야 합니다.",
        metadata={"category": "시설"}
    ),
    Document(
        page_content="병가는 연 10일까지 사용 가능하며, 진단서 제출이 필요합니다.",
        metadata={"category": "휴가"}
    )
]

vectorstore = Chroma.from_documents(documents, embeddings)

# 검색 도구
@tool
def search_documents(query: str) -> str:
    """회사 문서를 검색합니다.
    
    Args:
        query: 검색할 키워드
    """
    results = vectorstore.similarity_search(query, k=2)
    if results:
        return "\n\n".join([doc.page_content for doc in results])
    return "관련 문서를 찾을 수 없습니다."

# 간단한 QA Agent
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 회사 정책 안내 AI입니다.

질문에 답변하기 위해 먼저 search_documents 도구로 관련 문서를 찾으세요.

응답 형식:
1. 필요한 경우 "SEARCH: 검색어" 형태로 검색 요청
2. 검색 결과를 받으면 이를 바탕으로 답변"""),
    ("user", "{question}\n\n검색 결과: {search_results}")
])

def answer_question(question: str):
    """질문에 답변"""
    print(f"질문: {question}\n")
    
    # 1. 검색
    print("🔍 문서 검색 중...")
    search_results = search_documents.invoke(question)
    print(f"검색 결과:\n{search_results}\n")
    
    # 2. 답변 생성
    print("💡 답변 생성 중...")
    chain = qa_prompt | llm
    response = chain.invoke({
        "question": question,
        "search_results": search_results
    })
    
    answer = response.content
    print(f"답변:\n{answer}\n")
    
    return answer

# 실행
print("=== RAG Agent ===\n")

questions = [
    "휴가는 몇 일 사용할 수 있나요?",
    "재택근무는 어떻게 하나요?",
    "회의실을 예약하려면 언제까지 해야 하나요?"
]

for q in questions:
    print("="*70)
    answer_question(q)
    print()
