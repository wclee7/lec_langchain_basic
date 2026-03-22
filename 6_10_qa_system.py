# week6_10_qa_system.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 지식베이스 구축
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0.3)

documents = [
    Document(
        page_content="연차는 입사 1년 후부터 연 15일 제공됩니다. 월 1일씩 사용 가능합니다.",
        metadata={"source": "인사 정책"}
    ),
    Document(
        page_content="재택근무는 주 2회까지 가능하며, 전날 오후 5시까지 신청해야 합니다.",
        metadata={"source": "근무 규정"}
    ),
    Document(
        page_content="회의실 예약은 사내 시스템에서 최소 1시간 전에 해야 합니다.",
        metadata={"source": "시설 관리"}
    )
]

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# Retriever 생성
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# QA 프롬프트
template = """다음 문서를 참고하여 질문에 답변하세요.

문서:
{context}

질문: {question}

답변: 문서 내용을 바탕으로 정확하고 간결하게 답변하세요."""

prompt = ChatPromptTemplate.from_template(template)

# RAG 체인
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 질문 테스트
questions = [
    "연차는 언제부터 사용할 수 있나요?",
    "재택근무 신청은 언제까지 해야 하나요?",
    "회의실을 급하게 예약하려면 어떻게 하나요?"
]

print("=== RAG 기반 QA 시스템 ===\n")

for i, question in enumerate(questions, 1):
    print(f"[질문 {i}] {question}")
    
    # 관련 문서 확인
    docs = retriever.invoke(question)
    print(f"참조 문서: {[doc.metadata['source'] for doc in docs]}")
    
    # 답변 생성
    answer = rag_chain.invoke(question)
    print(f"답변: {answer}\n")
    print("-" * 70 + "\n")