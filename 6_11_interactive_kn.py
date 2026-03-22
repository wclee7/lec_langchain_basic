# week6_11_interactive_kb.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class InteractiveKnowledgeBase:
    """대화형 지식베이스"""
    
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        self.llm = OllamaLLM(model="qwen3:1.7b", temperature=0.5)
        self.vectorstore = None
        self.retriever = None
        self.rag_chain = None
    
    def initialize(self, vectorstore_path="./company_kb"):
        """초기화"""
        # 벡터 저장소 로드
        self.vectorstore = Chroma(
            collection_name="company_knowledge",
            embedding_function=self.embeddings,
            persist_directory=vectorstore_path
        )
        
        # Retriever 설정
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )
        
        # RAG 체인 구성
        template = """당신은 회사의 AI 어시스턴트입니다.
다음 문서를 참고하여 직원의 질문에 답변하세요.

참고 문서:
{context}

직원 질문: {question}

답변 (친절하고 정확하게):"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        def format_docs(docs):
            return "\n\n".join(
                f"[{doc.metadata.get('title', '문서')}]\n{doc.page_content}"
                for doc in docs
            )
        
        self.rag_chain = (
            {"context": self.retriever | format_docs, 
             "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
    
    def ask(self, question):
        """질문하기"""
        if not self.rag_chain:
            return "지식베이스가 초기화되지 않았습니다."
        
        # 관련 문서 찾기
        docs = self.retriever.invoke(question)
        
        # 답변 생성
        answer = self.rag_chain.invoke(question)
        
        return {
            "answer": answer,
            "sources": [
                {
                    "title": doc.metadata.get("title", "문서"),
                    "category": doc.metadata.get("category", "미분류")
                }
                for doc in docs
            ]
        }
    
    def chat(self):
        """대화형 인터페이스"""
        print("=== 회사 지식베이스 챗봇 ===")
        print("궁금한 것을 질문하세요. (종료: 'quit')\n")
        
        while True:
            question = input("직원: ")
            
            if question.lower() in ['quit', 'exit', '종료']:
                print("챗봇을 종료합니다.")
                break
            
            result = self.ask(question)
            
            print(f"\nAI: {result['answer']}")
            print(f"\n참고 문서: {', '.join([s['title'] for s in result['sources']])}")
            print("-" * 70 + "\n")

# 사용 예시 (비대화형 테스트)
kb = InteractiveKnowledgeBase()
kb.initialize()

test_questions = [
    "휴가 사용 방법을 알려주세요",
    "재택근무는 어떻게 하나요?",
    "회의실을 예약하고 싶어요"
]

print("=== 자동 테스트 모드 ===\n")
for question in test_questions:
    print(f"질문: {question}")
    result = kb.ask(question)
    print(f"답변: {result['answer']}")
    print(f"출처: {[s['title'] for s in result['sources']]}\n")