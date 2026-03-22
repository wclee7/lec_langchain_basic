# week7_14_advanced_rag_system.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class AdvancedRAGSystem:
    """고급 RAG 시스템"""
    
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        self.llm = OllamaLLM(model="qwen3:1.7b", temperature=0.3)
        self.vectorstore = None
        self.retriever = None
        
    def build_knowledge_base(self, documents):
        """지식베이스 구축"""
        # 1. Vector Store
        self.vectorstore = Chroma.from_documents(
            documents,
            self.embeddings
        )
        
        # 2. Hybrid Retriever (BM25 + Vector)
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = 5
        
        vector_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )
        
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.4, 0.6]  # Vector에 더 높은 가중치
        )
        
        # 3. Contextual Compression
        compressor = LLMChainExtractor.from_llm(self.llm)
        
        self.retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=ensemble_retriever
        )
        
    def multi_query_search(self, query, num_variations=2):
        """Multi-Query 검색"""
        # 질문 변형 생성
        prompt = f"""다음 질문을 {num_variations}가지 방식으로 재표현하세요.

원본: {query}

재표현 (각 줄에 하나씩):
1."""
        
        response = self.llm.invoke(prompt)
        queries = [query]
        
        for line in response.split('\n'):
            clean = line.strip()
            if clean and clean[0].isdigit():
                q = clean.split('.', 1)[-1].strip()
                if q:
                    queries.append(q)
        
        # 각 질문으로 검색
        all_docs = []
        seen = set()
        
        for q in queries[:num_variations+1]:
            results = self.retriever.invoke(q)
            for doc in results:
                if doc.page_content not in seen:
                    all_docs.append(doc)
                    seen.add(doc.page_content)
        
        return all_docs[:5]  # 최대 5개
    
    def answer_question(self, query):
        """질문에 답변"""
        # 문서 검색
        docs = self.multi_query_search(query)
        
        if not docs:
            return "관련 문서를 찾을 수 없습니다."
        
        # 컨텍스트 생성
        context = "\n\n".join([
            f"문서 {i+1}: {doc.page_content}"
            for i, doc in enumerate(docs)
        ])
        
        # 답변 생성
        template = """다음 문서들을 참고하여 질문에 답변하세요.

{context}

질문: {question}

답변 (정확하고 간결하게):"""
        
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()
        
        answer = chain.invoke({
            "context": context,
            "question": query
        })
        
        return {
            "answer": answer,
            "sources": docs,
            "num_sources": len(docs)
        }

# 테스트
print("=== 고급 RAG 시스템 구축 ===\n")

# 샘플 문서
documents = [
    Document(
        page_content="연차 휴가는 입사 1년 후부터 연 15일이 제공됩니다. 3년 이상 근속 시 2년마다 1일씩 추가됩니다.",
        metadata={"category": "휴가", "doc_id": "policy_001"}
    ),
    Document(
        page_content="재택근무는 주 2회까지 가능하며, 전날 오후 5시까지 신청해야 합니다.",
        metadata={"category": "근무", "doc_id": "policy_002"}
    ),
    Document(
        page_content="병가는 연 10일까지 사용 가능하며, 진단서 제출이 필요합니다.",
        metadata={"category": "휴가", "doc_id": "policy_003"}
    ),
    Document(
        page_content="회의실 예약은 사내 시스템에서 최소 1시간 전까지 해야 합니다.",
        metadata={"category": "시설", "doc_id": "policy_004"}
    ),
]

# 시스템 초기화
rag_system = AdvancedRAGSystem()
rag_system.build_knowledge_base(documents)

print("✓ 지식베이스 구축 완료\n")

# 질문 테스트
questions = [
    "휴가는 몇 일 쓸 수 있나요?",
    "재택근무 규정이 어떻게 되나요?",
    "회의실을 예약하려면?"
]

for i, question in enumerate(questions, 1):
    print(f"{'='*70}")
    print(f"질문 {i}: {question}")
    print(f"{'='*70}\n")
    
    result = rag_system.answer_question(question)
    
    print(f"답변:\n{result['answer']}\n")
    print(f"참조 문서 ({result['num_sources']}개):")
    for j, doc in enumerate(result['sources'], 1):
        print(f"  {j}. {doc.page_content[:80]}...")
    print()