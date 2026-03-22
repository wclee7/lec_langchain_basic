# week6_09_knowledge_base.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime
import os

class CompanyKnowledgeBase:
    """사내 지식베이스 시스템"""
    
    def __init__(self, persist_directory="./company_kb"):
        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        self.persist_directory = persist_directory
        self.vectorstore = None
        
    def create_from_documents(self, documents):
        """문서로부터 지식베이스 생성"""
        # 텍스트 분할
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        split_docs = splitter.split_documents(documents)
        
        # 벡터 저장소 생성
        self.vectorstore = Chroma.from_documents(
            documents=split_docs,
            embedding=self.embeddings,
            collection_name="company_knowledge",
            persist_directory=self.persist_directory
        )
        
        return len(split_docs)
    
    def load_existing(self):
        """기존 지식베이스 로드"""
        if os.path.exists(self.persist_directory):
            self.vectorstore = Chroma(
                collection_name="company_knowledge",
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
            return True
        return False
    
    def search(self, query, k=3, filters=None):
        """검색"""
        if not self.vectorstore:
            raise ValueError("지식베이스가 초기화되지 않았습니다.")
        
        if filters:
            results = self.vectorstore.similarity_search(
                query, k=k, filter=filters
            )
        else:
            results = self.vectorstore.similarity_search(query, k=k)
        
        return results
    
    def search_with_score(self, query, k=3):
        """점수와 함께 검색"""
        if not self.vectorstore:
            raise ValueError("지식베이스가 초기화되지 않았습니다.")
        
        return self.vectorstore.similarity_search_with_score(query, k=k)
    
    def add_documents(self, documents):
        """문서 추가"""
        if not self.vectorstore:
            raise ValueError("지식베이스가 초기화되지 않았습니다.")
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        split_docs = splitter.split_documents(documents)
        
        self.vectorstore.add_documents(split_docs)
        return len(split_docs)
    
    def get_stats(self):
        """통계 정보"""
        if not self.vectorstore:
            return {"status": "not_initialized"}
        
        collection = self.vectorstore._collection
        return {
            "total_documents": collection.count(),
            "persist_directory": self.persist_directory
        }

# 샘플 문서 생성
def create_sample_documents():
    """샘플 회사 문서"""
    return [
        Document(
            page_content="""연차 휴가 정책
            
입사 1년 미만: 월 1개
입사 1년 이상: 연 15개
3년 이상 근속: 2년마다 1개 추가

사용 규정:
- 최소 1일 전 신청
- 부서장 승인 필수
- 연말 미사용 시 소멸""",
            metadata={
                "title": "연차 휴가 정책",
                "category": "인사",
                "department": "인사팀",
                "created_at": "2024-01-15",
                "confidential": False
            }
        ),
        Document(
            page_content="""재택근무 규정

허용 범위: 주 2회까지
신청 방법: 전날 오후 5시까지 시스템 신청
필수 사항:
- 업무 시작/종료 시 메신저 체크인
- 회의는 화상으로 참여
- 긴급 연락 가능해야 함""",
            metadata={
                "title": "재택근무 규정",
                "category": "근무",
                "department": "인사팀",
                "created_at": "2024-02-01",
                "confidential": False
            }
        ),
        Document(
            page_content="""개발 환경 설정 가이드

1. Git 설정
- Repository: https://github.com/company/project
- Branch 전략: Git Flow

2. 개발 도구
- IDE: VS Code 권장
- Python: 3.10 이상
- Docker: 필수 설치

3. 코드 리뷰
- PR은 최소 2명 승인 필요
- 테스트 커버리지 80% 이상""",
            metadata={
                "title": "개발 환경 설정",
                "category": "개발",
                "department": "개발팀",
                "created_at": "2024-01-20",
                "confidential": False
            }
        ),
        Document(
            page_content="""회의실 예약 규정

예약 방법:
- 사내 시스템을 통해 예약
- 최소 1시간 전 예약 필요

회의실 종류:
- 소회의실 (4인): 3개
- 중회의실 (8인): 2개
- 대회의실 (20인): 1개

주의사항:
- 사용 후 정리 필수
- 노쇼 3회 시 예약 제한""",
            metadata={
                "title": "회의실 예약 규정",
                "category": "시설",
                "department": "총무팀",
                "created_at": "2024-01-10",
                "confidential": False
            }
        )
    ]

# 실행
print("=== 사내 지식베이스 구축 ===\n")

# 1. 지식베이스 생성
kb = CompanyKnowledgeBase()
documents = create_sample_documents()
chunk_count = kb.create_from_documents(documents)

print(f"✓ 지식베이스 생성 완료")
print(f"✓ 문서 수: {len(documents)}")
print(f"✓ 청크 수: {chunk_count}")

# 2. 통계 확인
stats = kb.get_stats()
print(f"\n=== 통계 ===")
print(f"총 저장 문서: {stats['total_documents']}개")
print(f"저장 위치: {stats['persist_directory']}")

# 3. 검색 테스트
print("\n=== 검색 테스트 ===\n")

queries = [
    "휴가는 어떻게 사용하나요?",
    "재택근무 가능한가요?",
    "개발 환경은 어떻게 설정하나요?",
    "회의실을 예약하려면?"
]

for query in queries:
    print(f"질문: {query}")
    results = kb.search(query, k=2)
    
    for i, doc in enumerate(results, 1):
        print(f"  {i}. [{doc.metadata['title']}]")
        print(f"     {doc.page_content[:100]}...")
    print()