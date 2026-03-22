# week5_13_company_doc_system.py
from langchain_community.document_loaders import (
    TextLoader,
    CSVLoader,
    DirectoryLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_schema import Document
from langchain_core.documents import Document
import os
from datetime import datetime

class CompanyDocumentLoader:
    """사내 문서 통합 로더"""
    
    def __init__(self, base_dir="company_documents"):
        self.base_dir = base_dir
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
    
    def load_all_documents(self):
        """모든 문서 로드"""
        all_docs = []
        
        # 1. 정책 문서 (텍스트)
        policy_docs = self._load_policies()
        all_docs.extend(policy_docs)
        
        # 2. 직원 정보 (CSV)
        employee_docs = self._load_employees()
        all_docs.extend(employee_docs)
        
        # 3. 기타 문서
        other_docs = self._load_others()
        all_docs.extend(other_docs)
        
        return all_docs
    
    def _load_policies(self):
        """정책 문서 로드"""
        policy_dir = os.path.join(self.base_dir, "policies")
        if not os.path.exists(policy_dir):
            return []
        
        loader = DirectoryLoader(
            policy_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        docs = loader.load()
        
        # 메타데이터 추가
        for doc in docs:
            doc.metadata.update({
                "document_type": "policy",
                "department": "인사팀",
                "loaded_at": datetime.now().isoformat()
            })
        
        return docs
    
    def _load_employees(self):
        """직원 정보 로드"""
        csv_path = os.path.join(self.base_dir, "employees.csv")
        if not os.path.exists(csv_path):
            return []
        
        loader = CSVLoader(csv_path, encoding="utf-8")
        docs = loader.load()
        
        for doc in docs:
            doc.metadata.update({
                "document_type": "employee",
                "department": "인사팀"
            })
        
        return docs
    
    def _load_others(self):
        """기타 문서"""
        # 추가 문서 타입 처리
        return []
    
    def split_documents(self, documents):
        """문서 분할"""
        return self.splitter.split_documents(documents)
    
    def get_statistics(self, documents):
        """문서 통계"""
        stats = {
            "total_documents": len(documents),
            "by_type": {},
            "total_characters": sum(len(doc.page_content) for doc in documents)
        }
        
        for doc in documents:
            doc_type = doc.metadata.get("document_type", "unknown")
            stats["by_type"][doc_type] = stats["by_type"].get(doc_type, 0) + 1
        
        return stats

# 샘플 문서 구조 생성
def create_sample_structure():
    """샘플 문서 구조 생성"""
    os.makedirs("company_documents/policies", exist_ok=True)
    
    # 정책 문서
    policies = {
        "company_documents/policies/vacation.txt": """연차 휴가 정책

1. 기본 연차
- 입사 1년 미만: 월 1개
- 입사 1년 이상: 연 15개
- 3년 이상 근속 시 2년마다 1개 추가

2. 사용 규정
- 최소 1일 전 신청
- 부서장 승인 필수
- 연말 미사용 시 소멸""",
        
        "company_documents/policies/work_hours.txt": """근무 시간 규정

1. 정규 근무 시간
- 평일: 09:00 ~ 18:00
- 점심시간: 12:00 ~ 13:00

2. 재택근무
- 주 2회까지 가능
- 사전 승인 필수
- 업무 보고 의무"""
    }
    
    for path, content in policies.items():
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    
    # 직원 정보
    import csv
    with open("company_documents/employees.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows([
            ["이름", "부서", "직위", "이메일"],
            ["김철수", "개발팀", "팀장", "kim@company.com"],
            ["이영희", "마케팅팀", "과장", "lee@company.com"],
            ["박민수", "영업팀", "대리", "park@company.com"]
        ])

# 실행
create_sample_structure()

loader = CompanyDocumentLoader()
documents = loader.load_all_documents()

print("=== 문서 로드 완료 ===")
print(f"총 문서 수: {len(documents)}")

# 통계
stats = loader.get_statistics(documents)
print(f"\n=== 문서 통계 ===")
print(f"총 문서: {stats['total_documents']}개")
print(f"총 문자 수: {stats['total_characters']:,}자")
print(f"문서 타입별:")
for doc_type, count in stats["by_type"].items():
    print(f"  - {doc_type}: {count}개")

# 문서 분할
print("\n=== 문서 분할 ===")
split_docs = loader.split_documents(documents)
print(f"분할 후 청크 수: {len(split_docs)}")

# 샘플 출력
print("\n=== 청크 샘플 ===")
for i, doc in enumerate(split_docs[:3]):
    print(f"\n청크 {i+1}:")
    print(f"내용: {doc.page_content[:100]}...")
    print(f"메타데이터: {doc.metadata}")