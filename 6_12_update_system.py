# week6_12_update_system.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from datetime import datetime

class VersionedKnowledgeBase:
    """버전 관리 지식베이스"""
    
    def __init__(self, persist_directory="./versioned_kb"):
        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        self.persist_directory = persist_directory
        self.vectorstore = None
    
    def initialize(self):
        """초기화"""
        try:
            self.vectorstore = Chroma(
                collection_name="versioned_docs",
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
        except:
            self.vectorstore = None
    
    def add_document(self, content, metadata):
        """문서 추가 (버전 관리)"""
        # 버전 정보 추가
        metadata["version"] = metadata.get("version", 1)
        metadata["updated_at"] = datetime.now().isoformat()
        
        doc = Document(page_content=content, metadata=metadata)
        
        if self.vectorstore is None:
            # 새로 생성
            self.vectorstore = Chroma.from_documents(
                documents=[doc],
                embedding=self.embeddings,
                collection_name="versioned_docs",
                persist_directory=self.persist_directory
            )
        else:
            # 기존에 추가
            self.vectorstore.add_documents([doc])
        
        return metadata["version"]
    
    def update_document(self, doc_id, new_content, old_version):
        """문서 업데이트"""
        # 새 버전 생성
        new_version = old_version + 1
        
        metadata = {
            "doc_id": doc_id,
            "version": new_version,
            "updated_at": datetime.now().isoformat()
        }
        
        return self.add_document(new_content, metadata)
    
    def get_latest_version(self, doc_id):
        """최신 버전 조회"""
        # 모든 버전 검색
        results = self.vectorstore.similarity_search(
            "", 
            k=100,  # 충분히 큰 수
            filter={"doc_id": doc_id}
        )
        
        if not results:
            return None
        
        # 버전 번호로 정렬
        latest = max(results, key=lambda x: x.metadata.get("version", 0))
        return latest

# 테스트
print("=== 버전 관리 시스템 ===\n")

kb = VersionedKnowledgeBase()
kb.initialize()

# 문서 추가
print("1. 초기 문서 추가")
v1 = kb.add_document(
    "연차는 입사 1년 후 15일 제공됩니다.",
    {"doc_id": "vacation_policy", "version": 1}
)
print(f"   버전 {v1} 생성 완료\n")

# 문서 업데이트
print("2. 문서 업데이트")
v2 = kb.update_document(
    "vacation_policy",
    "연차는 입사 1년 후 15일 제공됩니다. 3년 이상 근속 시 추가 제공됩니다.",
    v1
)
print(f"   버전 {v2} 생성 완료\n")

# 최신 버전 조회
print("3. 최신 버전 조회")
latest = kb.get_latest_version("vacation_policy")
if latest:
    print(f"   버전: {latest.metadata['version']}")
    print(f"   내용: {latest.page_content}")
    print(f"   수정일: {latest.metadata['updated_at']}")