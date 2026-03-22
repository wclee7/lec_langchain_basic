# week5_14_searchable_system.py
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import re

class SearchableDocumentSystem:
    """검색 가능한 문서 시스템"""
    
    def __init__(self):
        self.documents = []
        self.chunks = []
    
    def load_documents(self, directory):
        """문서 로드"""
        loader = DirectoryLoader(
            directory,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        self.documents = loader.load()
        
        # 분할
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50
        )
        self.chunks = splitter.split_documents(self.documents)
        
        return len(self.chunks)
    
    def keyword_search(self, keyword):
        """키워드 검색"""
        results = []
        for i, chunk in enumerate(self.chunks):
            if keyword.lower() in chunk.page_content.lower():
                results.append({
                    "chunk_id": i,
                    "content": chunk.page_content,
                    "metadata": chunk.metadata,
                    "relevance": chunk.page_content.lower().count(keyword.lower())
                })
        
        # 관련도순 정렬
        results.sort(key=lambda x: x["relevance"], reverse=True)
        return results
    
    def metadata_search(self, **filters):
        """메타데이터 검색"""
        results = []
        for i, chunk in enumerate(self.chunks):
            match = True
            for key, value in filters.items():
                if chunk.metadata.get(key) != value:
                    match = False
                    break
            if match:
                results.append({
                    "chunk_id": i,
                    "content": chunk.page_content,
                    "metadata": chunk.metadata
                })
        return results
    
    def get_document_by_source(self, source):
        """출처별 문서 조회"""
        results = []
        for chunk in self.chunks:
            if source in chunk.metadata.get("source", ""):
                results.append(chunk.page_content)
        return results

# 테스트
system = SearchableDocumentSystem()

# 문서 로드
chunk_count = system.load_documents("company_documents/policies")
print(f"로드된 청크: {chunk_count}개\n")

# 키워드 검색
print("=== '연차' 키워드 검색 ===")
results = system.keyword_search("연차")
for i, result in enumerate(results[:3]):
    print(f"\n결과 {i+1} (관련도: {result['relevance']})")
    print(f"내용: {result['content'][:150]}...")
    print(f"출처: {result['metadata']['source']}")

# 메타데이터 검색
print("\n=== 문서 타입별 검색 ===")
policy_docs = system.metadata_search(document_type="policy")
print(f"정책 문서: {len(policy_docs)}개")