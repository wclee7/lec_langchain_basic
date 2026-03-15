# week5_06_directory_loader.py
from langchain_community.document_loaders import DirectoryLoader, TextLoader
import os

# 샘플 디렉토리 구조 생성
os.makedirs("company_docs", exist_ok=True)

docs = {
    "company_docs/policy.txt": "회사 정책 문서",
    "company_docs/guideline.txt": "업무 가이드라인",
    "company_docs/manual.txt": "시스템 매뉴얼"
}

for path, content in docs.items():
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

# 디렉토리 전체 로드
loader = DirectoryLoader(
    "company_docs",
    glob="**/*.txt",  # 모든 .txt 파일
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

print(f"로드된 문서 수: {len(documents)}")
for doc in documents:
    print(f"\n파일: {doc.metadata['source']}")
    print(f"내용: {doc.page_content[:100]}...")