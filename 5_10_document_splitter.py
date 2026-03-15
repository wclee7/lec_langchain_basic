# week5_10_document_splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# 문서 로드
with open("long_document.txt", "w", encoding="utf-8") as f:
    f.write("""회사 규정 1조: 근무 시간은 오전 9시부터 오후 6시까지입니다.

회사 규정 2조: 점심시간은 12시부터 1시까지입니다.

회사 규정 3조: 연차는 입사일 기준으로 부여됩니다.

회사 규정 4조: 재택근무는 주 2회까지 가능합니다.""")

loader = TextLoader("long_document.txt", encoding="utf-8")
documents = loader.load()

# 문서 분할
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

split_docs = splitter.split_documents(documents)

print(f"원본 문서 수: {len(documents)}")
print(f"분할 후 청크 수: {len(split_docs)}")

for i, doc in enumerate(split_docs):
    print(f"\n=== 청크 {i+1} ===")
    print(f"내용: {doc.page_content}")
    print(f"메타데이터: {doc.metadata}")