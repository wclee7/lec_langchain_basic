# week5_11_metadata.py
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 메타데이터가 있는 문서 생성
documents = [
    Document(
        page_content="2024년 1분기 매출은 100억원입니다.",
        metadata={
            "source": "재무보고서",
            "quarter": "Q1",
            "year": 2024,
            "department": "재무팀",
            "author": "김재무"
        }
    ),
    Document(
        page_content="2024년 2분기 매출은 120억원입니다.",
        metadata={
            "source": "재무보고서",
            "quarter": "Q2",
            "year": 2024,
            "department": "재무팀",
            "author": "김재무"
        }
    )
]

# 분할 시 메타데이터 유지
splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=10)
split_docs = splitter.split_documents(documents)

print(f"분할된 청크 수: {len(split_docs)}")
for i, doc in enumerate(split_docs):
    print(f"\n청크 {i+1}:")
    print(f"내용: {doc.page_content}")
    print(f"메타데이터: {doc.metadata}")