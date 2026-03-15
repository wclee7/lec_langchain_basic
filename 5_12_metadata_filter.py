# week5_12_metadata_filter.py
from langchain_core.documents import Document

# 다양한 문서
documents = [
    Document(
        page_content="Python은 프로그래밍 언어입니다.",
        metadata={"category": "개발", "level": "초급", "language": "Python"}
    ),
    Document(
        page_content="JavaScript는 웹 개발에 사용됩니다.",
        metadata={"category": "개발", "level": "초급", "language": "JavaScript"}
    ),
    Document(
        page_content="마케팅 전략 수립 가이드입니다.",
        metadata={"category": "마케팅", "level": "중급", "language": None}
    ),
    Document(
        page_content="고급 Python 디자인 패턴입니다.",
        metadata={"category": "개발", "level": "고급", "language": "Python"}
    )
]

# 메타데이터로 필터링
def filter_documents(docs, **filters):
    """메타데이터 조건으로 문서 필터링"""
    filtered = []
    for doc in docs:
        match = True
        for key, value in filters.items():
            if doc.metadata.get(key) != value:
                match = False
                break
        if match:
            filtered.append(doc)
    return filtered

# 필터링 예시
print("=== 개발 카테고리 문서 ===")
dev_docs = filter_documents(documents, category="개발")
for doc in dev_docs:
    print(f"- {doc.page_content}")

print("\n=== Python 초급 문서 ===")
python_beginner = filter_documents(documents, language="Python", level="초급")
for doc in python_beginner:
    print(f"- {doc.page_content}")