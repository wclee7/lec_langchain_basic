# week5_02_text_loader.py
from langchain_community.document_loaders import TextLoader

# 텍스트 파일 로드
loader = TextLoader("조직도_및_복지.txt", encoding="utf-8")
documents = loader.load()

print(f"로드된 문서 수: {len(documents)}")
print(f"문서 내용 미리보기:\n{documents[0].page_content[:200]}...")
print(f"메타데이터: {documents[0].metadata}")