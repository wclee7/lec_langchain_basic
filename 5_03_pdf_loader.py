# week5_03_pdf_loader.py
from langchain_community.document_loaders import PyPDFLoader

# PDF 로더  - ppt 파일로 pdf 파일을 만들어 사용 
loader = PyPDFLoader("조직도_및_복지.pdf")   
documents = loader.load()

print(f"총 페이지 수: {len(documents)}")

# 각 페이지 확인
for i, doc in enumerate(documents):
    print(f"\n=== 페이지 {i+1} ===")
    print(f"내용: {doc.page_content[:150]}...")
    print(f"메타데이터: {doc.metadata}")