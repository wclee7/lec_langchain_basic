from langchain_community.document_loaders import WebBaseLoader

# SSL 인증서 검증을 비활성화하는 옵션 추가
loader = WebBaseLoader(
    "https://www.parucnc.com",
    requests_kwargs={"verify": False}
)

documents = loader.load()

print(f"로드된 문서 수: {len(documents)}")
print(f"내용 길이: {len(documents[0].page_content)} 문자")
print(f"내용 미리보기:\n{documents[0].page_content[:300]}...")