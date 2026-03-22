# week6_04_chroma_load.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 기존 벡터 저장소 로드
vectorstore = Chroma(
    collection_name="my_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 저장된 문서 수 확인
collection = vectorstore._collection
print(f"저장된 문서 수: {collection.count()}")

# 샘플 문서 조회
results = vectorstore.similarity_search("LangChain", k=2)
print("\n=== 검색 결과 ===")
for i, doc in enumerate(results, 1):
    print(f"\n문서 {i}:")
    print(f"내용: {doc.page_content}")
    print(f"메타데이터: {doc.metadata}")