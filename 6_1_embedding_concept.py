# week6_01_embedding_concept.py
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 텍스트 → 벡터 변환
text = "LangChain은 LLM 프레임워크입니다"
vector = embeddings.embed_query(text)

print(f"원본 텍스트: {text}")
print(f"벡터 차원: {len(vector)}")
print(f"벡터 일부: {vector[:5]}...")  # 처음 5개만 출력
