# week6_02_why_embedding.py
from langchain_ollama import OllamaEmbeddings
import numpy as np

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 의미가 비슷한 문장들
sentences = [
    "강아지가 공원에서 뛰어놀고 있어요",
    "개가 공원에서 놀고 있습니다",
    "고양이가 집에서 자고 있어요",
    "파이썬은 프로그래밍 언어입니다"
]

# 각 문장을 벡터로 변환
vectors = [embeddings.embed_query(sent) for sent in sentences]

# 코사인 유사도 계산
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

# 첫 번째 문장과 나머지 문장들의 유사도
print("=== 문장 유사도 ===")
print(f"기준 문장: {sentences[0]}\n")

for i in range(1, len(sentences)):
    similarity = cosine_similarity(vectors[0], vectors[i])
    print(f"문장 {i+1}: {sentences[i]}")
    print(f"유사도: {similarity:.4f}\n")