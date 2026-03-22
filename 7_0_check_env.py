# week7_00_check_environment.py
"""Week 7 환경 확인"""

packages = {
    "chromadb": "벡터 저장소",
    "langchain_ollama": "Ollama 통합",
    "rank_bm25": "키워드 검색 (BM25)"
}

print("=== Week 7 패키지 확인 ===\n")

for package, purpose in packages.items():
    try:
        __import__(package)
        print(f"✓ {package}: 설치됨 ({purpose})")
    except ImportError:
        print(f"✗ {package}: 설치 필요 ({purpose})")
        
# Ollama 연결 테스트
try:
    from langchain_ollama import OllamaEmbeddings
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    test_vector = embeddings.embed_query("테스트")
    print(f"\n✓ Ollama 연결 성공 (벡터 차원: {len(test_vector)})")
except Exception as e:
    print(f"\n✗ Ollama 연결 실패: {e}")