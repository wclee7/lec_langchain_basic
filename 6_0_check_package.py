# week6_00_check_packages.py
"""Week 6 환경 확인"""

packages = {
    "chromadb": "벡터 저장소",
    "langchain_ollama": "Ollama 통합",
    "langchain_community": "커뮤니티 통합"
}

print("=== Week 6 패키지 확인 ===\n")
all_ok = True

for package, purpose in packages.items():
    try:
        __import__(package)
        print(f"✓ {package}: 설치됨 ({purpose})")
    except ImportError:
        print(f"✗ {package}: 설치 필요 ({purpose})")
        print(f"   → pip install {package}")
        all_ok = False

if all_ok:
    print("\n✅ 모든 패키지가 준비되었습니다!")
else:
    print("\n⚠️  위의 패키지를 설치해주세요.")

# Ollama 연결 테스트
print("\n=== Ollama 연결 확인 ===")
try:
    from langchain_ollama import OllamaEmbeddings
    # embeddings = OllamaEmbeddings(model="qwen3:1.7b")
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    test_vector = embeddings.embed_query("테스트")
    print(f"✓ Ollama 연결 성공 (벡터 차원: {len(test_vector)})")
except Exception as e:
    print(f"✗ Ollama 연결 실패: {e}")
    print("   → Docker로 Ollama가 실행 중인지 확인하세요")