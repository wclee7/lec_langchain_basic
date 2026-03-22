# week8_00_environment_check.py
"""LangChain 1.2.13 환경 확인"""

import sys

print("="*70)
print("LangChain 1.2.13 환경 확인")
print("="*70 + "\n")

# Python 버전
print(f"Python 버전: {sys.version.split()[0]}")

# 필수 패키지 확인
packages = {
    "langchain": "LangChain 코어",
    "langchain_core": "핵심 추상화",
    "langchain_ollama": "Ollama 통합",
    "langchain_community": "커뮤니티 통합",
    "langchain_chroma": "Chroma 벡터 DB"
}

print("\n패키지 버전:")
for package, description in packages.items():
    try:
        module = __import__(package)
        version = getattr(module, '__version__', 'unknown')
        status = "✓"
        print(f"  {status} {package}: {version} ({description})")
    except ImportError:
        print(f"  ✗ {package}: 설치 필요 ({description})")
        print(f"     → pip install {package}")

# Ollama 모델 확인
print("\nOllama 모델 확인:")
try:
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    
    # LLM 테스트 (ChatOllama 사용)
    llm = ChatOllama(model="qwen3:1.7b", temperature=0)
    response = llm.invoke("hi")
    print(f"  ✓ LLM (qwen3:1.7b): 연결 성공")
    print(f"    응답: {response.content[:50]}...")
    
    # Embedding 테스트
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    vector = embeddings.embed_query("test")
    print(f"  ✓ Embeddings (mxbai-embed-large): 연결 성공")
    print(f"    벡터 차원: {len(vector)}")
    
except Exception as e:
    print(f"  ✗ Ollama 연결 실패: {e}")
    print("    → Docker에서 Ollama가 실행 중인지 확인하세요")

print("\n" + "="*70)
print("환경 확인 완료!")
print("="*70)