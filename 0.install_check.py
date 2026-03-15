# verify_install.py
import sys
print(f"Python 경로: {sys.executable}")
print(f"Python 버전: {sys.version}")
print()

try:
    import langchain
    print(f"✓ langchain 버전: {langchain.__version__}")
except ImportError as e:
    print(f"✗ langchain 설치 안됨: {e}")

try:
    import langchain_ollama
    print("✓ langchain-ollama 설치됨")
except ImportError as e:
    print(f"✗ langchain-ollama 설치 안됨: {e}")

try:
    from langchain.prompts import PromptTemplate
    print("✓ PromptTemplate import 성공")
except ImportError as e:
    print(f"✗ PromptTemplate import 실패: {e}")