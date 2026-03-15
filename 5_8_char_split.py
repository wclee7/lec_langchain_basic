# week5_08_character_splitter.py
from langchain_text_splitters import CharacterTextSplitter

# 샘플 문서
text = """LangChain은 LLM 애플리케이션 개발을 위한 프레임워크입니다.

주요 기능:
1. 프롬프트 관리
2. 체인 구성
3. 메모리 관리
4. RAG 구현

LangChain을 사용하면 복잡한 AI 애플리케이션을 쉽게 만들 수 있습니다.
다양한 LLM과 통합이 가능하며, 확장성이 뛰어납니다."""

# 문자 기반 분할
splitter = CharacterTextSplitter(
    separator="\n\n",  # 문단 단위 분할
    chunk_size=100,    # 청크 최대 크기
    chunk_overlap=20,  # 청크 간 중복
    length_function=len
)

chunks = splitter.split_text(text)

print(f"총 청크 수: {len(chunks)}")
for i, chunk in enumerate(chunks):
    print(f"\n=== 청크 {i+1} ===")
    print(chunk)
    print(f"길이: {len(chunk)} 문자")