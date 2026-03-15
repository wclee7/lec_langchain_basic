# week5_09_recursive_splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 긴 문서
text = """# LangChain 소개

## 1. 개요
LangChain은 대규모 언어 모델(LLM)을 활용한 애플리케이션 개발을 위한 프레임워크입니다.

## 2. 주요 기능
### 2.1 프롬프트 관리
- PromptTemplate: 재사용 가능한 프롬프트 작성
- ChatPromptTemplate: 대화형 프롬프트
- Few-shot Learning: 예제 기반 학습

### 2.2 체인 구성
- Sequential Chain: 순차 처리
- Parallel Chain: 병렬 처리
- Conditional Chain: 조건부 처리

## 3. 실전 활용
LangChain을 사용하면 문서 분석, 챗봇, 자동화 도구 등을 쉽게 만들 수 있습니다."""

# 재귀적 분할 (계층적 구분자 사용)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]  # 우선순위 순서
)

chunks = splitter.split_text(text)

print(f"총 청크 수: {len(chunks)}")
for i, chunk in enumerate(chunks):
    print(f"\n=== 청크 {i+1} ===")
    print(chunk)
    print(f"길이: {len(chunk)} 문자")