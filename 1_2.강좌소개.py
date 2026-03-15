from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM  # 변경됨

# 1. 로컬 Ollama에 연결 (qwen3:1.7b 모델 사용)
llm = OllamaLLM(model="qwen3:1.7b")

# 2. 프롬프트 템플릿 정의
prompt = PromptTemplate(
    input_variables=["topic"],
    template="'{topic}' 주제로 강좌 소개 페이지를 작성해줘."
)

# 3. 체인 구성 (LCEL 방식 - 파이프 연산자)
chain = prompt | llm

# 4. 실행
result = chain.invoke({"topic": "실전 LangChain"})
print(result)