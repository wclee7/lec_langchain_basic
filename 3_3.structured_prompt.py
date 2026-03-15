# week2_ch1_03_structured_prompt.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b")

# 구조화된 프롬프트 (멀티라인)
prompt = PromptTemplate(
    input_variables=["role", "task", "context", "format"],
    template="""# 역할
당신은 {role}입니다.

# 작업
{task}

# 맥락
{context}

# 출력 형식
{format}

답변:"""
)

chain = prompt | llm

result = chain.invoke({
    "role": "경험 많은 Python 개발자",
    "task": "초보자에게 리스트 컴프리헨션을 설명하세요.",
    "context": "상대방은 for문은 알지만 리스트 컴프리헨션은 처음 접합니다.",
    "format": "예제 코드 1개와 설명 2문장"
})

print(result)