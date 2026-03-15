# week2_ch1_01_basic_template.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b")

# 템플릿 정의
prompt = PromptTemplate(
    input_variables=["topic"],
    template="{topic}에 대해 한 문장으로 설명해주세요."
)

# 프롬프트 생성 및 확인
formatted_prompt = prompt.format(topic="인공지능")
print("생성된 프롬프트:", formatted_prompt)

# LLM 실행
chain = prompt | llm
result = chain.invoke({"topic": "인공지능"})
print("\n답변:", result)
