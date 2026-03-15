# week2_ch1_04_from_template.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b")

# 방법 1: 기본 방식
prompt1 = PromptTemplate(
    input_variables=["name"],
    template="{name}에 대해 설명해주세요."
)

chain1 = prompt1 | llm
result1 = chain1.invoke({"name": "LangChain"})
print(result1)

# 방법 2: from_template (더 간단)
prompt2 = PromptTemplate.from_template("{name}에 대해 설명해주세요.")

# 두 방식 모두 동일하게 작동
chain2 = prompt2 | llm
result2 = chain2.invoke({"name": "랭체인"})
print(result2)