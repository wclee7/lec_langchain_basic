# week2_03_parallel_chain.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.runnables import RunnableParallel

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 장점 분석 프롬프트
pros_prompt = PromptTemplate(
    input_variables=["topic"],
    template="{topic}의 장점 2가지를 간단히 설명해주세요."
)

# 단점 분석 프롬프트
cons_prompt = PromptTemplate(
    input_variables=["topic"],
    template="{topic}의 단점 2가지를 간단히 설명해주세요."
)

# 병렬 체인 구성
parallel_chain = RunnableParallel(
    pros=pros_prompt | llm,
    cons=cons_prompt | llm
)

# 실행
result = parallel_chain.invoke({"topic": "바이브코딩"})
print("=== 장점 ===")
print(result["pros"])
print("\n=== 단점 ===")
print(result["cons"])