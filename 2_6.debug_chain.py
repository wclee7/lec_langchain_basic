# week2_06_debugging.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables import RunnableLambda

llm = OllamaLLM(model="qwen3:1.7b")

prompt = PromptTemplate(
    input_variables=["topic"],
    template="{topic}에 대해 설명해주세요."
)

# 디버깅용 함수
def print_input(x):
    print(f"🔍 중간 결과: {x}")
    return x

# 체인에 디버깅 포인트 추가
chain = (
    prompt 
    | RunnableLambda(print_input)  # 프롬프트 결과 확인
    | llm 
    | RunnableLambda(print_input)  # LLM 결과 확인
)

chain.invoke({"topic": "랭체인"})