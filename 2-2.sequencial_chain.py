# week2_02_sequential_chain.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 1단계: 주제 생성
topic_prompt = PromptTemplate(
    input_variables=["interest"],
    template="{interest}에 관련된 블로그 주제를 1개만 제안해주세요. 주제만 출력하세요."
)

# 2단계: 개요 작성
outline_prompt = PromptTemplate(
    input_variables=["topic"],
    template="{topic}에 대한 블로그 글 개요를 3개 항목으로 작성해주세요."
)

# 체인 구성
chain = (
    topic_prompt 
    | llm 
    | StrOutputParser() 
    | {"topic": lambda x: x}  # 결과를 다음 프롬프트의 input으로 전달
    | outline_prompt 
    | llm
)

# 실행
result = chain.invoke({"interest": "인공지능"})
print(result)