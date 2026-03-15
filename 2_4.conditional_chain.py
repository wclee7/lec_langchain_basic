# week2_04_conditional_chain.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.runnables import RunnableLambda

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 기술 질문 프롬프트
tech_prompt = PromptTemplate(
    input_variables=["question"],
    template="기술 전문가로서 답변: {question}"
)

# 일반 질문 프롬프트
general_prompt = PromptTemplate(
    input_variables=["question"],
    template="친절하게 답변: {question}"
)

# 라우팅 함수
def route_question(input_dict):
    question = input_dict["question"].lower()
    # 기술 관련 키워드 체크
    tech_keywords = ["코드", "프로그래밍", "api", "버그", "에러"]
    
    if any(keyword in question for keyword in tech_keywords):
        return tech_prompt | llm
    else:
        return general_prompt | llm

# 조건부 체인
chain = RunnableLambda(route_question)

# 실행
result1 = chain.invoke({"question": "파이썬 코드 에러를 어떻게 디버깅하나요?"})
print("기술 질문 답변:")
print(result1)

print("\n" + "="*50 + "\n")

result2 = chain.invoke({"question": "오늘 서울 날씨가 좋네요."})
print("일반 질문 답변:")
print(result2)