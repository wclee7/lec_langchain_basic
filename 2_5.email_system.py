# week2_05_email_system.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 1단계: 이메일 분류
classify_prompt = PromptTemplate(
    input_variables=["email"],
    template="""다음 이메일을 '기술지원', '영업', '일반문의' 중 하나로 분류하세요.
분류만 출력하세요.

이메일: {email}
분류:"""
)

# 2단계: 카테고리별 답변 생성
tech_support_prompt = PromptTemplate(
    input_variables=["email"],
    template="기술지원팀으로서 다음 이메일에 답변하세요 (2문장):\n\n{email}"
)

sales_prompt = PromptTemplate(
    input_variables=["email"],
    template="영업팀으로서 다음 이메일에 답변하세요 (2문장):\n\n{email}"
)

general_prompt = PromptTemplate(
    input_variables=["email"],
    template="고객센터로서 다음 이메일에 답변하세요 (2문장):\n\n{email}"
)

# 분류 결과에 따라 답변 생성
def generate_response(input_dict):
    category = input_dict["category"].strip().lower()
    email = input_dict["email"]
    
    if "기술" in category:
        prompt = tech_support_prompt
    elif "영업" in category:
        prompt = sales_prompt
    else:
        prompt = general_prompt
    
    chain = prompt | llm
    #return chain.invoke({"email": email})
    response = chain.invoke({"email": email})

    # 카테고리와 답변을 함께 반환 
    return { 
        "category": category, 
        "response": response 
    }

# 전체 체인 구성
email_chain = (
    {
        "email": lambda x: x["email"],
        "category": classify_prompt | llm | StrOutputParser()
    }
    | RunnableLambda(generate_response)
)

# 테스트
test_emails = [
    "로그인이 안 됩니다. 비밀번호를 초기화 할 수 있나요.",
    "귀사 솔루션(브릴리언트)의 가격과 할인 정책이 궁금합니다.",
    "영업시간이 어떻게 되나요?"
]

for i, email in enumerate(test_emails, 1):
    print(f"\n{'='*60}")
    print(f"이메일 {i}: {email}")
    print(f"{'='*60}")
    result = email_chain.invoke({"email": email})
    print(f"분류: {result['category']}")
    print(f"답변:\n{result['response']}")