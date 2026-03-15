# week2_ch1_05_email_assistant_improved.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 발신자 정보를 포함한 이메일 템플릿
email_template = PromptTemplate(
    input_variables=["recipient", "purpose", "tone", "key_points", 
                     "sender_name", "sender_position", "sender_contact"],
    template="""다음 조건에 맞는 업무 이메일을 작성해주세요.

받는 사람: {recipient}
목적: {purpose}
어조: {tone}
포함할 내용: {key_points}

발신자 정보:
- 이름: {sender_name}
- 직위: {sender_position}
- 연락처: {sender_contact}

제목과 본문을 작성하되, 끝에 발신자 서명을 다음 형식으로 넣어주세요:

감사합니다.

{sender_name}
{sender_position}
{sender_contact}
---
"""
)

chain = email_template | llm

# 사용 예시
result = chain.invoke({
    "recipient": "김팀장님",
    "purpose": "프로젝트 진행상황 보고",
    "tone": "정중하고 간결한",
    "key_points": "1) 데이터 수집 완료, 2) 분석 진행 중, 3) 다음 주 화요일 회의 요청",
    "sender_name": "이우철",
    "sender_position": "데이터 분석팀 부장",
    "sender_contact": "wclee@parucnc.com / 010-8711-5556"
})

print(result)