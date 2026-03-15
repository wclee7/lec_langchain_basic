# week4_11_conversation_summary.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.3)

# 대화 요약 프롬프트
summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "다음 대화를 3문장 이내로 요약해주세요."),
    ("human", "{conversation}")
])

# 대화 히스토리
history = ChatMessageHistory()

# 대화 추가
conversations = [
    ("사용자", "나는 서울에 살아"),
    ("AI", "서울에 사시는군요!"),
    ("사용자", "직업은 개발자야"),
    ("AI", "개발자시군요."),
    ("사용자", "Python을 주로 써"),
    ("AI", "Python 좋죠!"),
    ("사용자", "요즘 LangChain 공부 중이야"),
    ("AI", "좋은 선택입니다!"),
]

for role, msg in conversations:
    if role == "사용자":
        history.add_user_message(msg)
    else:
        history.add_ai_message(msg)

# 대화 내용을 문자열로 변환
conversation_text = "\n".join([
    f"{msg.__class__.__name__}: {msg.content}" 
    for msg in history.messages
])

# 요약 생성
summary_chain = summary_prompt | llm
summary = summary_chain.invoke({"conversation": conversation_text})

print("=== 원본 대화 ===")
print(conversation_text)
print(f"\n=== 요약 ({len(summary)} 문자) ===")
print(summary)
