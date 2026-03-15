# week4_03_message_types.py
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

history = ChatMessageHistory()

# System 메시지 (AI의 행동 지침)
history.add_message(SystemMessage(content="당신은 친절한 선생님입니다."))

# 대화 추가
history.add_user_message("Python이 뭐예요?")
history.add_ai_message("Python은 배우기 쉬운 프로그래밍 언어예요.")

history.add_user_message("어디에 쓰이나요?")
history.add_ai_message("웹 개발, 데이터 분석, AI 등 다양한 곳에 쓰입니다.")

# 메시지 타입별 확인
print("=== 메시지 타입별 출력 ===")
for msg in history.messages:
    msg_type = msg.__class__.__name__
    print(f"[{msg_type}] {msg.content}")