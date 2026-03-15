# week4_02_chat_history_basic.py
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

# 메시지 히스토리 생성
history = ChatMessageHistory()

# 메시지 추가
history.add_user_message("내 이름은 이우철이야")
history.add_ai_message("안녕하세요, 이우철님!")

history.add_user_message("내가 좋아하는 색은 보라색이야")
history.add_ai_message("보라색을 좋아하시는군요!")

# 저장된 메시지 확인
print("=== 저장된 대화 ===")
for msg in history.messages:
    if isinstance(msg, HumanMessage):
        print(f"사용자: {msg.content}")
    elif isinstance(msg, AIMessage):
        print(f"AI: {msg.content}")

# 전체 메시지 수
print(f"\n총 메시지 수: {len(history.messages)}")

# 메시지 초기화
history.clear()
print(f"초기화 후: {len(history.messages)}개")