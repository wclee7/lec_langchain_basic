# week4_10_message_limit.py
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b")

# 최근 N개 메시지만 유지하는 함수
def trim_messages(messages, max_messages=10):
    """최근 max_messages개만 유지"""
    if len(messages) > max_messages:
        return messages[-max_messages:]
    return messages

# 커스텀 히스토리 클래스
class LimitedChatHistory(ChatMessageHistory):
    # Pydantic 필드로 미리 선언합니다.
    max_messages: int = 10
    
    def __init__(self, max_messages=10):
        super().__init__()
        self.max_messages = max_messages
    
    def add_message(self, message):
        super().add_message(message)
        # 메시지 수 제한
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

# 사용
limited_history = LimitedChatHistory(max_messages=6)  # 최근 6개만

# 많은 메시지 추가
for i in range(10):
    limited_history.add_user_message(f"메시지 {i}")
    limited_history.add_ai_message(f"응답 {i}")

print(f"총 메시지 수: {len(limited_history.messages)}")
print("저장된 메시지:")
for msg in limited_history.messages:
    print(f"  - {msg.content}")