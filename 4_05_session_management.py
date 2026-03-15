# week4_05_session_management.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 친절한 AI입니다."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm

# 세션별 메모리 저장소
session_store = {}

def get_session_history(session_id: str):
    """세션 ID별로 독립적인 메모리 반환"""
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
    return session_store[session_id]

# 메모리가 통합된 체인
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# 사용자 A (세션 1)
print("=== 사용자 A ===")
config_a = {"configurable": {"session_id": "user_a"}}

response_a1 = chain_with_history.invoke(
    {"input": "내 이름은 이우철이야"},
    config=config_a
)
print(f"AI: {response_a1}")

# 사용자 B (세션 2)
print("\n=== 사용자 B ===")
config_b = {"configurable": {"session_id": "user_b"}}

response_b1 = chain_with_history.invoke(
    {"input": "내 이름은 찰스야"},
    config=config_b
)
print(f"AI: {response_b1}")

# 다시 사용자 A
print("\n=== 사용자 A (다시) ===")
response_a2 = chain_with_history.invoke(
    {"input": "내 이름이 뭐였지?"},
    config=config_a
)
print(f"AI: {response_a2}")

# 다시 사용자 B
print("\n=== 사용자 B (다시) ===")
response_b2 = chain_with_history.invoke(
    {"input": "내 이름이 뭐였지?"},
    config=config_b
)
print(f"AI: {response_b2}")

# 세션별 메시지 수 확인
print(f"\n사용자 A 메시지 수: {len(session_store['user_a'].messages)}")
print(f"사용자 B 메시지 수: {len(session_store['user_b'].messages)}")