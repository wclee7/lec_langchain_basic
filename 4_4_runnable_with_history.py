# week4_04_runnable_with_history.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 프롬프트 (메시지 히스토리 placeholder 포함)
prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 친절한 AI 어시스턴트입니다."),
    MessagesPlaceholder(variable_name="chat_history"),  # 대화 기록
    ("human", "{input}")
])

# LCEL 체인
chain = prompt | llm

# 메모리 저장소 (인메모리)
memory = ChatMessageHistory()

def get_session_history():
    return memory

# 메모리가 통합된 체인
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# 대화 시작
print("=== 대화 1 ===")
response1 = chain_with_history.invoke(
    {"input": "내 이름은 이우철이야"},
    config={"configurable": {"session_id": "default"}}
)
print(f"AI: {response1}\n")

print("=== 대화 2 ===")
response2 = chain_with_history.invoke(
    {"input": "내가 좋아하는 음식은 자장면이야"},
    config={"configurable": {"session_id": "default"}}
)
print(f"AI: {response2}\n")

print("=== 대화 3 (기억 테스트) ===")
response3 = chain_with_history.invoke(
    {"input": "내 이름과 좋아하는 음식이 뭐였지?"},
    config={"configurable": {"session_id": "default"}}
)
print(f"AI: {response3}\n")

# 저장된 메시지 확인
print("=== 저장된 대화 기록 ===")
for msg in memory.messages:
    print(f"{msg.__class__.__name__}: {msg.content}")