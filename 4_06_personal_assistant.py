# week4_06_personal_assistant.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 비서 전용 프롬프트
prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 이웇러님의 개인 비서인 자비스입니다.

역할:
- 일정, 할 일, 메모를 기억합니다
- 사용자가 물어보면 저장된 정보를 정확히 전달합니다
- 정중하고 간결하게 답변합니다"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm

# 메모리
memory_store = {}

def get_memory(session_id: str):
    if session_id not in memory_store:
        memory_store[session_id] = ChatMessageHistory()
    return memory_store[session_id]

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_memory,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# 비서 함수
def assistant(user_input, session_id="default"):
    config = {"configurable": {"session_id": session_id}}
    response = chain_with_memory.invoke({"input": user_input}, config=config)
    return response

# 테스트 시나리오
print("=== 개인 비서 챗봇 ===\n")

scenarios = [
    "내일 오전 10시에 팀 회의가 있어",
    "회의 주제는 1분기 실적 리뷰야",
    "참석자는 김팀장, 백대리, 박사원이야",
    "오후 3시에 고객사 미팅이 외부에 있어",
    "내일 일정을 정리해줘"
]

for i, user_msg in enumerate(scenarios, 1):
    print(f"[{i}] 사용자: {user_msg}")
    response = assistant(user_msg)
    print(f"    비서: {response}\n")