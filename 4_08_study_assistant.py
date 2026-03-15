# week4_08_study_assistant.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 학습 도우미 AI입니다.

역할:
- 사용자가 공부한 내용을 기억합니다
- 학습 진도를 추적합니다
- 복습이 필요한 내용을 상기시킵니다
- 격려와 피드백을 제공합니다"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm
student_sessions = {}

def get_student_history(student_id: str):
    if student_id not in student_sessions:
        student_sessions[student_id] = ChatMessageHistory()
    return student_sessions[student_id]

study_chain = RunnableWithMessageHistory(
    chain,
    get_student_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

def study_with_ai(student_id, message):
    config = {"configurable": {"session_id": student_id}}
    return study_chain.invoke({"input": message}, config=config)

# 학습 시나리오
print("=== 학습 도우미 챗봇 ===\n")

student = "student_jun"
study_log = [
    "오늘 Python 리스트에 대해 공부했어",
    "append, extend, insert 메소드를 배웠어",
    "내일은 딕셔너리를 공부할 예정이야",
    "오늘 뭐 공부했었지?",
    "내일 공부할 주제도 알려줘"
]

for i, msg in enumerate(study_log, 1):
    print(f"[{i}] 학생: {msg}")
    response = study_with_ai(student, msg)
    print(f"    AI: {response}\n")