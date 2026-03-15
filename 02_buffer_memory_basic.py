# week4_02_buffer_memory_basic.py
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 메모리 생성
memory = ConversationBufferMemory(return_messages=True)

# 프롬프트 템플릿 (메모리 포함)
prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 친절한 AI 어시스턴트입니다."),
    MessagesPlaceholder(variable_name="history"),  # 대화 기록이 들어갈 자리
    ("human", "{input}")
])

# 대화 함수
def chat(user_input):
    # 메모리에서 대화 기록 가져오기
    history = memory.load_memory_variables({})
    
    # 체인 실행
    chain = prompt | llm
    response = chain.invoke({
        "history": history.get("history", []),
        "input": user_input
    })
    
    # 메모리에 대화 저장
    memory.save_context(
        {"input": user_input},
        {"output": response}
    )
    
    return response

# 대화 시작
print("=== 대화 1 ===")
print("사용자: 내 이름은 준호야")
print("AI:", chat("내 이름은 준호야"))

print("\n=== 대화 2 ===")
print("사용자: 내가 좋아하는 색은 파란색이야")
print("AI:", chat("내가 좋아하는 색은 파란색이야"))

print("\n=== 대화 3 ===")
print("사용자: 내 이름과 좋아하는 색을 말해줘")
print("AI:", chat("내 이름과 좋아하는 색을 말해줘"))

# 메모리 확인
print("\n=== 저장된 대화 기록 ===")
print(memory.load_memory_variables({}))