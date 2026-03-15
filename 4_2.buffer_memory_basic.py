from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import OllamaLLM

# 1. 모델 설정
llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 2. 대화 기록 저장소 생성 (ConversationBufferMemory의 최신 대안)
history = ChatMessageHistory()

# 3. 프롬프트 템플릿 설정
prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 친절한 AI 어시스턴트입니다."),
    MessagesPlaceholder(variable_name="chat_history"), # 대화 기록이 들어갈 자리
    ("human", "{input}")
])

# 4. 대화 함수 정의
def chat(user_input):
    # 체인 생성 (LCEL 방식)
    chain = prompt | llm
    
    # 실행 시 현재까지 저장된 history.messages를 전달
    response = chain.invoke({
        "chat_history": history.messages,
        "input": user_input
    })
    
    # 대화 내용을 기록에 추가
    history.add_user_message(user_input)
    history.add_ai_message(response)
    
    return response

# --- 대화 테스트 ---
print("=== 대화 시작 ===")
print("AI:", chat("내 이름은 이우철야"))
print("AI:", chat("내가 좋아하는 색은 보라색이야"))
print("AI:", chat("내 이름과 좋아하는 색을 기억하니?"))

# 저장된 전체 기록 확인
print("\n=== 전체 기록 ===")
print(history.messages)