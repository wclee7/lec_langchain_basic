from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.llms import Ollama

# 1. 모델 설정
llm = Ollama(model="qwen3:1.7b")

# 2. [수정] ConversationBufferMemory 대신 ChatMessageHistory 사용
# 대화 기록을 저장할 ChatMessageHistory 객체를 생성합니다.
history = ChatMessageHistory()

# 3. 프롬프트 템플릿 설정
# 시스템 메시지, 대화 기록을 위한 자리표시자, 사용자 입력을 포함합니다.
prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 사용자 이름과 선호도를 기억하는 친절한 AI 어시스턴트입니다."),
    MessagesPlaceholder(variable_name="chat_history"), # 대화 기록이 여기에 삽입됩니다.
    ("human", "{input}")
])

# 4. 체인 생성 (LCEL 방식)
# 프롬프트와 모델을 `|` (파이프) 연산자로 연결하여 체인을 구성합니다.
chain = prompt | llm

# 5. 대화 실행 함수 정의
def chat(user_input):
    """
    사용자 입력을 받아 AI 응답을 생성하고 대화 기록을 관리합니다.
    """
    # 체인을 실행할 때, 현재까지의 대화 기록(history.messages)과 사용자 입력을 함께 전달합니다.
    response = chain.invoke({
        "chat_history": history.messages,
        "input": user_input
    })
    
    # AI의 응답 후, 사용자의 메시지와 AI의 메시지를 대화 기록에 추가합니다.
    history.add_user_message(user_input)
    history.add_ai_message(response)
    
    return response

# --- 대화 테스트 ---
print("AI:", chat("안녕하세요! 제 이름은 이우철입니다."))
print("AI:", chat("제가 가장 좋아하는 색은 보라색입니다."))
print("AI:", chat("제 이름과 제가 좋아하는 색을 기억하시나요?"))

# --- 전체 대화 기록 확인 ---
print("=== 전체 대화 기록 ===")
for message in history.messages:
    print(f"{message.type.upper()}: {message.content}")

# --- changeHistory.txt 파일에 작업 내역 기록 ---
try:
    with open("changeHistory.txt", "a", encoding="utf-8") as f:
        f.write("-- 2026년 2월 15일 일요일 --")
        f.write("작업: 02_buffer_memory_basic.py 오류 수정")
        f.write("AS-IS:")
        f.write("- ModuleNotFoundError: No module named 'langchain.memory' 오류 발생")
        f.write("TO-BE:")
        f.write("- langchain_community.chat_message_histories의 ChatMessageHistory 사용 (최신 방식)")
        f.write("- 라이브러리 변경에 맞춰 전체 코드 구조 수정 및 4_3.buffer_memory_fixed.py 로 신규 저장")
        f.write("- 상세한 주석 추가 및 코드 가독성 향상")
except Exception as e:
    print(f"changeHistory.txt 파일에 기록 중 오류 발생: {e}")
