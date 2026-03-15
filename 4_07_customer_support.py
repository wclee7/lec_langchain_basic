# week4_07_customer_support.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.6)

# 고객 상담 프롬프트
prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 KT알파 쇼핑몰의 고객 상담사입니다.

상담 원칙:
1. 고객의 이전 문의를 기억하고 연결하여 답변
2. 정중하고 친절한 말투
3. 구체적이고 실용적인 해결책 제시
4. 고객의 선호도와 요구사항을 파악하여 맞춤 추천"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm

# 고객별 메모리
customer_sessions = {}

def get_customer_history(customer_id: str):
    if customer_id not in customer_sessions:
        customer_sessions[customer_id] = ChatMessageHistory()
    return customer_sessions[customer_id]

support_chain = RunnableWithMessageHistory(
    chain,
    get_customer_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# 고객 상담 시뮬레이션
def chat_with_customer(customer_id, message):
    config = {"configurable": {"session_id": customer_id}}
    return support_chain.invoke({"input": message}, config=config)

# 시나리오
print("=== 고객 상담 시나리오 ===\n")

customer_id = "customer_001"
conversations = [
    "노트북을 구매하려고 합니다",
    "주로 영상 편집 작업을 할 예정이에요",
    "예산은 200만원 정도입니다",
    "추천해주신 제품의 배송 기간은 얼마나 되나요?",
    "좋아요, 그럼 제가 말한 용도와 예산에 맞는 제품으로 주문하겠습니다"
]

for i, msg in enumerate(conversations, 1):
    print(f"[대화 {i}]")
    print(f"고객: {msg}")
    response = chat_with_customer(customer_id, msg)
    print(f"상담사: {response}\n")
    print("-" * 70)