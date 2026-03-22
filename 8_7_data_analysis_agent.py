# week8_07_data_analysis_agent.py
"""데이터 분석 Agent"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
import json

llm = ChatOllama(model="qwen3:1.7b", temperature=0)

# 샘플 데이터
sales_data = [
    {"month": "1월", "sales": 100, "cost": 60},
    {"month": "2월", "sales": 150, "cost": 80},
    {"month": "3월", "sales": 130, "cost": 70},
    {"month": "4월", "sales": 180, "cost": 90},
]

# 분석 도구들
@tool
def get_sales_data() -> str:
    """매출 데이터를 조회합니다."""
    return json.dumps(sales_data, ensure_ascii=False, indent=2)

@tool
def calculate_total_sales() -> str:
    """총 매출을 계산합니다."""
    total = sum(item['sales'] for item in sales_data)
    return f"총 매출: {total}만원"

@tool
def calculate_average_sales() -> str:
    """평균 매출을 계산합니다."""
    avg = sum(item['sales'] for item in sales_data) / len(sales_data)
    return f"평균 매출: {avg:.1f}만원"

@tool
def find_best_month() -> str:
    """매출이 가장 높았던 월을 찾습니다."""
    best = max(sales_data, key=lambda x: x['sales'])
    return f"최고 매출 월: {best['month']} ({best['sales']}만원)"

@tool
def calculate_profit() -> str:
    """총 이익을 계산합니다."""
    total_sales = sum(item['sales'] for item in sales_data)
    total_cost = sum(item['cost'] for item in sales_data)
    profit = total_sales - total_cost
    return f"총 이익: {profit}만원 (매출 {total_sales} - 비용 {total_cost})"

tools = [
    get_sales_data,
    calculate_total_sales,
    calculate_average_sales,
    find_best_month,
    calculate_profit
]

# 분석 Agent
analysis_prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 데이터 분석 AI입니다.

사용 가능한 도구:
{tools}

질문을 분석하여 필요한 도구를 사용하세요.

응답 형식:
TOOL: 도구명
(결과를 받으면)
ANSWER: 최종 답변"""),
    ("user", "{question}")
])

def analyze(question: str):
    """분석 수행"""
    print(f"질문: {question}\n")
    print("="*70 + "\n")
    
    tools_desc = "\n".join([f"- {t.name}: {t.description}" for t in tools])
    tools_dict = {t.name: t for t in tools}
    
    # 1. 도구 선택
    chain = analysis_prompt | llm
    response = chain.invoke({
        "tools": tools_desc,
        "question": question
    })
    
    response_text = response.content
    print(f"AI 응답:\n{response_text}\n")
    
    # 2. 도구 실행
    if "TOOL:" in response_text:
        tool_line = [line for line in response_text.split('\n') if 'TOOL:' in line][0]
        tool_name = tool_line.replace('TOOL:', '').strip()
        
        if tool_name in tools_dict:
            print(f"🔧 도구 실행: {tool_name}\n")
            result = tools_dict[tool_name].invoke({})
            print(f"결과: {result}\n")
            
            # 3. 최종 답변
            print("="*70)
            print(f"✅ {result}")
            return result
    
    return response_text

# 실행
print("=== 데이터 분석 Agent ===\n")

questions = [
    "총 매출이 얼마인가요?",
    "평균 매출을 알려주세요",
    "매출이 가장 좋았던 월은?",
    "총 이익은 얼마인가요?"
]

for q in questions:
    analyze(q)
    print("\n")
