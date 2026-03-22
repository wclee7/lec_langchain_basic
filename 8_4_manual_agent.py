# week8_04_manual_agent_loop.py
"""LCEL 기반 수동 Agent 구현"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import re
import json

# LLM 초기화
# 수정 전
llm = ChatOllama(model="qwen3:1.7b", temperature=0)

# 수정 후 (예: 180초까지 대기)
llm = ChatOllama(
    model="qwen3:1.7b", 
    temperature=0,
    timeout=180  # 시간 초과 설정을 추가합니다.
    # 아래 옵션을 추가하면 Ollama가 조금 더 안정적으로 응답할 수 있습니다.
    #num_predict=256, # 응답 길이를 제한하여 연산량 감소
)

# 도구 정의
@tool
def add(a: int, b: int) -> int:
    """두 숫자를 더합니다."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """두 숫자를 곱합니다."""
    return a * b

@tool
def subtract(a: int, b: int) -> int:
    """첫 번째 숫자에서 두 번째 숫자를 뺍니다."""
    return a - b

tools = [add, multiply, subtract]

# 도구 설명 생성
tools_description = "\n".join([
    f"- {tool.name}: {tool.description}"
    for tool in tools
])

# Agent 프롬프트
agent_prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 도구를 사용하여 문제를 해결하는 AI입니다.

사용 가능한 도구:
{tools}

작업 순서:
1. 질문을 분석합니다
2. 필요한 도구를 선택합니다
3. 도구 이름과 입력값을 JSON 형식으로 출력합니다

출력 형식 (정확히 지킬 것):
```json
{{"tool": "도구명", "input": {{"a": 값, "b": 값}}}}
```

또는 도구 없이 답변 가능하면:
```json
{{"answer": "최종 답변"}}
```"""),
    ("user", "{question}")
])

def run_agent(question: str, max_steps: int = 3):
    """Agent 실행"""
    print(f"질문: {question}\n")
    print("="*70 + "\n")
    
    for step in range(max_steps):
        print(f"[단계 {step + 1}]")
        
        # LLM에게 다음 행동 물어보기
        chain = agent_prompt | llm | StrOutputParser()
        response = chain.invoke({
            "tools": tools_description,
            "question": question
        })
        
        print(f"LLM 응답:\n{response}\n")
        
        # JSON 파싱
        try:
            # ```json ... ``` 형식에서 JSON 추출
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
                action = json.loads(json_str)
            else:
                # JSON 블록 없이 직접 JSON이 있는 경우
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    action = json.loads(json_match.group(0))
                else:
                    print("JSON을 찾을 수 없습니다. 종료합니다.\n")
                    break
            
            # 최종 답변인 경우
            if "answer" in action:
                print(f"✅ 최종 답변: {action['answer']}\n")
                return action['answer']
            
            # 도구 실행
            if "tool" in action:
                tool_name = action["tool"]
                tool_input = action.get("input", {})
                
                # 도구 찾기
                selected_tool = None
                for t in tools:
                    if t.name == tool_name:
                        selected_tool = t
                        break
                
                if selected_tool:
                    print(f"🔧 도구 실행: {tool_name}")
                    print(f"   입력: {tool_input}")
                    
                    result = selected_tool.invoke(tool_input)
                    print(f"   결과: {result}\n")
                    
                    # 결과를 질문에 추가
                    # 기존
                    # question = f"{question}\n도구 실행 결과: {tool_name}({tool_input}) = {result}"

                    # 수정: 모델이 진행 상황을 더 잘 이해하도록 유도
                    question = f"""기존 질문: {question}
                    지금까지의 계산 결과: {result}
                    위 결과를 바탕으로 다음 단계를 수행하세요."""
                else:
                    print(f"❌ 도구를 찾을 수 없음: {tool_name}\n")
                    break
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON 파싱 오류: {e}\n")
            print("응답을 그대로 반환합니다.\n")
            return response
        except Exception as e:
            print(f"❌ 오류: {e}\n")
            break
    
    print("⚠️  최대 반복 횟수 도달\n")
    return "작업을 완료하지 못했습니다."

# 실행
print("=== LCEL 기반 Simple Agent ===\n")

result = run_agent("23에 7을 곱한 다음 15를 더하면?")
print(f"{'='*70}\n최종 결과: {result}")
