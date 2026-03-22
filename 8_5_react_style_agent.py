# week8_05_react_style_agent.py
"""ReAct 패턴 Agent"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOllama(model="qwen3:1.7b", temperature=0)

# 도구들
@tool
def search_policy(query: str) -> str:
    """회사 정책을 검색합니다.
    
    Args:
        query: 검색 키워드
    """
    # 시뮬레이션
    policies = {
        "연차": "연차는 입사 1년 후 15일 제공됩니다.",
        "재택": "재택근무는 주 2회까지 가능합니다.",
        "회의실": "회의실 예약은 1시간 전까지 해야 합니다."
    }
    
    for key in policies:
        if key in query:
            return policies[key]
    
    return "관련 정책을 찾을 수 없습니다."

tools = [search_policy]

# ReAct 프롬프트
react_prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 회사 정책 안내 AI입니다.

사용 가능한 도구:
{tools}

ReAct 형식으로 생각하세요:

Thought: 무엇을 해야 할지 생각
Action: 사용할 도구명
Action Input: 도구에 전달할 값
Observation: (도구 실행 결과가 여기 들어감)
... (필요시 반복)
Thought: 최종 답변을 알게 됨
Final Answer: 최종 답변

예시:
Question: 연차는 몇 일인가요?
Thought: 연차 정책을 검색해야 합니다
Action: search_policy
Action Input: 연차
Observation: 연차는 입사 1년 후 15일 제공됩니다.
Thought: 이제 답변할 수 있습니다
Final Answer: 연차는 입사 1년 후 15일 제공됩니다."""),
    ("user", "Question: {question}")
])

class ReactAgent:
    """간단한 ReAct Agent"""
    
    def __init__(self, llm, tools, prompt):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.prompt = prompt
        
    def run(self, question: str, max_iterations: int = 5):
        """Agent 실행"""
        print(f"질문: {question}\n")
        print("="*70 + "\n")
        
        tools_desc = "\n".join([f"- {t.name}: {t.description}" for t in self.tools.values()])
        observations = ""
        
        for i in range(max_iterations):
            print(f"[반복 {i+1}]\n")
            
            # LLM 호출
            chain = self.prompt | self.llm
            response = chain.invoke({
                "tools": tools_desc,
                "question": question + "\n" + observations
            })
            
            response_text = response.content
            print(f"응답:\n{response_text}\n")
            
            # Final Answer 확인
            if "Final Answer:" in response_text:
                # 최종 답변 추출
                final = response_text.split("Final Answer:")[-1].strip()
                print(f"✅ 완료!\n")
                return final
            
            # Action 추출
            if "Action:" in response_text and "Action Input:" in response_text:
                try:
                    action_line = [line for line in response_text.split('\n') if line.startswith('Action:')][0]
                    input_line = [line for line in response_text.split('\n') if line.startswith('Action Input:')][0]
                    
                    tool_name = action_line.replace('Action:', '').strip()
                    tool_input = input_line.replace('Action Input:', '').strip()
                    
                    print(f"🔧 도구 실행: {tool_name}('{tool_input}')")
                    
                    if tool_name in self.tools:
                        result = self.tools[tool_name].invoke(tool_input)
                        observations += f"\nObservation: {result}"
                        print(f"   결과: {result}\n")
                    else:
                        print(f"   ⚠️  알 수 없는 도구: {tool_name}\n")
                        break
                        
                except Exception as e:
                    print(f"   ❌ 오류: {e}\n")
                    break
            else:
                print("⚠️  Action을 찾을 수 없습니다.\n")
                break
        
        return "작업 완료하지 못함"

# 실행
agent = ReactAgent(llm, tools, react_prompt)

questions = [
    "연차는 몇 일인가요?",
    "재택근무 규정을 알려주세요"
]

for q in questions:
    result = agent.run(q, max_iterations=3)
    print(f"{'='*70}\n최종 답변: {result}\n\n")