# week8_08_file_manager_agent.py
"""파일 관리 자동화 Agent"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
import os
from datetime import datetime

llm = ChatOllama(model="qwen3:1.7b", temperature=0)

# 파일 관리 도구들
@tool
def create_file(filename: str, content: str) -> str:
    """파일을 생성합니다.
    
    Args:
        filename: 파일명
        content: 파일 내용
    """
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"✓ 파일 생성 완료: {filename}"
    except Exception as e:
        return f"✗ 오류: {e}"

@tool
def read_file(filename: str) -> str:
    """파일을 읽습니다.
    
    Args:
        filename: 읽을 파일명
    """
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
        return f"파일 내용:\n{content}"
    except FileNotFoundError:
        return f"✗ 파일을 찾을 수 없음: {filename}"
    except Exception as e:
        return f"✗ 오류: {e}"

@tool
def list_files() -> str:
    """현재 디렉토리의 파일 목록을 반환합니다."""
    try:
        files = [f for f in os.listdir('.') if os.path.isfile(f)]
        if files:
            return "파일 목록:\n" + "\n".join(f"- {f}" for f in files)
        return "파일이 없습니다."
    except Exception as e:
        return f"✗ 오류: {e}"

@tool
def delete_file(filename: str) -> str:
    """파일을 삭제합니다.
    
    Args:
        filename: 삭제할 파일명
    """
    try:
        os.remove(filename)
        return f"✓ 파일 삭제 완료: {filename}"
    except FileNotFoundError:
        return f"✗ 파일을 찾을 수 없음: {filename}"
    except Exception as e:
        return f"✗ 오류: {e}"

tools = [create_file, read_file, list_files, delete_file]

# 파일 관리 Agent
file_agent_prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 파일 관리 AI 어시스턴트입니다.

사용 가능한 도구:
{tools}

사용자 요청을 분석하여 적절한 도구를 선택하고 실행하세요.

응답은 다음 형식:
TOOL: 도구명
INPUT: {{인자들}}"""),
    ("user", "{request}")
])

def execute_file_task(request: str):
    """파일 작업 실행"""
    print(f"요청: {request}\n")
    print("="*70 + "\n")
    
    tools_desc = "\n".join([f"- {t.name}: {t.description}" for t in tools])
    tools_dict = {t.name: t for t in tools}
    
    # AI에게 도구 선택 요청
    chain = file_agent_prompt | llm
    response = chain.invoke({
        "tools": tools_desc,
        "request": request
    })
    
    print(f"AI 분석:\n{response.content}\n")
    
    # 간단한 명령 매핑 (실제로는 더 정교한 파싱 필요)
    if "목록" in request or "list" in request.lower():
        result = list_files.invoke({})
        print(f"결과:\n{result}")
    
    elif "생성" in request or "만들" in request:
        # 예시: 간단한 파일 생성
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"memo_{timestamp}.txt"
        content = f"생성 시각: {datetime.now()}\n요청: {request}"
        result = create_file.invoke({"filename": filename, "content": content})
        print(f"결과:\n{result}")
    
    elif "읽" in request or "read" in request.lower():
        # 사용자가 파일명을 지정했다고 가정
        print("읽을 파일명을 지정해주세요.")
    
    else:
        print("명령을 이해하지 못했습니다.")

# 실행
print("=== 파일 관리 Agent ===\n")

tasks = [
    "현재 파일 목록을 보여주세요",
    "새 메모 파일을 만들어주세요"
]

for task in tasks:
    execute_file_task(task)
    print("\n")
